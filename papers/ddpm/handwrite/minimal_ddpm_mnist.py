import argparse
import math
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Turn [B] integer timesteps into [B, dim] sinusoidal vectors."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000)
        * torch.arange(0, half, device=timesteps.device).float()
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

    return emb


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )
        self.time_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        emb = self.time_layer(t_emb)[:, :, None, None]
        return x + emb


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.time_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        skip_x: torch.Tensor,
        t_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = torch.cat([skip_x, x], dim=1)
        x = self.conv(x)
        emb = self.time_layer(t_emb)[:, :, None, None]
        return x + emb


class TinyUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        time_dim: int = 128,
    ):
        super().__init__()
        self.time_dim = time_dim

        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2, time_dim)
        self.down2 = Down(base_channels * 2, base_channels * 4, time_dim)
        self.bot = DoubleConv(base_channels * 4, base_channels * 4)
        self.up1 = Up(base_channels * 4 + base_channels * 2, base_channels * 2, time_dim)
        self.up2 = Up(base_channels * 2 + base_channels, base_channels, time_dim)
        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = timestep_embedding(timesteps, self.time_dim)

        x1 = self.inc(x)
        x2 = self.down1(x1, t_emb)
        x3 = self.down2(x2, t_emb)
        x3 = self.bot(x3)

        x = self.up1(x3, x2, t_emb)
        x = self.up2(x, x1, t_emb)
        return self.outc(x)


class Diffusion:
    def __init__(
        self,
        noise_steps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        img_size: int = 28,
        channels: int = 1,
        device: torch.device | str = "cpu",
    ):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.channels = channels
        self.device = torch.device(device)

        self.beta = self.prepare_noise_schedule().to(self.device)
        self.alpha = 1.0 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self) -> torch.Tensor:
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(x_start)
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[timesteps])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[timesteps])[
            :, None, None, None
        ]
        x_t = sqrt_alpha_hat * x_start + sqrt_one_minus_alpha_hat * noise
        return x_t, noise

    def sample_timesteps(self, n: int) -> torch.Tensor:
        return torch.randint(
            low=1,
            high=self.noise_steps,
            size=(n,),
            device=self.device,
            dtype=torch.long,
        )

    def sample(self, model: nn.Module, n: int) -> torch.Tensor:
        was_training = model.training
        model.eval()

        with torch.no_grad():
            x = torch.randn(
                (n, self.channels, self.img_size, self.img_size),
                device=self.device,
            )

            for i in reversed(range(1, self.noise_steps)):
                t = torch.full((n,), i, device=self.device, dtype=torch.long)
                predicted_noise = model(x, t)

                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]

                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)

                x = 1 / torch.sqrt(alpha) * (
                    x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
                ) + torch.sqrt(beta) * noise

        if was_training:
            model.train()

        return x


def make_mnist_loader(
    data_dir: Path,
    batch_size: int,
    img_size: int,
    num_workers: int,
) -> DataLoader:
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def save_samples(samples: torch.Tensor, path: Path, nrow: int = 4) -> None:
    from torchvision.utils import save_image

    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (samples.clamp(-1, 1) + 1) / 2
    save_image(samples, str(path), nrow=nrow)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")

    data_dir = Path(args.data_dir)
    base_out_dir = Path(args.out_dir)
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = base_out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (base_out_dir / "latest_run.txt").write_text(str(out_dir), encoding="utf-8")
    print(f"run_dir: {out_dir}")

    loader = make_mnist_loader(
        data_dir=data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )

    model = TinyUNet(
        in_channels=1,
        out_channels=1,
        base_channels=args.base_channels,
        time_dim=args.time_dim,
    ).to(device)
    diffusion = Diffusion(
        noise_steps=args.noise_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        img_size=args.img_size,
        channels=1,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()

        for batch_idx, (images, _) in enumerate(loader, start=1):
            images = images.to(device)

            t = diffusion.sample_timesteps(images.shape[0])
            x_t, noise = diffusion.noise_images(images, t)
            predicted_noise = model(x_t, t)
            loss = mse(noise, predicted_noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            global_step += 1
            if global_step % args.log_interval == 0:
                print(
                    f"epoch={epoch} step={global_step} "
                    f"batch={batch_idx} loss={loss.item():.4f}"
                )

            if args.max_batches and batch_idx >= args.max_batches:
                break

        samples = diffusion.sample(model, n=args.sample_count)
        save_samples(samples, out_dir / f"samples_epoch_{epoch:03d}.png")

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
        }
        torch.save(checkpoint, out_dir / "last.pt")
        print(f"saved: {out_dir / 'last.pt'}")
        print(f"saved: {out_dir / f'samples_epoch_{epoch:03d}.png'}")


def smoke_test(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")

    model = TinyUNet(
        in_channels=1,
        out_channels=1,
        base_channels=args.base_channels,
        time_dim=args.time_dim,
    ).to(device)
    diffusion = Diffusion(
        noise_steps=min(args.noise_steps, 50),
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        img_size=args.img_size,
        channels=1,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    images = torch.randn(4, 1, args.img_size, args.img_size, device=device)
    t = diffusion.sample_timesteps(images.shape[0])
    x_t, noise = diffusion.noise_images(images, t)
    predicted_noise = model(x_t, t)
    loss = mse(noise, predicted_noise)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    samples = diffusion.sample(model, n=4)

    print(f"images.shape          = {tuple(images.shape)}")
    print(f"t.shape               = {tuple(t.shape)}")
    print(f"x_t.shape             = {tuple(x_t.shape)}")
    print(f"noise.shape           = {tuple(noise.shape)}")
    print(f"predicted_noise.shape = {tuple(predicted_noise.shape)}")
    print(f"samples.shape         = {tuple(samples.shape)}")
    print(f"loss                  = {loss.item():.4f}")


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Minimal DDPM on MNIST.")

    parser.add_argument("--smoke", action="store_true", help="Run a random tensor smoke test.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--data-dir", type=str, default=str(here / "data"))
    parser.add_argument("--out-dir", type=str, default=str(here / "runs" / "mnist"))
    parser.add_argument("--run-name", type=str, default="")

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)

    parser.add_argument("--img-size", type=int, default=28)
    parser.add_argument("--noise-steps", type=int, default=200)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.02)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--time-dim", type=int, default=128)
    parser.add_argument("--sample-count", type=int, default=16)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke:
        smoke_test(args)
    else:
        train(args)
