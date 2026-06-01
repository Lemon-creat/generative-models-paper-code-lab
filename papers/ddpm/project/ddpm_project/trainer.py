from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ExperimentConfig
from .data import build_loader
from .diffusion import Diffusion
from .model import TinyUNet
from .utils import ensure_dir, get_device, save_samples, set_seed


def build_model(config: ExperimentConfig) -> TinyUNet:
    return TinyUNet(
        in_channels=config.data.channels,
        out_channels=config.data.channels,
        base_channels=config.model.base_channels,
        time_dim=config.model.time_dim,
    )


def build_diffusion(config: ExperimentConfig, device: torch.device) -> Diffusion:
    return Diffusion(
        noise_steps=config.diffusion.noise_steps,
        beta_start=config.diffusion.beta_start,
        beta_end=config.diffusion.beta_end,
        img_size=config.data.img_size,
        channels=config.data.channels,
        device=device,
    )


def run_training(
    config: ExperimentConfig,
    project_dir: Path,
    run_name: str = "",
    resume: str = "",
    force_cpu: bool = False,
    max_batches: int | None = None,
) -> Path:
    set_seed(config.train.seed)
    device = get_device(config.train.device, force_cpu=force_cpu)
    print(f"device: {device}")

    train_config = config.train
    if max_batches is not None:
        train_config = replace(train_config, max_batches=max_batches)
        config.train = train_config

    out_root = Path(train_config.out_dir)
    if not out_root.is_absolute():
        out_root = project_dir / out_root
    run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ensure_dir(out_root / run_name)
    (out_root / "latest_run.txt").write_text(str(run_dir), encoding="utf-8")
    print(f"run_dir: {run_dir}")

    loader = build_loader(config.data, project_dir)
    model = build_model(config).to(device)
    diffusion = build_diffusion(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.lr)
    mse = nn.MSELoss()

    start_epoch = 1
    global_step = 0
    if resume:
        checkpoint = load_checkpoint(resume, model, optimizer, map_location=device)
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        print(f"resumed: {resume}")

    for epoch in range(start_epoch, train_config.epochs + 1):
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
            if global_step % train_config.log_interval == 0:
                print(
                    f"epoch={epoch} step={global_step} "
                    f"batch={batch_idx} loss={loss.item():.4f}"
                )

            if train_config.max_batches and batch_idx >= train_config.max_batches:
                break

        if epoch % train_config.sample_every == 0:
            samples = diffusion.sample(model, train_config.sample_count)
            sample_path = run_dir / f"samples_epoch_{epoch:03d}.png"
            save_samples(samples, sample_path)
            print(f"saved: {sample_path}")

        checkpoint_path = run_dir / "last.pt"
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            config=config.to_dict(),
        )
        print(f"saved: {checkpoint_path}")

    return run_dir

