import torch
import torch.nn as nn


class Diffusion:
    def __init__(
        self,
        noise_steps: int,
        beta_start: float,
        beta_end: float,
        img_size: int,
        channels: int,
        device: torch.device | str,
    ):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.channels = channels
        self.device = torch.device(device)

        self.beta = torch.linspace(beta_start, beta_end, noise_steps, device=self.device)
        self.alpha = 1.0 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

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

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(
            low=1,
            high=self.noise_steps,
            size=(batch_size,),
            device=self.device,
            dtype=torch.long,
        )

    def sample(self, model: nn.Module, batch_size: int) -> torch.Tensor:
        was_training = model.training
        model.eval()

        with torch.no_grad():
            x = torch.randn(
                (batch_size, self.channels, self.img_size, self.img_size),
                device=self.device,
            )

            for i in reversed(range(1, self.noise_steps)):
                t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
                predicted_noise = model(x, t)

                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]
                noise = torch.randn_like(x) if i > 1 else torch.zeros_like(x)

                x = 1 / torch.sqrt(alpha) * (
                    x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
                ) + torch.sqrt(beta) * noise

        if was_training:
            model.train()

        return x

