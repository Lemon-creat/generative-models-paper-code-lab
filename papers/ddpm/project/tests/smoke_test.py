import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from ddpm_project.config import ExperimentConfig  # noqa: E402
from ddpm_project.trainer import build_diffusion, build_model  # noqa: E402
from ddpm_project.utils import get_device, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project DDPM smoke test.")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig()
    config.diffusion.noise_steps = 20
    config.model.base_channels = 16
    config.model.time_dim = 64

    set_seed(config.train.seed)
    device = get_device("auto", force_cpu=args.cpu)
    model = build_model(config).to(device)
    diffusion = build_diffusion(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.lr)
    mse = nn.MSELoss()

    images = torch.randn(4, config.data.channels, config.data.img_size, config.data.img_size, device=device)
    t = diffusion.sample_timesteps(images.shape[0])
    x_t, noise = diffusion.noise_images(images, t)
    predicted_noise = model(x_t, t)
    loss = mse(noise, predicted_noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    samples = diffusion.sample(model, batch_size=4)

    assert x_t.shape == images.shape
    assert noise.shape == images.shape
    assert predicted_noise.shape == images.shape
    assert samples.shape == images.shape
    assert torch.isfinite(loss)
    print("smoke ok")


if __name__ == "__main__":
    main()

