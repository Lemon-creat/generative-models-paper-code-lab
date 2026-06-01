import argparse
from pathlib import Path

import torch

from ddpm_project.checkpoint import load_checkpoint
from ddpm_project.config import config_from_dict
from ddpm_project.trainer import build_diffusion, build_model
from ddpm_project.utils import get_device, save_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample from a DDPM checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = config_from_dict(raw_checkpoint["config"])
    device = get_device(config.train.device, force_cpu=args.cpu)

    model = build_model(config).to(device)
    load_checkpoint(checkpoint_path, model, optimizer=None, map_location=device)
    diffusion = build_diffusion(config, device)
    samples = diffusion.sample(model, args.num_samples)

    out_path = Path(args.out) if args.out else checkpoint_path.parent / "samples_from_checkpoint.png"
    save_samples(samples, out_path)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()

