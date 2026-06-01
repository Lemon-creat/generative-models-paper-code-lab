import argparse
from pathlib import Path

from ddpm_project.config import load_config
from ddpm_project.trainer import run_training


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train project-level DDPM.")
    parser.add_argument("--config", type=str, default=str(here / "configs" / "mnist.json"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    config = load_config(args.config)
    run_training(
        config=config,
        project_dir=project_dir,
        run_name=args.run_name,
        resume=args.resume,
        force_cpu=args.cpu,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()

