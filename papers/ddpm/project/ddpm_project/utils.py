from pathlib import Path

import torch


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str, force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_samples(samples: torch.Tensor, path: str | Path, nrow: int = 4) -> None:
    from torchvision.utils import save_image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (samples.clamp(-1, 1) + 1) / 2
    save_image(samples, str(path), nrow=nrow)

