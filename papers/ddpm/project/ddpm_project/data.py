from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import DataConfig


def build_mnist_loader(config: DataConfig, project_dir: Path) -> DataLoader:
    from torchvision import datasets, transforms

    data_dir = Path(config.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_dir / data_dir

    transform = transforms.Compose(
        [
            transforms.Resize((config.img_size, config.img_size)),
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
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def build_loader(config: DataConfig, project_dir: Path) -> DataLoader:
    if config.dataset != "mnist":
        raise ValueError(f"Unsupported dataset: {config.dataset}")
    return build_mnist_loader(config, project_dir)

