import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DataConfig:
    dataset: str = "mnist"
    data_dir: str = "data"
    img_size: int = 28
    channels: int = 1
    batch_size: int = 64
    num_workers: int = 0


@dataclass
class ModelConfig:
    base_channels: int = 32
    time_dim: int = 128


@dataclass
class DiffusionConfig:
    noise_steps: int = 200
    beta_start: float = 1e-4
    beta_end: float = 0.02


@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 3e-4
    seed: int = 42
    device: str = "auto"
    out_dir: str = "runs/mnist"
    log_interval: int = 50
    sample_every: int = 1
    sample_count: int = 16
    max_batches: int = 0


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_dataclass(cls, values: dict[str, Any]):
    defaults = cls()
    for key, value in values.items():
        if not hasattr(defaults, key):
            raise ValueError(f"Unknown config key for {cls.__name__}: {key}")
        setattr(defaults, key, value)
    return defaults


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    values = json.loads(path.read_text(encoding="utf-8"))
    return ExperimentConfig(
        data=_build_dataclass(DataConfig, values.get("data", {})),
        model=_build_dataclass(ModelConfig, values.get("model", {})),
        diffusion=_build_dataclass(DiffusionConfig, values.get("diffusion", {})),
        train=_build_dataclass(TrainConfig, values.get("train", {})),
    )


def config_from_dict(values: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        data=_build_dataclass(DataConfig, values.get("data", {})),
        model=_build_dataclass(ModelConfig, values.get("model", {})),
        diffusion=_build_dataclass(DiffusionConfig, values.get("diffusion", {})),
        train=_build_dataclass(TrainConfig, values.get("train", {})),
    )

