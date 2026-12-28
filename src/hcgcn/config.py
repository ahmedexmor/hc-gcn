"""Typed configuration dataclasses and YAML loader for HC-GCN."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_FUSION_MODES = ("learnable", "topology", "ckg", "average")
VALID_ADJ_NORMS = ("sym", "rw")


@dataclass
class ModelConfig:
    """Architectural hyperparameters (Section 4.1, Table 4)."""

    embedding_dim: int = 64
    num_layers: int = 3
    num_relations: int = 4
    fusion_mode: str = "learnable"
    adj_norm: str = "sym"

    def validate(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("model.embedding_dim must be positive.")
        if self.num_layers < 2:
            raise ValueError("model.num_layers must be >= 2 (2-hop anchor required by Eq. 8).")
        if self.num_relations <= 0:
            raise ValueError("model.num_relations must be positive.")
        if self.fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(f"model.fusion_mode must be one of {VALID_FUSION_MODES}.")
        if self.adj_norm not in VALID_ADJ_NORMS:
            raise ValueError(f"model.adj_norm must be one of {VALID_ADJ_NORMS}.")


@dataclass
class LossConfig:
    """Objective hyperparameters (Section 4.2-4.4, Section 6.1)."""

    tau: float = 0.15
    bpr_temperature: float | None = 0.15
    gamma: float = 1.5
    alpha_gravity: float = 0.1
    lambda_cl: float = 0.01
    lambda_cov: float = 0.05
    delta: float = 1e-3
    warmup_steps: int = 1500
    lambda_reg: float = 1e-4

    def validate(self) -> None:
        if self.tau <= 0:
            raise ValueError("loss.tau must be positive.")
        if self.bpr_temperature is not None and self.bpr_temperature <= 0:
            raise ValueError("loss.bpr_temperature must be positive or None.")
        if self.gamma <= 0:
            raise ValueError("loss.gamma must be positive.")
        if self.delta <= 0:
            raise ValueError("loss.delta must be positive.")
        if self.warmup_steps < 0:
            raise ValueError("loss.warmup_steps must be non-negative.")


@dataclass
class TrainingConfig:
    """Optimization and evaluation loop settings (Section 6.1)."""

    lr: float = 1e-3
    batch_size: int = 2048
    epochs: int = 150
    eval_every: int = 5
    patience: int = 5
    top_k: int = 20
    eval_chunk_size: int = 4096
    seed: int = 2026
    device: str = "auto"

    def validate(self) -> None:
        if self.lr <= 0:
            raise ValueError("training.lr must be positive.")
        if self.batch_size <= 0:
            raise ValueError("training.batch_size must be positive.")
        if self.epochs <= 0:
            raise ValueError("training.epochs must be positive.")
        if self.eval_every <= 0:
            raise ValueError("training.eval_every must be positive.")
        if self.top_k <= 0:
            raise ValueError("training.top_k must be positive.")


@dataclass
class DataConfig:
    """Dataset loading settings."""

    dataset_dir: str | None = None
    k_core: int = 10
    has_ckg: bool = False


@dataclass
class HCGCNConfig:
    """Top-level configuration bundle for HC-GCN training and evaluation."""

    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def validate(self) -> None:
        self.model.validate()
        self.loss.validate()
        self.training.validate()


def _filter_fields(cls: type[Any], values: dict[str, Any] | None) -> dict[str, Any]:
    if not values:
        return {}
    allowed = set(cls.__dataclass_fields__.keys())
    unknown = set(values.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return values


def load_config(path: str | Path | None) -> HCGCNConfig:
    """Load and validate an :class:`HCGCNConfig` from a YAML file.

    Returns default paper settings when ``path`` is ``None``.
    """
    if path is None:
        cfg = HCGCNConfig()
        cfg.validate()
        return cfg

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")

    cfg = HCGCNConfig(
        model=ModelConfig(**_filter_fields(ModelConfig, raw.get("model"))),
        loss=LossConfig(**_filter_fields(LossConfig, raw.get("loss"))),
        training=TrainingConfig(**_filter_fields(TrainingConfig, raw.get("training"))),
        data=DataConfig(**_filter_fields(DataConfig, raw.get("data"))),
    )
    cfg.validate()
    return cfg
