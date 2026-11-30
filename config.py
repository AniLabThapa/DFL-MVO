"""
Configuration for DFL-MVO experiments (+ multifractal extension).

Based on:
"Return Prediction for Mean-Variance Portfolio Selection: How Decision-Focused
Learning Shapes Forecasting Models" (Lee, Jeon, Bae, Lee, ICAIF 2025).

Note: fields not used by the MF pipeline (ks, long_only, fully_invested,
n_seeds, persistent_workers, prefetch_factor, get_default_config) are kept
because the baseline / Table-1 scripts may still read them. Delete them only
if you have confirmed that nothing else imports them.
"""

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class DataConfig:
    universe: str = "dow30"
    start_date: str = "2010-01-01"
    end_date: str = "2024-12-31"
    lookback: int = 60
    train_end: str = "2018-12-31"
    val_end: str = "2020-12-31"
    cache_dir: str = "./data/cache"


@dataclass
class ModelConfig:
    hidden_dim: int = None
    n_hidden_layers: int = None
    dropout: float = None
    activation: str = "relu"


@dataclass
class MVOConfig:
    lambdas: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 5.0])
    # k values used ONLY by the separate Table 1 script, not the main grid
    ks: List[int] = field(default_factory=lambda: [1, 5, 10])
    # k=1 => w <= 1, matching Eq. (4) literally. Used for Table 2 / Figures 2-5.
    default_k: int = 1
    long_only: bool = True
    fully_invested: bool = True


@dataclass
class MFConfig:
    """
    Differentiable MF-DFA configuration.

    The regularizer matches predicted and realized log generalized
    fluctuation functions log F_q(s).

    With block_len=64 keep scales <= 16: s=32 gives only 2 segments
    (forward and backward segments are identical when T % s == 0), so
    F_q(s) is estimated from two numbers. For s=32 use block_len=128.
    """

    block_len: int = 64
    scales: List[int] = field(default_factory=lambda: [8, 12, 16])
    qs: List[float] = field(default_factory=lambda: [1.0, 2.0, 4.0])
    order: int = 1
    betas: List[float] = field(default_factory=lambda: [0.0, 0.1, 0.5, 1.0])

    def __post_init__(self):
        if self.block_len <= 0:
            raise ValueError("block_len must be positive.")
        if not self.scales:
            raise ValueError("At least one MF-DFA scale is required.")
        if not self.qs:
            raise ValueError("At least one q value is required.")
        if self.order < 0:
            raise ValueError("Polynomial order must be non-negative.")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("MF-DFA scales must be unique.")
        if any(s < self.order + 2 or s > self.block_len // 2 for s in self.scales):
            raise ValueError(
                "Each scale must satisfy order + 2 <= scale <= block_len // 2."
            )


@dataclass
class TrainConfig:
    alphas: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    n_seeds: int = 5
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    epochs: int = 200
    patience: int = 20
    batch_size: int | None = None
    lr: float | None = None
    weight_decay: float | None = None
    optimizer: str = "adamw"
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_workers: int = 8
    persistent_workers: bool = True
    prefetch_factor: int = 4
    grad_clip: float = 5.0
    show_progress: bool = True


@dataclass
class PathConfig:
    baseline_results_dir: str = "./outputs/results"
    checkpoint_dir: str = "./outputs/checkpoints"
    results_dir: str = "./outputs/results"
    figures_dir: str = "./outputs/figures"
    log_dir: str = "./outputs/logs"


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mvo: MVOConfig = field(default_factory=MVOConfig)
    mf: MFConfig = field(default_factory=MFConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    experiment_name: str = "dfl_mvo_dow30"
    n_optuna_trials: int = 30
    optuna_pruner: str = "hyperband"  # "median" | "hyperband"
    optuna_search_epoch_cap: int = 200


def get_default_config() -> ExperimentConfig:
    return ExperimentConfig()
