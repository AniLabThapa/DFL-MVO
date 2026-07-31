"""
Configuration for DFL-MVO experiments.

Reproduces the experimental setup described in:
"Return Prediction for Mean-Variance Portfolio Selection: How Decision-Focused
Learning Shapes Forecasting Models" (Lee, Jeon, Bae, Lee, ICAIF 2025).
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

    cache_dir: str="./data/cache"

    synthetic_seed: int = 0 


@dataclass
class ModelConfig:
    hidden_dim: int = 128
    n_hidden_layers: int = 4             # "4-layer MLP" per paper
    dropout: float = 0.1
    activation: str = "relu"


@dataclass
class MVOConfig:
    lambdas: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 5.0])
    max_weight_k: int = None             # if set, w_i <= 1/k (Table 1 style experiment)
    long_only: bool = True               # 0 <= w_i <= 1
    fully_invested: bool = True          # sum(w_i) == 1


@dataclass
class TrainConfig:
    alphas: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    n_seeds: int = 5
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    epochs: int = 200
    patience: int = 20                   # early stopping patience
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 0.0
    mse_scale: float = 1.0               # scalar to match MSE/MVO loss magnitudes
    optimizer: str = "adamw"
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_workers: int = 2
    grad_clip: float = 5.0
    show_progress: bool = False  # set True for interactive tqdm progress bars


@dataclass
class PathConfig:
    checkpoint_dir: str = "./outputs/checkpoints"
    results_dir: str = "./outputs/results"
    figures_dir: str = "./outputs/figures"
    log_dir: str = "./outputs/logs"


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mvo: MVOConfig = field(default_factory=MVOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    experiment_name: str = "dfl_mvo_dow30"


def get_default_config() -> ExperimentConfig:
    return ExperimentConfig()
