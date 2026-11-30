"""
General utilities: reproducibility, device management, and portfolio metrics
(annualized return, Sharpe ratio, maximum drawdown, terminal wealth) used to
reproduce Table 2 of the paper.
"""

import os
import random
import logging

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "cuda") -> torch.device:
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def get_logger(name: str, log_dir: str = "./outputs/logs") -> logging.Logger:
    ensure_dirs(log_dir)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def build_checkpoint_path(
    checkpoint_dir,
    experiment_name,
    max_weight_k,
    mse_scale,
    weight_decay,
    hidden_dim,
    dropout,
    alpha,
    lam,
    seed,
    beta: float = 0.0,
    tag: str = "",
):
    """beta/tag are appended only when set, so old checkpoint names stay valid.
    Use `tag` for anything else that changes the trained model but is not in
    the name (e.g. 'rs20_cr0.0001' = return_scale / cov_ridge), otherwise a
    resumed run can silently load a checkpoint trained on different data."""
    beta_part = f"_beta{beta}" if beta > 0 else ""
    tag_part = f"_{tag}" if tag else ""
    return os.path.join(
        checkpoint_dir,
        f"{experiment_name}_k{max_weight_k}_ms{mse_scale}_wd{weight_decay}_"
        f"hd{hidden_dim}_do{dropout}_alpha{alpha}{beta_part}_lambda{lam}_seed{seed}"
        f"{tag_part}.pt",
    )


# --------------------------------------------------------------------------- #
# Portfolio performance metrics (Table 2 in the paper)
# --------------------------------------------------------------------------- #
def annualized_return(daily_returns: np.ndarray, periods_per_year: int = 252) -> float:
    daily_returns = np.asarray(daily_returns, dtype=float)
    n = len(daily_returns)
    if n == 0:
        return 0.0
    cum = np.prod(1.0 + daily_returns)
    return cum ** (periods_per_year / n) - 1.0


def sharpe_ratio(
    daily_returns: np.ndarray, risk_free: float = 0.0, periods_per_year: int = 252
) -> float:
    daily_returns = np.asarray(daily_returns, dtype=float)
    excess = daily_returns - risk_free / periods_per_year
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return (excess.mean() / std) * np.sqrt(periods_per_year)


def max_drawdown(daily_returns: np.ndarray) -> float:
    daily_returns = np.asarray(daily_returns, dtype=float)
    wealth = np.cumprod(1.0 + daily_returns)
    running_max = np.maximum.accumulate(wealth)
    drawdown = (running_max - wealth) / running_max
    return float(np.max(drawdown)) if len(drawdown) else 0.0


def terminal_wealth(daily_returns: np.ndarray, initial: float = 1.0) -> float:
    daily_returns = np.asarray(daily_returns, dtype=float)
    return float(initial * np.prod(1.0 + daily_returns))


def portfolio_metrics(daily_returns: np.ndarray) -> dict:
    return {
        "return": annualized_return(daily_returns),
        "sharpe": sharpe_ratio(daily_returns),
        "mdd": max_drawdown(daily_returns),
        "wealth": terminal_wealth(daily_returns),
    }


def active_assets_count(weights: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Number of assets with weight > tol, per row (per rebalancing date)."""
    return (weights > tol).sum(axis=-1)
