"""
Evaluation and analysis reproducing the paper's empirical results:

- Table 1: average number of active assets per (k, lambda) x {MSE, DFL}
- Table 2: annualized return / Sharpe / MDD / terminal wealth per (lambda, alpha)
- Figure 2: MSE loss & regret vs. alpha
- Figure 3: prediction bias polarization across Up/Down asset groups vs. alpha
- Figure 4: predicted-return distributions for IN vs OUT portfolio groups
- Figure 5: time series of prediction bias for top-weighted vs bottom-weighted
  assets, contrasting alpha=0 (MSE) with alpha=1 (pure DFL)
"""
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from models.mvo_layer import DifferentiableMVOLayer
from utils import portfolio_metrics, active_assets_count


def select_best_config(val_grouped, alphas, lambdas, metric="sharpe"):
    """Select (alpha*, lambda*) using ONLY validation performance, averaged
    over seeds. Also tracks the best pure-MSE (alpha=0) config separately,
    so Table B can report a fair, equally-tuned MSE baseline."""
    rows = []
    best_score, best_alpha, best_lam = -np.inf, None, None
    best_mse_score, best_mse_lam = -np.inf, None

    for lam in lambdas:
        for alpha in alphas:
            bts = val_grouped[lam][alpha]
            score = float(np.mean([b["metrics"]["sharpe"] for b in bts]))
            rows.append({"alpha": alpha, "lambda": lam,
                         "val_sharpe_mean": score,
                         "val_sharpe_std": float(np.std([b["metrics"]["sharpe"] for b in bts]))})

            if score > best_score:
                best_score, best_alpha, best_lam = score, alpha, lam
            if alpha == 0.0 and score > best_mse_score:
                best_mse_score, best_mse_lam = score, lam

    table = pd.DataFrame(rows).sort_values(["lambda", "alpha"]).reset_index(drop=True)
    return best_alpha, best_lam, best_mse_lam, table
@torch.no_grad()
def predict_all(model, dataset, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (mu_hat, mu_star, cov) for every sample in the dataset, in order."""
    model.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    mu_hats, mu_stars, covs = [], [], []
    for x, y, cov in loader:
        x = x.to(device)
        mu_hat = model(x).cpu().numpy()
        mu_hats.append(mu_hat)
        mu_stars.append(y.numpy())
        covs.append(cov.numpy())
    return np.concatenate(mu_hats), np.concatenate(mu_stars), np.concatenate(covs)

def compute_regret(mu_hat, mu_star, cov, lam, max_weight_k=None, batch_size=64):
    """Regret(w*(mu_hat), mu*) = f(w*(mu_hat), mu*) - f(w*(mu*), mu*), averaged
    over the test set, matching Eq. 11."""
    n_assets = mu_hat.shape[1]
    layer = DifferentiableMVOLayer(n_assets=n_assets, lam=lam, max_weight_k=max_weight_k)
    regrets = []
    with torch.no_grad():
        for i in range(0, len(mu_hat), batch_size):
            mu_hat_b = torch.from_numpy(mu_hat[i:i+batch_size]).float()
            mu_star_b = torch.from_numpy(mu_star[i:i+batch_size]).float()
            cov_b = torch.from_numpy(cov[i:i+batch_size]).float()

            w_hat = layer(mu_hat_b, cov_b)
            w_opt = layer(mu_star_b, cov_b)

            f_hat = lam * torch.einsum("bi,bij,bj->b", w_hat, cov_b, w_hat) - torch.einsum("bi,bi->b", mu_star_b, w_hat)
            f_opt = lam * torch.einsum("bi,bij,bj->b", w_opt, cov_b, w_opt) - torch.einsum("bi,bi->b", mu_star_b, w_opt)
            regrets.append((f_hat - f_opt).numpy())
    return np.concatenate(regrets)

@torch.no_grad()
def solve_weights(mu: np.ndarray, cov: np.ndarray, lam: float,
                   max_weight_k=None, batch_size: int = 64) -> np.ndarray:
    """Solve the MVO problem (no gradients needed) for a whole dataset of
    (mu, cov) pairs and return the resulting weights."""
    n_assets = mu.shape[1]
    layer = DifferentiableMVOLayer(n_assets=n_assets, lam=lam, max_weight_k=max_weight_k)
    weights = []
    for i in range(0, len(mu), batch_size):
        mu_b = torch.from_numpy(mu[i:i + batch_size]).float()
        cov_b = torch.from_numpy(cov[i:i + batch_size]).float()
        w = layer(mu_b, cov_b).numpy()
        weights.append(w)
    return np.concatenate(weights)


def backtest(model, test_dataset, lam: float, device, max_weight_k=None) -> Dict:
    """Runs the model over the test set, solves for portfolio weights each day,
    and computes realized daily portfolio returns and performance metrics
    (Table 2)."""
    mu_hat, mu_star, cov = predict_all(model, test_dataset, device)
    weights = solve_weights(mu_hat, cov, lam, max_weight_k)

    daily_returns = np.einsum("ti,ti->t", weights, mu_star)
    metrics = portfolio_metrics(daily_returns)
    n_active = active_assets_count(weights)

    return {
        "mu_hat": mu_hat, "mu_star": mu_star, "cov": cov, "weights": weights,
        "daily_returns": daily_returns, "metrics": metrics,
        "avg_active_assets": float(n_active.mean()), "std_active_assets": float(n_active.std()),
    }


# --------------------------------------------------------------------------- #
# Bias analysis
# --------------------------------------------------------------------------- #
def updown_bias(mu_hat: np.ndarray, mu_star: np.ndarray) -> Tuple[float, float]:
    """Figure 3: split assets (per day) into Up (mu_hat > 0) / Down (mu_hat <= 0)
    groups and report the average prediction bias (mu_hat - mu_star) for each."""
    bias = mu_hat - mu_star
    up_mask = mu_hat > 0
    down_mask = ~up_mask
    up_bias = bias[up_mask].mean() if up_mask.any() else 0.0
    down_bias = bias[down_mask].mean() if down_mask.any() else 0.0
    return float(up_bias), float(down_bias)


def inout_predicted_returns(mu_hat: np.ndarray, weights: np.ndarray,
                             tol: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    """Figure 4: split predicted returns into those for assets included in the
    portfolio (weight > tol) vs excluded, pooled across the whole test period."""
    in_mask = weights > tol
    return mu_hat[in_mask], mu_hat[~in_mask]


def top_bottom_bias_timeseries(mu_hat: np.ndarray, mu_star: np.ndarray,
                                weights: np.ndarray, dates, top_k: int = 3
                                ) -> Dict[str, np.ndarray]:
    """Figure 5: identify the top-k and bottom-k assets by *average* portfolio
    weight over the test period, then return each asset's prediction-bias time
    series (mu_hat - mu_star)."""
    bias = mu_hat - mu_star  # (T, N)
    avg_weight = weights.mean(axis=0)  # (N,)
    order = np.argsort(avg_weight)
    bottom_idx = order[:top_k]
    top_idx = order[-top_k:][::-1]

    series = {"dates": dates}
    for rank, idx in enumerate(top_idx, start=1):
        series[f"Top{rank}"] = bias[:, idx]
    for rank, idx in enumerate(bottom_idx, start=1):
        series[f"Bottom{rank}"] = bias[:, idx]
    return series


def active_assets_table(results_by_config: Dict[Tuple[str, int, float], Dict],
                         ks: List[int], lambdas: List[float]) -> Dict:
    """Assembles Table 1: average active-asset counts for MSE (alpha=0) vs DFL
    (alpha=1) across (k, lambda) combinations.

    results_by_config keys are (loss_name, k, lam) -> backtest() output dict.
    """
    table = {}
    for k in ks:
        for lam in lambdas:
            for loss_name in ["MSE", "DFL"]:
                key = (loss_name, k, lam)
                if key in results_by_config:
                    r = results_by_config[key]
                    table[key] = (r["avg_active_assets"], r["std_active_assets"])
    return table
