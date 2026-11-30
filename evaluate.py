"""
Prediction, portfolio construction and backtest.

Only what the MF-DFL pipeline and hyperparam_search use is kept here.
(Figure 2-5 helpers of the original paper and the old regret/selection code
were removed; keep your old evaluate.py as evaluate_paper.py if the original
paper-reproduction scripts still need them.)
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import portfolio_metrics, active_assets_count


@torch.no_grad()
def predict_all(model, dataset, device, batch_size, num_workers=0):
    model.eval()
    device_t = torch.device(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device_t.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )

    mu_hats, mu_stars, covs, Ls = [], [], [], []
    for x, y, cov, L in loader:
        mu_hats.append(model(x.to(device_t, non_blocking=True)).cpu().numpy())
        mu_stars.append(y.numpy())
        covs.append(cov.numpy())
        Ls.append(L.numpy())

    return (
        np.concatenate(mu_hats),
        np.concatenate(mu_stars),
        np.concatenate(covs),
        np.concatenate(Ls),
    )


@torch.no_grad()
def solve_weights(mu, L, lam, device, max_weight_k, batch_size):
    """MVO weights for predicted returns `mu`, using precomputed Cholesky factors L."""
    from models.mvo_cache import get_mvo_layer

    device_t = torch.device(device)
    layer = get_mvo_layer(mu.shape[1], lam, max_weight_k, device_t)

    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=device_t)
    L_t = torch.as_tensor(L, dtype=torch.float32, device=device_t)

    weights = []
    for i in range(0, len(mu_t), batch_size):
        w = layer(mu_t[i : i + batch_size], L=L_t[i : i + batch_size])
        weights.append(w.cpu())
    return torch.cat(weights, dim=0).numpy()


def backtest(model, test_dataset, lam, device, max_weight_k, batch_size, num_workers):
    mu_hat, mu_star, cov, L = predict_all(
        model, test_dataset, device, batch_size=batch_size, num_workers=num_workers
    )
    weights = solve_weights(mu_hat, L, lam, device, max_weight_k, batch_size)

    # returns were scaled by return_scale in the data pipeline -> undo it here
    daily_returns = np.einsum("ti,ti->t", weights, mu_star) / test_dataset.return_scale
    n_active = active_assets_count(weights)

    return {
        "mu_hat": mu_hat,
        "mu_star": mu_star,
        "cov": cov,
        "L": L,
        "weights": weights,
        "daily_returns": daily_returns,
        "metrics": portfolio_metrics(daily_returns),
        "avg_active_assets": float(n_active.mean()),
        "std_active_assets": float(n_active.std()),
    }
