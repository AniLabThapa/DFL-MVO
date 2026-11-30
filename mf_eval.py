"""
Evaluation metrics for the MF-DFL experiment.

  forecast_metrics : RMSE / MAE / directional accuracy / R2 vs zero forecast
  sortino          : downside-risk adjusted return
  structure_errors : OUT-OF-OBJECTIVE multifractal check on the whole test
                     sequence (wider scales and q than the training loss).
                     `mf_err` in mf_dfa.mf_sequence_error is the in-objective one.
"""

from functools import lru_cache

import numpy as np
import torch

from mf_dfa import DifferentiableMFDFA

SCALES = (10, 16, 25, 40, 64, 100, 160, 250)
QS = tuple(float(q) for q in np.linspace(-4, 4, 9))


# --------------------------------------------------------------------------- #
# Forecast / portfolio metrics
# --------------------------------------------------------------------------- #
def forecast_metrics(mu_hat, mu_star, scale):
    """Errors are reported in ORIGINAL return units (divide by return_scale)."""
    e = (mu_hat - mu_star) / scale
    y = mu_star / scale
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "da": float(np.mean(np.sign(mu_hat) == np.sign(mu_star))),
        "r2_zero": float(1.0 - np.sum(e**2) / np.sum(y**2)),
    }


def sortino(daily, periods=252):
    daily = np.asarray(daily, dtype=float)
    down = np.sqrt(np.mean(np.minimum(daily, 0.0) ** 2))
    return 0.0 if down == 0 else float(daily.mean() / down * np.sqrt(periods))


# --------------------------------------------------------------------------- #
# Out-of-objective structure check
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _mf_module(T, scales, qs, order):
    return DifferentiableMFDFA(T, scales, qs, order)


@torch.no_grad()
def mf_structure_batch(seq, scales=SCALES, qs=QS, order=1):
    """seq: (T,N) -> per-asset logF (N,Q,S) and h (N,Q) = OLS slope of logF vs log s."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError("Expected (time, assets).")
    mf = _mf_module(seq.shape[0], tuple(scales), tuple(qs), order)
    logF = mf(torch.from_numpy(seq).unsqueeze(0))[0].numpy()  # (N,Q,S)
    x = np.log(np.array(mf.scales, float))
    x = x - x.mean()
    h = (logF * x).sum(-1) / (x**2).sum()
    return dict(logF=logF, h=h)


def structure_errors(mu_hat, mu_star, real_stats=None):
    p = mf_structure_batch(mu_hat)
    r = real_stats if real_stats is not None else mf_structure_batch(mu_star)
    return {
        "logFq_err": float(np.mean((p["logF"] - r["logF"]) ** 2)),
        "h_err": float(np.mean(np.abs(p["h"] - r["h"]))),
    }
