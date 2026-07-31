"""
Plotting routines reproducing Figures 2-5 of the paper.
All functions save a PNG to `outputs/figures/` and return the matplotlib Figure.
"""
import os
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


def plot_mse_and_regret_vs_alpha(results: Dict[float, Dict[float, Dict]],
                                  alphas: List[float], lambdas: List[float],
                                  out_dir: str = "./outputs/figures") -> None:
    """Figure 2: MSE loss (log scale) and regret vs alpha, one panel per lambda.
    `results[lam][alpha]` must contain keys 'mse_by_seed' and 'regret_by_seed'
    (lists over seeds) so we can show the seed distribution as a boxplot.
    """
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, len(lambdas), figsize=(4 * len(lambdas), 7), sharex=True)

    for col, lam in enumerate(lambdas):
        mse_data = [results[lam][a]["mse_by_seed"] for a in alphas]
        regret_data = [results[lam][a]["regret_by_seed"] for a in alphas]

        axes[0, col].boxplot(mse_data, positions=range(len(alphas)), widths=0.5)
        axes[0, col].set_yscale("log")
        axes[0, col].set_title(f"$\\lambda$ = {lam}")
        axes[0, col].set_xticks(range(len(alphas)))
        axes[0, col].set_xticklabels(alphas)
        if col == 0:
            axes[0, col].set_ylabel("MSE (log scale)")

        axes[1, col].boxplot(regret_data, positions=range(len(alphas)), widths=0.5)
        axes[1, col].set_xticks(range(len(alphas)))
        axes[1, col].set_xticklabels(alphas)
        axes[1, col].set_xlabel(r"$\alpha$")
        if col == 0:
            axes[1, col].set_ylabel("Regret")

    fig.suptitle("MSE and Regret losses vs. $\\alpha$ (Figure 2 reproduction)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure2_mse_regret_vs_alpha.png"), dpi=150)
    plt.close(fig)


def plot_updown_bias(bias_results: Dict[float, Dict[float, tuple]],
                      alphas: List[float], lambdas: List[float],
                      out_dir: str = "./outputs/figures") -> None:
    """Figure 3: Up/Down group prediction bias polarization vs alpha.
    bias_results[lam][alpha] = (up_bias, down_bias)
    """
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, len(lambdas), figsize=(4 * len(lambdas), 4), sharey=True)
    if len(lambdas) == 1:
        axes = [axes]

    for col, lam in enumerate(lambdas):
        up = [bias_results[lam][a][0] for a in alphas]
        down = [bias_results[lam][a][1] for a in alphas]
        axes[col].plot(alphas, up, "o-", label="Up Group Bias")
        axes[col].plot(alphas, down, "s-", label="Down Group Bias")
        axes[col].axhline(0, color="gray", linewidth=0.8)
        axes[col].set_title(f"$\\lambda$ = {lam}")
        axes[col].set_xlabel(r"$\alpha$")
        if col == 0:
            axes[col].set_ylabel("Prediction Bias")
            axes[col].legend()

    fig.suptitle("Prediction bias across Up/Down assets (Figure 3 reproduction)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure3_updown_bias.png"), dpi=150)
    plt.close(fig)


def plot_inout_distributions(dist_results: Dict[float, Dict[float, tuple]],
                              alphas: List[float], lambdas: List[float],
                              out_dir: str = "./outputs/figures") -> None:
    """Figure 4: histogram of predicted returns for IN vs OUT portfolio groups.
    dist_results[lam][alpha] = (in_returns_array, out_returns_array)
    """
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(len(lambdas), len(alphas),
                              figsize=(3.2 * len(alphas), 2.6 * len(lambdas)),
                              sharex=True)
    axes = np.atleast_2d(axes)

    for row, lam in enumerate(lambdas):
        for col, a in enumerate(alphas):
            in_ret, out_ret = dist_results[lam][a]
            ax = axes[row, col]
            ax.hist(in_ret, bins=30, alpha=0.6, label="IN", density=False)
            ax.hist(out_ret, bins=30, alpha=0.6, label="OUT", density=False)
            if row == 0:
                ax.set_title(f"$\\alpha$={a}")
            if col == 0:
                ax.set_ylabel(f"$\\lambda$={lam}\nDensity")
    axes[0, 0].legend()
    fig.suptitle("Predicted return distributions: IN vs OUT groups (Figure 4 reproduction)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure4_inout_distributions.png"), dpi=150)
    plt.close(fig)


def plot_topbottom_bias_timeseries(series_mse: Dict, series_dfl: Dict,
                                    out_dir: str = "./outputs/figures") -> None:
    """Figure 5: prediction bias time series for top/bottom-weighted assets
    under MSE (alpha=0) vs pure DFL (alpha=1)."""
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)

    for ax, series, title in zip(axes, [series_mse, series_dfl],
                                  [r"$\alpha=0$ (MSE)", r"$\alpha=1$ (DFL)"]):
        dates = series["dates"]
        for key, values in series.items():
            if key == "dates":
                continue
            ax.plot(dates, values, label=key, linewidth=1.0)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Date")
    axes[0].set_ylabel("Prediction Bias")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.autofmt_xdate()
    fig.suptitle("Prediction bias: top vs bottom-weighted assets (Figure 5 reproduction)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure5_topbottom_bias_timeseries.png"), dpi=150)
    plt.close(fig)
