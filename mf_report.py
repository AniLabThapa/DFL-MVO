"""
Reporting for the MF-DFL experiment: tables + figures.

Tables : mf_full_grid_TEST.csv, mf_per_seed_TEST.csv,
         mf_selected_per_lambda_TEST.csv, mf_main_table.csv,
         table4_beta_sensitivity.csv
Figures: mf_comparison.png        (selected models: Sharpe / MSE / MF err / regret)
         mf_beta_sensitivity.png  (metrics vs beta, one column per lambda)
         mf_scaling_lam{L}.png    (log F_q(s) vs log s: realized vs predicted)
         mf_wealth_lam{L}.png     (cumulative test wealth)
"""

import glob
import os

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mf_dfa import make_mfdfa, rolling_mf_table

METRICS = (
    "return",
    "sharpe",
    "sortino",
    "mdd",
    "wealth",
    "mse",
    "rmse",
    "mae",
    "da",
    "r2_zero",
    "mf_err",  # in-objective: rolling blocks, same scales/q as training
    "logFq_err",  # out-of-objective: whole test sequence, wider scales / q
    "h_err",
    "regret",
)
METHODS = ("MSE", "MSE+MF", "DFL", "MF-DFL")
COLORS = {
    "MSE": "tab:gray",
    "MSE+MF": "tab:green",
    "DFL": "tab:blue",
    "MF-DFL": "tab:red",
}


def method_name(alpha, beta):
    if alpha == 0:
        return "MSE" if beta == 0 else "MSE+MF"
    if alpha == 1.0:
        return "DFL" if beta == 0 else "MF-DFL"
    return f"a{alpha}_b{beta}"


def agg(dicts, key):
    v = [d[key] for d in dicts]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def mean_regret(w_hat, w_opt, cov, mu_star, lam):
    """Mean over test days of f(w_hat) - f(w_opt), f(w) = lam*w'Sigma w - mu*'w."""

    def f(w):
        return lam * np.einsum("ti,tij,tj->t", w, cov, w) - np.einsum(
            "ti,ti->t", mu_star, w
        )

    return float(np.mean(f(w_hat) - f(w_opt)))


def make_main_table(selected):
    """'mean ± std' strings for the paper table (validation-selected models)."""
    fmt = {
        "return": 3,
        "sharpe": 3,
        "sortino": 3,
        "mdd": 3,
        "wealth": 3,
        "mse": 6,
        "rmse": 5,
        "mae": 5,
        "da": 3,
        "mf_err": 3,
        "logFq_err": 4,
        "h_err": 4,
        "regret": 5,
    }
    rows = []
    for _, r in selected.iterrows():
        row = {
            "lambda": r["lambda"],
            "method": r["method"],
            "alpha": r["alpha"],
            "beta": r["beta"],
        }
        for k, d in fmt.items():
            row[k] = f"{r[k + '_mean']:.{d}f} ± {r[k + '_std']:.{d}f}"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_selected(selected, out_dir):
    panels = [
        ("sharpe", "Test Sharpe (↑)"),
        ("mse", "Test MSE (↓)"),
        ("mf_err", "Test MF error (↓)"),
        ("regret", "Test regret (↓)"),
    ]
    methods = [m for m in METHODS if m in set(selected["method"])]
    lams = sorted(selected["lambda"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    w = 0.8 / max(len(methods), 1)
    for ax, (key, title) in zip(axes.ravel(), panels):
        for i, m in enumerate(methods):
            d = selected[selected["method"] == m].set_index("lambda").reindex(lams)
            ax.bar(
                np.arange(len(lams)) + i * w,
                d[f"{key}_mean"],
                w,
                yerr=d[f"{key}_std"],
                capsize=2,
                label=m,
                color=COLORS[m],
            )
        ax.set_xticks(np.arange(len(lams)) + w * (len(methods) - 1) / 2)
        ax.set_xticklabels(lams)
        ax.set_xlabel(r"$\lambda$")
        ax.set_title(title)
        if key == "mse":
            ax.set_yscale("log")
    axes[0, 0].legend()
    fig.suptitle("Validation-selected models on TEST (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mf_comparison.png"), dpi=150)
    plt.close(fig)


def plot_beta_sensitivity(full, out_dir):
    lams = sorted(full["lambda"].unique())
    alphas = sorted(full["alpha"].unique())
    betas = sorted(full["beta"].unique())
    panels = [
        ("sharpe", "Test Sharpe"),
        ("mse", "Test MSE"),
        ("mf_err", "Test MF error"),
    ]
    fig, axes = plt.subplots(
        len(panels),
        len(lams),
        figsize=(4 * len(lams), 3.2 * len(panels)),
        squeeze=False,
    )
    x = np.arange(len(betas))
    for c, lam in enumerate(lams):
        for r, (key, title) in enumerate(panels):
            ax = axes[r, c]
            for a in alphas:
                d = (
                    full[(full["lambda"] == lam) & (full["alpha"] == a)]
                    .set_index("beta")
                    .reindex(betas)
                )
                ax.errorbar(
                    x,
                    d[f"{key}_mean"],
                    yerr=d[f"{key}_std"],
                    marker="o",
                    capsize=2,
                    label=rf"$\alpha$={a}",
                )
            ax.set_xticks(x)
            ax.set_xticklabels(betas)
            if key == "mse":
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(rf"$\lambda$ = {lam}")
            if c == 0:
                ax.set_ylabel(title)
            if r == len(panels) - 1:
                ax.set_xlabel(r"$\beta$ (MF weight)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(r"Sensitivity to MF weight $\beta$ (test, mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mf_beta_sensitivity.png"), dpi=150)
    plt.close(fig)


def _mean_logF(arr, mf, step=1):
    t = rolling_mf_table(
        torch.as_tensor(np.asarray(arr), dtype=torch.float32), mf, step
    )
    return t.mean(dim=(0, 1)).numpy()  # (Q,S)


def plot_scaling(pred_dir, selected, mf_cfg, block_len, out_dir):
    mf = make_mfdfa(mf_cfg, block_len)
    logs = np.log(np.array(mf.scales, float))
    Q = len(mf.qs)
    for lam in sorted(selected["lambda"].unique()):
        curves, real = {}, None
        for _, r in selected[selected["lambda"] == lam].iterrows():
            fs = sorted(
                glob.glob(
                    os.path.join(pred_dir, f"l{lam}_a{r['alpha']}_b{r['beta']}_s*.npz")
                )
            )
            if not fs:
                continue
            curves[r["method"]] = np.stack(
                [_mean_logF(np.load(f)["mu_hat"], mf) for f in fs]
            )
            if real is None:
                real = _mean_logF(np.load(fs[0])["mu_star"], mf)
        if real is None:
            continue

        fig, axes = plt.subplots(2, Q, figsize=(4 * Q, 7), squeeze=False)
        for qi, q in enumerate(mf.qs):
            for row, shape_only in ((0, False), (1, True)):
                ax = axes[row, qi]
                yr = real[qi] - (real[qi].mean() if shape_only else 0)
                ax.plot(logs, yr, "k-o", lw=2.2, label="Realized")
                for name, arr in curves.items():
                    a = arr[:, qi, :]
                    if shape_only:
                        a = a - a.mean(1, keepdims=True)
                    m = a.mean(0)
                    s = a.std(0, ddof=1) if len(a) > 1 else np.zeros_like(m)
                    ax.plot(logs, m, marker="o", color=COLORS[name], label=name)
                    ax.fill_between(logs, m - s, m + s, color=COLORS[name], alpha=0.15)
            axes[0, qi].set_title(f"q = {q:g}")
            axes[1, qi].set_xlabel("log s")
        axes[0, 0].set_ylabel("log F_q(s)")
        axes[1, 0].set_ylabel("shape (level removed)")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(
            rf"Scaling functions, $\lambda$={lam} (test, mean ± std over seeds)"
        )
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"mf_scaling_lam{lam}.png"), dpi=150)
        plt.close(fig)


def write_table4(full, out_dir):
    """Beta sensitivity table."""
    cols = [
        "lambda",
        "alpha",
        "beta",
        "return_mean",
        "return_std",
        "sharpe_mean",
        "sharpe_std",
        "mdd_mean",
        "mdd_std",
        "mf_err_mean",
        "mf_err_std",
    ]
    full[cols].sort_values(["lambda", "alpha", "beta"]).to_csv(
        os.path.join(out_dir, "table4_beta_sensitivity.csv"), index=False
    )


def plot_wealth(out, lam, configs, fig_dir):
    """configs: {method_name: (alpha, beta)}"""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, (a, b) in configs.items():
        fs = sorted(glob.glob(os.path.join(out, "preds", f"l{lam}_a{a}_b{b}_s*.npz")))
        if not fs:
            continue
        W = np.array([np.cumprod(1 + np.load(f)["daily"]) for f in fs])
        ax.plot(W.mean(0), label=name, color=COLORS.get(name))
        ax.fill_between(
            range(W.shape[1]), W.min(0), W.max(0), alpha=0.15, color=COLORS.get(name)
        )
    ax.set(
        title=rf"Cumulative test wealth, $\lambda$={lam}",
        xlabel="Test day",
        ylabel="Wealth",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"mf_wealth_lam{lam}.png"), dpi=150)
    plt.close(fig)
