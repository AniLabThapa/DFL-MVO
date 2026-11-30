"""
Sensitivity report across MF design choices (block length T, scales, q set,
level vs shape matching). Each setting is one run of main_mf.py with its own
--run_tag; this script collects them. Beta/alpha sensitivity inside a run is
already in mf_beta_sensitivity.png.

  python main_mf.py --run_tag base
  python main_mf.py --run_tag T128   --block_len 128 --mf_scales 8 16 32 64
  python main_mf.py --run_tag q24    --mf_qs 2 4
  python main_mf.py --run_tag sc2    --mf_scales 16 32
  python mf_sensitivity.py --exp_dir ./outputs/dfl_mvo_dow30

Per run and lambda: validation-selected MF-DFL vs validation-selected DFL of the
SAME run (same batching), so deltas isolate the MF term.
Outputs: mf_sensitivity_summary.csv, mf_sensitivity_summary.png
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def best(df, method):
    c = df[df["method"] == method]
    return None if c.empty else c.loc[c["val_sharpe_mean"].idxmax()]


def collect(exp_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(exp_dir, "results_mf*"))):
        cfg_p, grid_p = os.path.join(d, "mf_run_config.json"), os.path.join(
            d, "mf_full_grid_TEST.csv"
        )
        if not (os.path.exists(cfg_p) and os.path.exists(grid_p)):
            continue
        mf = json.load(open(cfg_p))["mf"]
        full = pd.read_csv(grid_p)
        name = os.path.basename(d).replace("results_mf", "").strip("_") or "default"
        setting = f"T={mf['block_len']}, s={mf['scales']}, q={mf['qs']}, ord={mf['order']}"
        for lam in sorted(full["lambda"].unique()):
            sub = full[full["lambda"] == lam]
            mfd = best(sub, "MF-DFL")
            if mfd is None:
                continue
            base = sub[(sub["alpha"] == mfd["alpha"]) & (sub["beta"] == 0)]
            if base.empty:
                continue
            dfl = base.iloc[0]
            rows.append(
                {
                    "run": name,
                    "setting": setting,
                    "lambda": lam,
                    "alpha_mf": mfd["alpha"],
                    "beta_mf": mfd["beta"],
                    "sharpe_dfl": dfl["sharpe_mean"],
                    "sharpe_mf": mfd["sharpe_mean"],
                    "d_sharpe": mfd["sharpe_mean"] - dfl["sharpe_mean"],
                    "mse_ratio": mfd["mse_mean"] / dfl["mse_mean"],
                    "mf_err_ratio": mfd["logFq_err_mean"] / dfl["logFq_err_mean"],
                    "h_err_ratio": mfd["h_err_mean"] / dfl["h_err_mean"],
                    "d_regret": mfd["regret_mean"] - dfl["regret_mean"],
                    "d_mdd": mfd["mdd_mean"] - dfl["mdd_mean"],
                }
            )
    return pd.DataFrame(rows)


def plot(df, out):
    runs = list(df["run"].unique())
    lams = sorted(df["lambda"].unique())
    panels = [
        ("d_sharpe", "Δ Sharpe vs DFL (>0 better)", 0.0),
        ("mf_err_ratio", "MF error ratio vs DFL (<1 better)", 1.0),
        ("mse_ratio", "MSE ratio vs DFL (<1 better)", 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    w = 0.8 / max(len(runs), 1)
    for ax, (key, title, ref) in zip(axes, panels):
        for i, run in enumerate(runs):
            d = df[df["run"] == run].set_index("lambda").reindex(lams)
            ax.bar(np.arange(len(lams)) + i * w, d[key], w, label=run)
        ax.axhline(ref, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(lams)) + w * (len(runs) - 1) / 2)
        ax.set_xticklabels(lams)
        ax.set_xlabel(r"$\lambda$")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Sensitivity of MF-DFL to MF design choices (test, validation-selected)"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", default="./outputs/dfl_mvo_dow30")
    a = ap.parse_args()
    df = collect(a.exp_dir)
    if df.empty:
        raise SystemExit(
            "No finished runs found (need mf_run_config.json + mf_full_grid_TEST.csv)."
        )
    os.makedirs(os.path.join(a.exp_dir, "sensitivity"), exist_ok=True)
    out = os.path.join(a.exp_dir, "sensitivity")
    df.to_csv(os.path.join(out, "mf_sensitivity_summary.csv"), index=False)
    plot(df, os.path.join(out, "mf_sensitivity_summary.png"))
    print(df.round(4).to_string(index=False))
    print("\nMean over lambdas:")
    print(
        df.groupby(["run", "setting"])[
            ["d_sharpe", "mf_err_ratio", "mse_ratio", "d_regret", "d_mdd"]
        ]
        .mean()
        .round(4)
        .to_string()
    )
