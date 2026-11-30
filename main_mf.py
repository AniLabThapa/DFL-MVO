"""
Multifractal Structure-Preserving DFL (MF-DFL) experiment.

    L = alpha * L_regret + (1 - alpha) * mse_scale * L_MSE + beta * L_MF

Methods compared (selected per lambda on VALIDATION Sharpe, reported on TEST):
    MSE     : alpha=0, beta=0
    MSE+MF  : alpha=0, beta>0      (ablation: MF without the decision loss)
    DFL     : alpha=1, beta=0      (baseline)
    MF-DFL  : alpha=1, beta>0      (proposed)

Usage:
    python main_mf.py --quick
    python main_mf.py --seeds 10
    python main_mf.py --run_tag T128 --block_len 128 --mf_scales 8 16 32 64
    python main_mf.py --ref_unblocked      # extra reference: DFL with original batch-16 shuffling
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from config import (
    DataConfig,
    ModelConfig,
    MVOConfig,
    MFConfig,
    TrainConfig,
    ExperimentConfig,
)
from data.data_loader import load_dataset
from evaluate import backtest
from mf_dfa import precompute_block_targets, mf_sequence_error
from mf_eval import forecast_metrics, sortino, structure_errors
from oracle_cache import precompute_oracle, OracleAugmentedDataset
from parallel_worker import train_and_eval_one_config, load_checkpoint_model
from utils import ensure_dirs, get_logger
from mf_report import (
    METHODS,
    METRICS,
    method_name,
    agg,
    mean_regret,
    make_main_table,
    plot_selected,
    plot_beta_sensitivity,
    plot_scaling,
    write_table4,
    plot_wealth,
)

CODE_VERSION = "v7"  # bump whenever loss / MF / data code changes


# --------------------------------------------------------------------------- #
# CLI / config
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="MF-DFL experiments")
    p.add_argument("--universe", default="dow30", choices=["dow30", "sp100"])
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 1.0])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 0.5, 1.0, 5.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.1, 0.5, 1.0])
    p.add_argument(
        "--block_len",
        type=int,
        default=64,
        help="T consecutive days per batch / predicted sequence (ALL methods)",
    )
    p.add_argument("--mf_scales", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--mf_qs", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    p.add_argument("--mf_order", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--experiment_name", default="dfl_mvo")
    p.add_argument("--hparams", default=None, help="path to baseline best_hparams.json")
    p.add_argument(
        "--run_tag",
        default="",
        help="suffix for results/figures/logs dirs, one tag per sensitivity run",
    )
    p.add_argument(
        "--ref_unblocked",
        action="store_true",
        help="also train DFL (alpha=1,beta=0) with the original batch-16 shuffled "
        "batching, to show block batching itself does not change the baseline",
    )
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def build_config(args):
    cfg = ExperimentConfig()
    cfg.data = DataConfig(universe=args.universe, lookback=args.lookback)
    cfg.mvo = MVOConfig(lambdas=args.lambdas)
    cfg.mf = MFConfig(
        block_len=args.block_len,
        scales=args.mf_scales,
        qs=args.mf_qs,
        order=args.mf_order,
        betas=args.betas,
    )
    cfg.train = TrainConfig(
        alphas=args.alphas,
        n_seeds=args.seeds,
        seeds=list(range(args.seeds)),
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
    )
    cfg.experiment_name = f"{args.experiment_name}_{args.universe}"
    base = f"./outputs/{cfg.experiment_name}"
    cfg.paths.baseline_results_dir = f"{base}/results"  # where best_hparams.json lives
    sfx = f"_{args.run_tag}" if args.run_tag else ""
    cfg.paths.results_dir = f"{base}/results_mf{sfx}"
    cfg.paths.figures_dir = f"{base}/figures_mf{sfx}"
    cfg.paths.checkpoint_dir = f"{base}/checkpoints_mf"
    cfg.paths.log_dir = f"{base}/logs_mf{sfx}"

    if args.quick:
        cfg.train.epochs, cfg.train.patience = 3, 3
        cfg.train.seeds, cfg.train.n_seeds = [0], 1
        cfg.train.alphas = [0.0, 1.0]
        cfg.mf.betas = [0.0, 0.5]
        cfg.mvo.lambdas = [1.0]
    return cfg


def load_best_params(cfg, args):
    """Baseline hyperparameters (from the separate Optuna search)."""
    if args.quick:
        return dict(
            return_scale=20,
            mse_scale=100,
            cov_ridge=1e-4,
            weight_decay=1e-2,
            dropout=0.0,
            hidden_dim=16,
            n_hidden_layers=4,
            patience=3,
            lr=1e-4,
            batch_size=16,
            k=1,
        )

    path = args.hparams or os.path.join(
        cfg.paths.baseline_results_dir, "best_hparams.json"
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Baseline hyperparameters not found: {path}. "
            "Run hyperparam_search.py first or pass --hparams."
        )
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #
def run(cfg, bp, ref_unblocked=False):
    logger = get_logger(cfg.experiment_name + "_mf", cfg.paths.log_dir)
    ensure_dirs(cfg.paths.checkpoint_dir, cfg.paths.results_dir, cfg.paths.figures_dir)

    cfg.model = ModelConfig(
        hidden_dim=bp["hidden_dim"],
        n_hidden_layers=bp["n_hidden_layers"],
        dropout=bp["dropout"],
    )
    cfg.train.weight_decay = bp["weight_decay"]
    cfg.train.lr = bp["lr"]
    cfg.train.batch_size = bp["batch_size"]
    cfg.train.patience = bp["patience"]
    cfg.train.num_workers = 0
    cfg.train.log_dir = cfg.paths.log_dir
    cfg.train.show_progress = False

    k = cfg.mvo.default_k
    rs, cr, ms = bp["return_scale"], bp["cov_ridge"], bp["mse_scale"]
    exp_name = f"{cfg.experiment_name}_mf"
    mf = cfg.mf
    T = mf.block_len
    mf_sig = hashlib.md5(f"{T}_{mf.scales}_{mf.qs}_{mf.order}".encode()).hexdigest()[:8]

    def make_tag(block_len, beta):
        """Only what build_checkpoint_path does NOT already encode.
        alpha / beta / lambda / seed / ms / wd / hidden / dropout are in the path.
        beta = 0 models do not depend on the MF settings, so mf_sig is omitted."""
        tag = (
            f"rs{rs}_cr{cr}_lb{cfg.data.lookback}_lr{cfg.train.lr}"
            f"_bs{cfg.train.batch_size}_ep{cfg.train.epochs}_pt{cfg.train.patience}"
            f"_bl{block_len}"
        )
        if beta > 0:
            tag += f"_mf{mf_sig}"
        return f"{tag}_{CODE_VERSION}"

    def make_task(lam, alpha, beta, seed, train_aug, val_aug, block_len):
        return {
            "lam": lam,
            "alpha": alpha,
            "beta": beta,
            "seed": seed,
            "train_ds_aug": train_aug,
            "val_ds_aug": val_aug,
            "val_ds": val_ds,
            "model_cfg": cfg.model,
            "train_cfg": cfg.train,
            "max_weight_k": k,
            "mse_scale": ms,
            "mf_cfg": mf,
            "block_len": block_len,
            "checkpoint_dir": cfg.paths.checkpoint_dir,
            "experiment_name": exp_name,
            "ckpt_tag": make_tag(block_len, beta),
            "worker_num_workers": 0,
        }

    def test_record(bt, w_opt, lam):
        m = bt["metrics"]
        rec = {kk: float(m[kk]) for kk in ("return", "sharpe", "mdd", "wealth")}
        rec["sortino"] = sortino(bt["daily_returns"])
        rec["mse"] = float(np.mean((bt["mu_hat"] - bt["mu_star"]) ** 2))
        rec.update(forecast_metrics(bt["mu_hat"], bt["mu_star"], rs))
        rec["mf_err"] = mf_sequence_error(bt["mu_hat"], bt["mu_star"], mf, T, tr_ref)
        rec.update(structure_errors(bt["mu_hat"], bt["mu_star"]))
        rec["regret"] = mean_regret(bt["weights"], w_opt, bt["cov"], bt["mu_star"], lam)
        return rec

    train_ds, val_ds, test_ds = load_dataset(
        universe=cfg.data.universe,
        start=cfg.data.start_date,
        end=cfg.data.end_date,
        lookback=cfg.data.lookback,
        train_end=cfg.data.train_end,
        val_end=cfg.data.val_end,
        cache_dir=cfg.data.cache_dir,
        return_scale=rs,
        cov_ridge=cr,
    )

    # ---- realized rolling MF-DFA targets (once). targets[j] = MF-DFA of y[j:j+T] ----
    tr_t, tr_ref = precompute_block_targets(train_ds.y, T, mf)
    va_t, _ = precompute_block_targets(val_ds.y, T, mf)
    logger.info(
        f"MF targets: train {tuple(tr_t.shape)}, ref={tr_ref:.4e}, block_len={T}"
    )

    betas, alphas, seeds = cfg.mf.betas, cfg.train.alphas, cfg.train.seeds
    trained, ref_trained = {}, {}
    val_grouped = defaultdict(lambda: defaultdict(list))
    total = len(cfg.mvo.lambdas) * len(alphas) * len(betas) * len(seeds)
    done = 0

    # ---- training grid: lambda x alpha x beta x seed ----
    for lam in cfg.mvo.lambdas:
        tw, tf = precompute_oracle(
            train_ds, lam, cfg.train.device, k, cfg.train.batch_size, 0
        )
        vw, vf = precompute_oracle(
            val_ds, lam, cfg.train.device, k, cfg.train.batch_size, 0
        )
        train_aug = OracleAugmentedDataset(train_ds, tw, tf, tr_t, tr_ref)
        val_aug = OracleAugmentedDataset(val_ds, vw, vf, va_t, tr_ref)

        for alpha in alphas:
            for beta in betas:
                for seed in seeds:
                    task = make_task(lam, alpha, beta, seed, train_aug, val_aug, T)
                    _, _, _, ckpt, val_bt = train_and_eval_one_config(task)
                    trained[(lam, alpha, beta, seed)] = ckpt
                    val_grouped[lam][(alpha, beta)].append(val_bt["metrics"]["sharpe"])
                    done += 1
                    logger.info(
                        f"{done}/{total} lam={lam} alpha={alpha} beta={beta} seed={seed}"
                    )

        if ref_unblocked:  # original batching: batch_size shuffled, no blocks
            train_plain = OracleAugmentedDataset(train_ds, tw, tf)
            val_plain = OracleAugmentedDataset(val_ds, vw, vf)
            for seed in seeds:
                task = make_task(lam, 1.0, 0.0, seed, train_plain, val_plain, 0)
                _, _, _, ckpt, _ = train_and_eval_one_config(task)
                ref_trained[(lam, seed)] = ckpt

    # ---- TEST oracle (model-independent) ----
    test_w_opt = {}
    for lam in cfg.mvo.lambdas:
        w, _ = precompute_oracle(
            test_ds, lam, cfg.train.device, k, cfg.train.batch_size, 0
        )
        test_w_opt[lam] = w.numpy()

    out = cfg.paths.results_dir
    pred_dir = os.path.join(out, "preds")
    os.makedirs(pred_dir, exist_ok=True)

    # ---- TEST evaluation of every configuration ----
    rows, per_seed_rows = [], []
    for lam in cfg.mvo.lambdas:
        for alpha in alphas:
            for beta in betas:
                per = []
                for seed in seeds:
                    model = load_checkpoint_model(
                        trained[(lam, alpha, beta, seed)],
                        train_ds,
                        cfg.model,
                        cfg.train.device,
                    )
                    bt = backtest(
                        model,
                        test_ds,
                        lam,
                        cfg.train.device,
                        k,
                        cfg.train.batch_size,
                        0,
                    )
                    rec = test_record(bt, test_w_opt[lam], lam)
                    np.savez_compressed(
                        os.path.join(pred_dir, f"l{lam}_a{alpha}_b{beta}_s{seed}.npz"),
                        mu_hat=bt["mu_hat"],
                        mu_star=bt["mu_star"],
                        daily=bt["daily_returns"],
                    )
                    per.append(rec)
                    per_seed_rows.append(
                        {
                            "lambda": lam,
                            "alpha": alpha,
                            "beta": beta,
                            "method": method_name(alpha, beta),
                            "seed": seed,
                            **rec,
                        }
                    )

                row = {
                    "lambda": lam,
                    "alpha": alpha,
                    "beta": beta,
                    "method": method_name(alpha, beta),
                    "val_sharpe_mean": float(np.mean(val_grouped[lam][(alpha, beta)])),
                }
                for key in METRICS:
                    row[f"{key}_mean"], row[f"{key}_std"] = agg(per, key)
                rows.append(row)

    full = pd.DataFrame(rows)
    full.to_csv(os.path.join(out, "mf_full_grid_TEST.csv"), index=False)
    pd.DataFrame(per_seed_rows).to_csv(
        os.path.join(out, "mf_per_seed_TEST.csv"), index=False
    )

    # ---- optional reference: DFL with the original (unblocked) batching ----
    if ref_unblocked:
        ref_rows = []
        for lam in cfg.mvo.lambdas:
            for seed in seeds:
                model = load_checkpoint_model(
                    ref_trained[(lam, seed)], train_ds, cfg.model, cfg.train.device
                )
                bt = backtest(
                    model, test_ds, lam, cfg.train.device, k, cfg.train.batch_size, 0
                )
                ref_rows.append(
                    {
                        "lambda": lam,
                        "seed": seed,
                        "method": "DFL-unblocked",
                        **test_record(bt, test_w_opt[lam], lam),
                    }
                )
        ref_df = pd.DataFrame(ref_rows)
        ref_df.to_csv(os.path.join(out, "ref_unblocked_DFL_TEST.csv"), index=False)
        print("\n=== Reference: DFL with original batching (mean over seeds) ===")
        print(
            ref_df.groupby("lambda")[["sharpe", "mdd", "mse", "regret"]]
            .mean()
            .round(4)
            .to_string()
        )

    # ---- validation-based selection per (lambda, method) ----
    sel = []
    for lam in cfg.mvo.lambdas:
        sub = full[full["lambda"] == lam]
        for method in METHODS:
            cand = sub[sub["method"] == method]
            if not cand.empty:
                sel.append(cand.loc[cand["val_sharpe_mean"].idxmax()])
    selected = pd.DataFrame(sel).reset_index(drop=True)
    selected.to_csv(os.path.join(out, "mf_selected_per_lambda_TEST.csv"), index=False)
    main_table = make_main_table(selected)
    main_table.to_csv(os.path.join(out, "mf_main_table.csv"), index=False)

    print("\n=== Selected (validation) -> TEST, per lambda & method ===")
    print(main_table.to_string(index=False))

    # ---- figures ----
    figdir = cfg.paths.figures_dir
    plot_selected(selected, figdir)
    plot_beta_sensitivity(full, figdir)
    plot_scaling(pred_dir, selected, mf, T, figdir)
    write_table4(full, out)
    for lam in cfg.mvo.lambdas:  # beta chosen on validation, not hard-coded
        s = selected[selected["lambda"] == lam].set_index("method")
        wealth_cfg = {
            name: (float(s.loc[name, "alpha"]), float(s.loc[name, "beta"]))
            for name in ("MSE", "DFL", "MF-DFL")
            if name in s.index
        }
        plot_wealth(out, lam, wealth_cfg, figdir)

    with open(os.path.join(out, "mf_run_config.json"), "w") as f:
        json.dump(
            {
                "code_version": CODE_VERSION,
                "hparams": bp,
                "mf": mf.__dict__,
                "alphas": alphas,
                "betas": betas,
                "lambdas": cfg.mvo.lambdas,
                "seeds": seeds,
                "mf_ref_train": tr_ref,
            },
            f,
            indent=2,
            default=str,
        )
    return full, selected


def main():
    args = parse_args()
    cfg = build_config(args)
    bp = load_best_params(cfg, args)
    run(cfg, bp, ref_unblocked=args.ref_unblocked)


if __name__ == "__main__":
    main()
