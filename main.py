"""
Multifractal Structure-Preserving DFL (MF-DFL) experiment.

Pipeline
  1. Load Optuna-winning hyperparameters of the baseline (best_hparams.json);
     if missing, run the baseline Optuna search first.
  2. Precompute oracle (w_opt, f_opt) per lambda and realized MF-DFA targets once.
  3. Train lambda x alpha x beta x seed grid.
       MSE     : alpha=0, beta=0        MSE+MF : alpha=0, beta>0
       DFL     : alpha>0, beta=0        MF-DFL : alpha>0, beta>0
  4. Select (alpha, beta) PER LAMBDA and PER METHOD on VALIDATION Sharpe only.
  5. Evaluate everything on TEST: return / Sharpe / MDD / wealth + MSE + MF error + regret.
  6. Tables + figures: see mf_report.py

Usage:
  python main_mf.py --universe dow30
  python main_mf.py --quick
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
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
import hashlib
from mf_dfa import precompute_block_targets, mf_sequence_error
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
)


def parse_args():
    p = argparse.ArgumentParser(description="MF-DFL experiments")
    p.add_argument("--universe", default="dow30", choices=["dow30", "sp100"])
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 0.5, 1.0, 5.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.1, 0.5, 1.0])
    p.add_argument(
        "--block_len",
        type=int,
        default=64,
        help="T consecutive days per batch/predicted sequence (ALL methods)",
    )
    p.add_argument("--mf_scales", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--mf_qs", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    p.add_argument(
        "--mf_shape_only",
        action="store_true",
        help="match scaling shape only (remove amplitude level)",
    )
    p.add_argument("--mf_order", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--experiment_name", default="dfl_mvo")
    p.add_argument("--hparams", default=None, help="path to baseline best_hparams.json")
    p.add_argument(
        "--run_tag",
        default="",
        help="suffix for results/figures/logs dirs, one tag per sensitivity run",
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
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    from hyperparam_search import run_optuna_search

    return run_optuna_search(
        data_cfg=cfg.data,
        alphas=cfg.train.alphas,
        lams=cfg.mvo.lambdas,
        seed=0,
        base_model_cfg=cfg.model,
        base_train_cfg=cfg.train,
        results_dir=cfg.paths.baseline_results_dir,
        n_trials=cfg.n_optuna_trials,
        fixed_k=cfg.mvo.default_k,
        optuna_seed=42,
        study_name=f"{cfg.experiment_name}_optuna_full",
        pruner_name=cfg.optuna_pruner,
        search_epoch_cap=cfg.optuna_search_epoch_cap,
    )


def run(cfg, bp):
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

    ckpt_tag = (
        f"rs{rs}_cr{cr}_bl{T}_mf{mf_sig}_"
        f"ms{ms}_wd{cfg.train.weight_decay}_"
        f"h{cfg.model.hidden_dim}_dp{cfg.model.dropout}_"
        f"a{alpha}_lam{lam}_seed{seed}_b{beta}_v4"
    )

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

    # ---- realized rolling MF-DFA targets (once). Blocks of T consecutive days ----
    tr_t, tr_ref = precompute_block_targets(train_ds.y, T, mf)
    va_t, _ = precompute_block_targets(val_ds.y, T, mf)
    logger.info(
        f"MF targets: train {tuple(tr_t.shape)}, ref={tr_ref:.4e}, block_len={T}"
    )

    betas, alphas, seeds = cfg.mf.betas, cfg.train.alphas, cfg.train.seeds
    trained, val_grouped = {}, defaultdict(lambda: defaultdict(list))
    total = len(cfg.mvo.lambdas) * len(alphas) * len(betas) * len(seeds)
    done = 0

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
                    task = {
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
                        "block_len": T,
                        "checkpoint_dir": cfg.paths.checkpoint_dir,
                        "experiment_name": exp_name,
                        "ckpt_tag": ckpt_tag,
                    }
                    _, _, _, ckpt, val_bt = train_and_eval_one_config(task)
                    trained[(lam, alpha, beta, seed)] = ckpt
                    val_grouped[lam][(alpha, beta)].append(val_bt["metrics"]["sharpe"])
                    done += 1
                    logger.info(
                        f"{done}/{total} lam={lam} alpha={alpha} beta={beta} seed={seed}"
                    )

    # ---- TEST oracle (for regret; model-independent) ----
    test_w_opt = {}
    for lam in cfg.mvo.lambdas:
        w, _ = precompute_oracle(
            test_ds, lam, cfg.train.device, k, cfg.train.batch_size, 0
        )
        test_w_opt[lam] = w.numpy()

    # ---- TEST evaluation of every configuration ----
    rows, per_seed_rows, test_pred = [], [], {}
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
                    m = bt["metrics"]
                    rec = {
                        kk: float(m[kk]) for kk in ("return", "sharpe", "mdd", "wealth")
                    }
                    rec["mse"] = float(np.mean((bt["mu_hat"] - bt["mu_star"]) ** 2))
                    rec["mf_err"] = mf_sequence_error(
                        bt["mu_hat"], bt["mu_star"], mf, T, tr_ref
                    )
                    rec["regret"] = mean_regret(
                        bt["weights"], test_w_opt[lam], bt["cov"], bt["mu_star"], lam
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
                    if seed == seeds[0]:
                        test_pred[(lam, alpha, beta)] = (bt["mu_hat"], bt["mu_star"])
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

    out = cfg.paths.results_dir
    full = pd.DataFrame(rows)
    full.to_csv(os.path.join(out, "mf_full_grid_TEST.csv"), index=False)
    pd.DataFrame(per_seed_rows).to_csv(
        os.path.join(out, "mf_per_seed_TEST.csv"), index=False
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
    plot_scaling(test_pred, selected, mf, T, figdir)
    np.savez(
        os.path.join(out, "mf_test_predictions_seed0.npz"),
        **{f"mu_hat_l{l}_a{a}_b{b}": v[0] for (l, a, b), v in test_pred.items()},
        mu_star=next(iter(test_pred.values()))[1],
    )

    with open(os.path.join(cfg.paths.results_dir, "mf_run_config.json"), "w") as f:
        json.dump(
            {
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
    run(cfg, bp)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
