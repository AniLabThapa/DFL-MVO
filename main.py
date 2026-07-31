"""
Main entry point: runs the full experimental grid from the paper
(alpha x lambda x seed), then produces Table A (validation selection),
Table B (final tuned test performance), and exploratory Figures 2-5.

Usage:
    python main.py --universe dow30 --synthetic
    python main.py --universe dow30
    python main.py --universe sp100 --epochs 200 --seeds 5
"""
import argparse
import os
import json
from collections import defaultdict

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import pandas as pd
import torch

from config import DataConfig, ModelConfig, MVOConfig, TrainConfig, PathConfig, ExperimentConfig
from data.data_loader import load_dataset
from train import train_single_config
from evaluate import (backtest, select_best_config, predict_all, compute_regret,
                       updown_bias, inout_predicted_returns, top_bottom_bias_timeseries)
from figures import (plot_mse_and_regret_vs_alpha, plot_updown_bias,
                      plot_inout_distributions, plot_topbottom_bias_timeseries)
from utils import ensure_dirs, get_logger, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Reproduce DFL-for-MVO experiments")
    p.add_argument("--universe", type=str, default="dow30", choices=["dow30", "sp100"])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 0.5, 1.0, 5.0])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--experiment_name", type=str, default="dfl_mvo")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def build_config(args) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.data = DataConfig(universe=args.universe, lookback=args.lookback)
    cfg.mvo = MVOConfig(lambdas=args.lambdas)
    cfg.train = TrainConfig(
        alphas=args.alphas, n_seeds=args.seeds, seeds=list(range(args.seeds)),
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        lr=args.lr, device=args.device,
    )
    cfg.experiment_name = args.experiment_name

    if args.quick:
        cfg.model = ModelConfig(hidden_dim=16, n_hidden_layers=2)
        cfg.train.epochs = 3
        cfg.train.patience = 3
        cfg.train.seeds = [0]
        cfg.train.n_seeds = 1
        cfg.train.alphas = [0.0, 0.5, 1.0]
        cfg.mvo.lambdas = [0.5, 1.0]
    return cfg


def run_grid(cfg: ExperimentConfig, use_synthetic: bool):
    logger = get_logger(cfg.experiment_name, cfg.paths.log_dir)
    ensure_dirs(cfg.paths.checkpoint_dir, cfg.paths.results_dir, cfg.paths.figures_dir)

    train_ds, val_ds, test_ds = load_dataset(
        universe=cfg.data.universe,
        start=cfg.data.start_date,
        end=cfg.data.end_date,
        lookback=cfg.data.lookback,
        train_end=cfg.data.train_end,
        val_end=cfg.data.val_end,
        cache_dir=cfg.data.cache_dir,
        use_synthetic=use_synthetic,
        synthetic_seed=cfg.data.synthetic_seed,
    )
    logger.info(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    trained_models = {}
    val_grouped = defaultdict(lambda: defaultdict(list))

    for lam in cfg.mvo.lambdas:
        for alpha in cfg.train.alphas:
            for seed in cfg.train.seeds:
                logger.info(f"Training alpha={alpha} lambda={lam} seed={seed}")
                out = train_single_config(
                    train_ds, val_ds, alpha=alpha, lam=lam, seed=seed,
                    model_cfg=cfg.model, train_cfg=cfg.train,
                    checkpoint_dir=cfg.paths.checkpoint_dir,
                    experiment_name=cfg.experiment_name,
                )
                model = out["model"]
                trained_models[(alpha, lam, seed)] = model
                val_bt = backtest(model, val_ds, lam=lam, device=cfg.train.device)
                val_grouped[lam][alpha].append(val_bt)

    alpha_star, lam_star, mse_lam_star, val_selection_table = select_best_config(
        val_grouped, cfg.train.alphas, cfg.mvo.lambdas
    )
    logger.info(f"Selected DFL: alpha*={alpha_star} lambda*={lam_star}")
    logger.info(f"Selected MSE baseline: lambda*={mse_lam_star}")

    dfl_test = [backtest(trained_models[(alpha_star, lam_star, s)], test_ds,
                          lam=lam_star, device=cfg.train.device)
                for s in cfg.train.seeds]
    mse_test = [backtest(trained_models[(0.0, mse_lam_star, s)], test_ds,
                          lam=mse_lam_star, device=cfg.train.device)
                for s in cfg.train.seeds]

    return {
        "train_ds": train_ds, "val_ds": val_ds, "test_ds": test_ds,
        "val_selection_table": val_selection_table,
        "alpha_star": alpha_star, "lambda_star": lam_star,
        "mse_lambda_star": mse_lam_star,
        "dfl_test_results": dfl_test, "mse_test_results": mse_test,
        "val_grouped": val_grouped,
        "trained_models": trained_models,
    }


def build_figures(cfg, grouped, dataset_for_dates):
    lambdas, alphas = cfg.mvo.lambdas, cfg.train.alphas

    fig2_data = {lam: {} for lam in lambdas}
    for lam in lambdas:
        for alpha in alphas:
            bts = grouped[lam][alpha]
            mse_by_seed = [float(np.mean((b["mu_hat"] - b["mu_star"]) ** 2)) for b in bts]
            regret_by_seed = [float(compute_regret(b["mu_hat"], b["mu_star"], b["cov"],
                                                     lam, cfg.mvo.max_weight_k).mean())
                               for b in bts]
            fig2_data[lam][alpha] = {"mse_by_seed": mse_by_seed, "regret_by_seed": regret_by_seed}
    plot_mse_and_regret_vs_alpha(fig2_data, alphas, lambdas, out_dir=cfg.paths.figures_dir)

    fig3_data = {lam: {} for lam in lambdas}
    for lam in lambdas:
        for alpha in alphas:
            bt = grouped[lam][alpha][0]
            fig3_data[lam][alpha] = updown_bias(bt["mu_hat"], bt["mu_star"])
    plot_updown_bias(fig3_data, alphas, lambdas, out_dir=cfg.paths.figures_dir)

    fig4_alphas = [a for a in alphas if a < 1.0] or alphas
    fig4_data = {lam: {} for lam in lambdas}
    for lam in lambdas:
        for alpha in fig4_alphas:
            bt = grouped[lam][alpha][0]
            fig4_data[lam][alpha] = inout_predicted_returns(bt["mu_hat"], bt["weights"])
    plot_inout_distributions(fig4_data, fig4_alphas, lambdas, out_dir=cfg.paths.figures_dir)

    lam_mid = lambdas[len(lambdas) // 2]
    if 0.0 in grouped[lam_mid] and 1.0 in grouped[lam_mid]:
        bt_mse = grouped[lam_mid][0.0][0]
        bt_dfl = grouped[lam_mid][1.0][0]
        series_mse = top_bottom_bias_timeseries(bt_mse["mu_hat"], bt_mse["mu_star"],
                                                  bt_mse["weights"], dataset_for_dates.dates)
        series_dfl = top_bottom_bias_timeseries(bt_dfl["mu_hat"], bt_dfl["mu_star"],
                                                  bt_dfl["weights"], dataset_for_dates.dates)
        plot_topbottom_bias_timeseries(series_mse, series_dfl, out_dir=cfg.paths.figures_dir)


def main():
    args = parse_args()
    cfg = build_config(args)
    results = run_grid(cfg, use_synthetic=args.synthetic)
    ensure_dirs(cfg.paths.results_dir)

    table_a_path = os.path.join(cfg.paths.results_dir, "tableA_validation_selection.csv")
    results["val_selection_table"].to_csv(table_a_path, index=False)
    print("\n=== Table A: Validation-based (alpha, lambda) selection ===")
    print(results["val_selection_table"].to_string(index=False))
    print(f"\nSelected DFL:  alpha*={results['alpha_star']}, lambda*={results['lambda_star']}")
    print(f"Selected MSE baseline: alpha=0.0, lambda*={results['mse_lambda_star']}")

    def _agg(bts, alpha, lam):
        m = [b["metrics"] for b in bts]
        return {"alpha": alpha, "lambda": lam,
                "return_mean": np.mean([x["return"] for x in m]),
                "sharpe_mean": np.mean([x["sharpe"] for x in m]),
                "mdd_mean": np.mean([x["mdd"] for x in m]),
                "wealth_mean": np.mean([x["wealth"] for x in m])}

    table_b = pd.DataFrame([
        {"model": "MSE (tuned)", **_agg(results["mse_test_results"], 0.0, results["mse_lambda_star"])},
        {"model": "DFL (tuned)", **_agg(results["dfl_test_results"], results["alpha_star"], results["lambda_star"])},
    ])
    table_b_path = os.path.join(cfg.paths.results_dir, "tableB_final_test_performance.csv")
    table_b.to_csv(table_b_path, index=False)
    print("\n=== Table B: Final TEST performance (tuned models only) ===")
    print(table_b.to_string(index=False))

    build_figures(cfg, results["val_grouped"], results["val_ds"])
    print(f"\nSaved: {table_a_path}, {table_b_path}, figures in {cfg.paths.figures_dir}")

    with open(os.path.join(cfg.paths.results_dir, "run_config.json"), "w") as f:
        json.dump({"universe": args.universe, "synthetic": args.synthetic,
                    "alphas": args.alphas, "lambdas": args.lambdas,
                    "seeds": args.seeds, "epochs": args.epochs}, f, indent=2)


if __name__ == "__main__":
    main()