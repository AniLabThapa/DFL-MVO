"""
Single-stage Optuna search for DFL-MVO (TPE).
Objective is averaged across multiple lambda probes to avoid
overfitting the search to a single risk-aversion regime.
"""

import copy
import json
import os

import numpy as np
import optuna

from optuna.pruners import MedianPruner, HyperbandPruner
from optuna.samplers import TPESampler

from data.data_loader import load_dataset
from evaluate import backtest
from oracle_cache import OracleAugmentedDataset, precompute_oracle
from train import train_single_config


def run_optuna_search(
    data_cfg,
    alphas,  # ← now a list: [0.0, 0.25, 0.5, 0.75, 1.0]
    lams,  # ← full list: [0.1, 0.5, 1.0, 5.0]
    seed,
    base_model_cfg,
    base_train_cfg,
    results_dir,
    n_trials: int = 30,
    fixed_k: int = 1,
    optuna_seed: int = 42,
    study_name: str = None,
    pruner_name: str = "median",
    search_epoch_cap: int | None = None,
):
    os.makedirs(results_dir, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        return_scale = trial.suggest_categorical(
            "return_scale", [1, 20, 30, 40, 50, 100]
        )
        mse_scale = trial.suggest_categorical("mse_scale", [1, 30, 100, 300])
        cov_ridge = trial.suggest_categorical("cov_ridge", [1e-6, 1e-4])
        weight_decay = trial.suggest_categorical(
            "weight_decay", [1e-5, 1e-3, 1e-2, 3e-2, 1e-1]
        )
        dropout = trial.suggest_categorical("dropout", [0.0, 0.1])
        hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256])
        patience = trial.suggest_categorical("patience", [10, 15, 30])

        lr = 1e-4
        batch_size = 16
        n_hidden_layers = 4
        k = fixed_k

        # Dataset depends only on return_scale / cov_ridge
        train_ds, val_ds, _ = load_dataset(
            universe=data_cfg.universe,
            start=data_cfg.start_date,
            end=data_cfg.end_date,
            lookback=data_cfg.lookback,
            train_end=data_cfg.train_end,
            val_end=data_cfg.val_end,
            cache_dir=data_cfg.cache_dir,
            return_scale=return_scale,
            cov_ridge=cov_ridge,
        )

        model_cfg = copy.deepcopy(base_model_cfg)
        model_cfg.dropout = dropout
        model_cfg.hidden_dim = hidden_dim
        model_cfg.n_hidden_layers = n_hidden_layers

        train_cfg = copy.deepcopy(base_train_cfg)
        train_cfg.lr = lr
        train_cfg.batch_size = batch_size
        train_cfg.weight_decay = weight_decay
        train_cfg.patience = patience
        train_cfg.show_progress = False
        train_cfg.num_workers = 0
        if search_epoch_cap is not None:
            train_cfg.epochs = min(train_cfg.epochs, search_epoch_cap)

        # ========== Full α × λ grid ==========
        sharpes = []
        first_config = True

        for lam in lams:  # λ outer loop
            # Oracle computed ONLY once per λ
            train_w_opt, train_f_opt = precompute_oracle(
                train_ds, lam, train_cfg.device, k, batch_size=32, num_workers=0
            )
            val_w_opt, val_f_opt = precompute_oracle(
                val_ds, lam, train_cfg.device, k, batch_size=32, num_workers=0
            )
            train_ds_aug = OracleAugmentedDataset(train_ds, train_w_opt, train_f_opt)
            val_ds_aug = OracleAugmentedDataset(val_ds, val_w_opt, val_f_opt)

            for alpha in alphas:  # α inner loop
                out = train_single_config(
                    train_ds=train_ds_aug,
                    val_ds=val_ds_aug,
                    alpha=alpha,
                    lam=lam,
                    seed=seed,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    max_weight_k=k,
                    mse_scale=mse_scale,
                    checkpoint_dir=os.path.join(results_dir, "optuna_tmp"),
                    experiment_name=f"optuna_trial_{trial.number}_a{alpha}_l{lam}",
                    trial=(
                        trial if first_config else None
                    ),  # pruning only on first config
                    prune_metric="val_loss",
                )
                first_config = False

                bt = backtest(
                    out["model"],
                    val_ds,
                    lam=lam,
                    device=train_cfg.device,
                    max_weight_k=k,
                    batch_size=batch_size,
                    num_workers=0,
                )
                sharpes.append(float(bt["metrics"]["sharpe"]))

        mean_sharpe = float(np.mean(sharpes))
        trial.set_user_attr("mean_sharpe_full_grid", mean_sharpe)
        return -mean_sharpe

    sampler = TPESampler(seed=optuna_seed)
    if pruner_name == "hyperband":
        pruner = HyperbandPruner(
            min_resource=5,
            max_resource=search_epoch_cap or base_train_cfg.epochs,
            reduction_factor=3,
        )
    else:
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    name = study_name or "dfl_mvo_seminar"
    storage = f"sqlite:///{os.path.join(results_dir, 'optuna_study.db')}"

    study = optuna.create_study(
        study_name=name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )
    n_existing = len(study.trials)
    n_remaining = max(n_trials - n_existing, 0)
    if n_remaining > 0:
        study.optimize(objective, n_trials=n_remaining, show_progress_bar=True)
    else:
        print(
            f"Study already has {n_existing} trials (>= requested {n_trials}); skipping."
        )

    trials_df = study.trials_dataframe()
    trials_df.to_csv(
        os.path.join(results_dir, "optuna_trials_history.csv"), index=False
    )

    best_params = dict(study.best_params)
    best_params["best_val_mean_sharpe"] = -study.best_value
    best_params["mean_sharpe_full_grid"] = study.best_trial.user_attrs.get(
        "mean_sharpe_full_grid", None
    )
    best_params["lr"] = 1e-4
    best_params["batch_size"] = 16
    best_params["n_hidden_layers"] = 4
    best_params["k"] = fixed_k

    with open(os.path.join(results_dir, "best_hparams.json"), "w") as f:
        json.dump(best_params, f, indent=2)

    print("\n===== BEST OPTUNA PARAMETERS =====")
    for k, v in best_params.items():
        print(f"{k}: {v}")

    return best_params
