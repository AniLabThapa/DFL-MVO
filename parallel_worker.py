import copy
import os

import torch

from models.predictor import ReturnPredictorMLP
from train import train_single_config
from utils import build_checkpoint_path
from evaluate import backtest


def load_checkpoint_model(path, train_ds, model_cfg, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    saved_cfg = checkpoint.get("model_cfg", {})
    if (
        saved_cfg.get("hidden_dim") != model_cfg.hidden_dim
        or saved_cfg.get("dropout") != model_cfg.dropout
        or saved_cfg.get("n_hidden_layers") != model_cfg.n_hidden_layers
    ):
        raise RuntimeError(
            f"Checkpoint {path} was trained with model_cfg={saved_cfg}, "
            f"but current run uses hidden_dim={model_cfg.hidden_dim}, "
            f"dropout={model_cfg.dropout}, n_hidden_layers={model_cfg.n_hidden_layers}. "
            f"Refusing to load a mismatched checkpoint."
        )

    model = ReturnPredictorMLP(
        input_dim=train_ds.X.shape[1],
        n_assets=train_ds.n_assets,
        hidden_dim=model_cfg.hidden_dim,
        n_hidden_layers=model_cfg.n_hidden_layers,
        dropout=model_cfg.dropout,
        activation=model_cfg.activation,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def train_and_eval_one_config(task: dict):
    """Optional task keys: beta (0.0), mf_cfg, ckpt_tag (''), block_len (0)."""
    lam = task["lam"]
    alpha = task["alpha"]
    seed = task["seed"]
    beta = task.get("beta", 0.0)
    mf_cfg = task.get("mf_cfg")
    ckpt_tag = task.get("ckpt_tag", "")
    block_len = task.get("block_len", 0)

    train_cfg = copy.deepcopy(task["train_cfg"])
    train_cfg.num_workers = task["worker_num_workers"]

    checkpoint_dir = task["checkpoint_dir"]
    experiment_name = task["experiment_name"]
    max_weight_k = task["max_weight_k"]
    mse_scale = task["mse_scale"]

    checkpoint_path = build_checkpoint_path(
        checkpoint_dir,
        experiment_name,
        max_weight_k,
        mse_scale,
        task["train_cfg"].weight_decay,
        task["model_cfg"].hidden_dim,
        task["model_cfg"].dropout,
        alpha,
        lam,
        seed,
        beta=beta,
        tag=ckpt_tag,
    )

    if os.path.exists(checkpoint_path):
        print(f"[RESUME] alpha={alpha}, beta={beta}, lambda={lam}, seed={seed}")
        model = load_checkpoint_model(
            checkpoint_path, task["train_ds_aug"], task["model_cfg"], train_cfg.device
        )
    else:
        print(f"[TRAIN] alpha={alpha}, beta={beta}, lambda={lam}, seed={seed}")
        out = train_single_config(
            train_ds=task["train_ds_aug"],
            val_ds=task["val_ds_aug"],
            alpha=alpha,
            lam=lam,
            seed=seed,
            model_cfg=task["model_cfg"],
            train_cfg=train_cfg,
            max_weight_k=max_weight_k,
            mse_scale=mse_scale,
            checkpoint_dir=checkpoint_dir,
            experiment_name=experiment_name,
            beta=beta,
            mf_cfg=mf_cfg,
            ckpt_tag=ckpt_tag,
            block_len=block_len,
        )
        model = out["model"]
        checkpoint_path = out["checkpoint_path"]

    val_bt = backtest(
        model,
        task["val_ds"],
        lam=lam,
        device=train_cfg.device,
        max_weight_k=max_weight_k,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
    )
    return (lam, alpha, seed, checkpoint_path, val_bt)
