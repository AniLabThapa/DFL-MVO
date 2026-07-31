"""
Training loop for a single (alpha, lambda, seed) configuration.

Reproduces Section 4.3: 4-layer MLP, AdamW, lr=1e-4, batch_size=16,
up to 200 epochs with early stopping, 5 seeds per configuration.
"""
import os
import copy
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.predictor import ReturnPredictorMLP
from losses import CombinedLoss, mse_loss
from utils import set_seed, get_logger


def build_optimizer(model: torch.nn.Module, name: str, lr: float, weight_decay: float):
    if name.lower() == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name}")


@torch.no_grad()
def evaluate_epoch(model, loader, device) -> float:
    """Quick MSE-only validation metric used for early stopping (cheap; avoids
    solving the MVO problem on every validation step)."""
    model.eval()
    total_loss, n = 0.0, 0
    for x, y, cov in loader:
        x, y = x.to(device), y.to(device)
        mu_hat = model(x)
        loss = mse_loss(mu_hat, y)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / max(n, 1)


def train_single_config(train_ds, val_ds, alpha: float, lam: float, seed: int,
                         model_cfg, train_cfg, max_weight_k=None,
                         checkpoint_dir: str = "./outputs/checkpoints",
                         experiment_name: str = "exp") -> Dict:
    """Trains one model for a given (alpha, lambda, seed) and returns the best
    model state dict plus training history."""
    set_seed(seed)
    device = torch.device(train_cfg.device)
    logger = get_logger(f"{experiment_name}_a{alpha}_l{lam}_s{seed}", train_cfg_log_dir(train_cfg))

    n_assets = train_ds.n_assets
    input_dim = train_ds.X.shape[1]

    model = ReturnPredictorMLP(
        input_dim=input_dim, n_assets=n_assets, hidden_dim=model_cfg.hidden_dim,
        n_hidden_layers=model_cfg.n_hidden_layers, dropout=model_cfg.dropout,
        activation=model_cfg.activation,
    ).to(device)

    criterion = CombinedLoss(
        n_assets=n_assets, lam=lam, alpha=alpha, mse_scale=train_cfg.mse_scale,
        max_weight_k=max_weight_k,
    )

    optimizer = build_optimizer(model, train_cfg.optimizer, train_cfg.lr, train_cfg.weight_decay)

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True,
                               num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False,
                             num_workers=0)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    history = {"train_loss": [], "train_mse": [], "train_regret": [], "val_mse": []}

    for epoch in range(train_cfg.epochs):
        model.train()
        epoch_loss, epoch_mse, epoch_regret, n = 0.0, 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"[a={alpha} l={lam} seed={seed}] epoch {epoch+1}",
                    leave=False, disable=not getattr(train_cfg, "show_progress", False))
        for x, y, cov in pbar:
            x, y, cov = x.to(device), y.to(device), cov.to(device)
            mu_hat = model(x)

            out = criterion(mu_hat, y, cov)
            loss = out["total"]

            optimizer.zero_grad()
            loss.backward()
            if train_cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            bs = x.size(0)
            epoch_loss += loss.item() * bs
            epoch_mse += out["mse"].item() * bs
            regret_val = out["mvo_regret"]
            epoch_regret += (regret_val.item() if torch.is_tensor(regret_val) else regret_val) * bs
            n += bs
            pbar.set_postfix(loss=loss.item())

        train_loss = epoch_loss / n
        train_mse = epoch_mse / n
        train_regret = epoch_regret / n
        val_mse = evaluate_epoch(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_mse"].append(train_mse)
        history["train_regret"].append(train_regret)
        history["val_mse"].append(val_mse)

        logger.info(f"epoch {epoch+1}/{train_cfg.epochs} | train_loss={train_loss:.6f} "
                    f"| train_mse={train_mse:.6f} | train_regret={train_regret:.6f} "
                    f"| val_mse={val_mse:.6f}")

        if val_mse < best_val - 1e-8:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(
        checkpoint_dir, f"{experiment_name}_alpha{alpha}_lambda{lam}_seed{seed}.pt"
    )
    torch.save({
        "state_dict": best_state,
        "alpha": alpha, "lambda": lam, "seed": seed,
        "input_dim": input_dim, "n_assets": n_assets,
        "model_cfg": model_cfg.__dict__,
    }, ckpt_path)

    model.load_state_dict(best_state)
    return {"model": model, "history": history, "checkpoint_path": ckpt_path}


def train_cfg_log_dir(train_cfg) -> str:
    return getattr(train_cfg, "log_dir", "./outputs/logs")
