"""Training loop for one (alpha, beta, lambda, seed) configuration.
L = alpha*L_MVO + (1-alpha)*mse_scale*L_MSE + beta*L_MF
Batches: 6-tuples (+w_opt,f_opt) or 7-tuples (+mf_target)."""

import copy, json, os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from losses import CombinedLoss
from mf_dfa import BlockMultifractalLoss
from models.predictor import ReturnPredictorMLP
from utils import set_seed, get_logger, build_checkpoint_path


def build_optimizer(model, name, lr, weight_decay):
    if name.lower() != "adamw":
        raise ValueError(f"Only AdamW is supported, received: {name}")
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


class BlockBatchSampler(Sampler):
    """Contiguous blocks of length T. With random_offset the block grid is
    shifted every epoch, so the model sees different blocks, not the same ~34."""

    def __init__(self, n, block_len, shuffle=True, seed=0, random_offset=False):
        self.n, self.T = n, block_len
        self.shuffle, self.random_offset = shuffle, random_offset
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        last = max(self.n - self.T, 0)  # last valid block start
        off = (
            int(self.rng.integers(0, self.T))
            if (self.shuffle and self.random_offset)
            else 0
        )
        starts = list(range(min(off, last), last + 1, self.T))
        if self.shuffle:
            self.rng.shuffle(starts)
        for st in starts:
            yield list(range(st, st + self.T))

    def __len__(self):
        return max((self.n - self.T) // self.T + 1, 0)


def _unpack(batch, device, block_len=0):
    x, y, cov, L = batch[:4]
    w_opt = f_opt = mf = None
    if len(batch) >= 6:
        w_opt, f_opt = batch[4], batch[5]
    if len(batch) == 7:
        mf = batch[6]
        if block_len > 0 and mf.ndim == 4:
            mf = mf[0].unsqueeze(0)  # target of the block START
    mv = lambda t: None if t is None else t.to(device, non_blocking=True)
    return tuple(mv(t) for t in (x, y, cov, L, w_opt, f_opt, mf))


def _scalar(v):
    return v.item() if torch.is_tensor(v) else float(v)


def evaluate_epoch(model, loader, criterion, device, block_len=0):
    model.eval()
    tot = {"total": 0.0, "mse": 0.0, "mvo_regret": 0.0, "mf": 0.0}
    n = 0
    with torch.no_grad():
        for batch in loader:
            x, y, cov, L, w_opt, f_opt, mf = _unpack(batch, device, block_len)
            out = criterion(
                model(x), y, cov, L=L, w_opt=w_opt, f_opt=f_opt, mf_target=mf
            )
            for k in tot:
                tot[k] += _scalar(out[k]) * x.size(0)
            n += x.size(0)
    n = max(n, 1)
    return tuple(tot[k] / n for k in ("total", "mse", "mvo_regret", "mf"))


def train_cfg_log_dir(train_cfg) -> str:
    return getattr(train_cfg, "log_dir", "./outputs/logs")


def train_single_config(
    train_ds,
    val_ds,
    alpha,
    lam,
    seed,
    model_cfg,
    train_cfg,
    max_weight_k=1,
    mse_scale=1.0,
    checkpoint_dir="./outputs/checkpoints",
    experiment_name="exp",
    trial=None,
    prune_metric="val_loss",
    beta=0.0,
    mf_cfg=None,
    ckpt_tag="",
    block_len=0,
) -> Dict:
    set_seed(seed)
    device = torch.device(train_cfg.device)
    logger = get_logger(
        f"{experiment_name}_a{alpha}_b{beta}_l{lam}_s{seed}",
        train_cfg_log_dir(train_cfg),
    )
    n_assets, input_dim = train_ds.n_assets, train_ds.X.shape[1]

    model = ReturnPredictorMLP(
        input_dim=input_dim,
        n_assets=n_assets,
        hidden_dim=model_cfg.hidden_dim,
        n_hidden_layers=model_cfg.n_hidden_layers,
        dropout=model_cfg.dropout,
        activation=model_cfg.activation,
    ).to(device)

    def _loader(ds, train):
        common = dict(
            num_workers=train_cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(
                train_cfg.persistent_workers if train_cfg.num_workers > 0 else False
            ),
            prefetch_factor=(
                train_cfg.prefetch_factor if train_cfg.num_workers > 0 else None
            ),
        )
        if block_len > 0:
            sampler = BlockBatchSampler(
                len(ds), block_len, shuffle=train, seed=seed, random_offset=train
            )
            return DataLoader(ds, batch_sampler=sampler, **common)
        return DataLoader(ds, batch_size=train_cfg.batch_size, shuffle=train, **common)

    train_loader, val_loader = _loader(train_ds, True), _loader(val_ds, False)

    mf_loss = None
    if beta > 0:
        if (
            mf_cfg is None
            or block_len <= 0
            or getattr(train_ds, "mf_target", None) is None
        ):
            raise ValueError(
                "beta > 0 needs mf_cfg, block_len > 0 and mf_target/mf_ref"
            )
        mf_loss = BlockMultifractalLoss(mf_cfg, block_len, train_ds.mf_ref)

    criterion = CombinedLoss(
        n_assets=n_assets,
        lam=lam,
        alpha=alpha,
        mse_scale=mse_scale,
        max_weight_k=max_weight_k,
        device=device,
        beta=beta,
        mf_loss=mf_loss,
    ).to(device)

    optimizer = build_optimizer(
        model, train_cfg.optimizer, train_cfg.lr, train_cfg.weight_decay
    )

    best_monitor, best_epoch = float("inf"), -1
    best_state, patience_counter = copy.deepcopy(model.state_dict()), 0
    keys = (
        "train_loss",
        "train_mse",
        "train_regret",
        "train_mf",
        "val_loss",
        "val_mse",
        "val_regret",
        "val_mf",
    )
    history = {k: [] for k in keys}

    for epoch in range(train_cfg.epochs):
        model.train()
        e = dict(loss=0.0, mse=0.0, reg=0.0, mf=0.0)
        n = 0
        pbar = tqdm(
            train_loader,
            leave=False,
            desc=f"[a={alpha} b={beta} l={lam} s={seed}] ep {epoch+1}",
            disable=not getattr(train_cfg, "show_progress", False),
        )
        for batch in pbar:
            x, y, cov, L, w_opt, f_opt, mf = _unpack(batch, device, block_len)
            optimizer.zero_grad(set_to_none=True)
            out = criterion(
                model(x), y, cov, L=L, w_opt=w_opt, f_opt=f_opt, mf_target=mf
            )
            loss = out["total"]
            loss.backward()
            if train_cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            bs = x.size(0)
            e["loss"] += loss.item() * bs
            e["mse"] += _scalar(out["mse"]) * bs
            e["reg"] += _scalar(out["mvo_regret"]) * bs
            e["mf"] += _scalar(out["mf"]) * bs
            n += bs
        n = max(n, 1)
        tr = (e["loss"] / n, e["mse"] / n, e["reg"] / n, e["mf"] / n)
        va = evaluate_epoch(model, val_loader, criterion, device, block_len)
        for k, v in zip(keys, tr + va):
            history[k].append(float(v))

        if trial is not None:
            import optuna

            trial.report(va[2] if prune_metric == "val_regret" else va[0], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        logger.info(
            f"epoch {epoch+1}/{train_cfg.epochs} | train_loss={tr[0]:.6f} mse={tr[1]:.6f} "
            f"regret={tr[2]:.6f} mf={tr[3]:.4f} | val_loss={va[0]:.6f} mse={va[1]:.6f} "
            f"regret={va[2]:.6f} mf={va[3]:.4f}"
        )

        if va[0] < best_monitor - 1e-8:
            best_monitor, best_epoch = va[0], epoch + 1
            best_state, patience_counter = copy.deepcopy(model.state_dict()), 0
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = build_checkpoint_path(
        checkpoint_dir,
        experiment_name,
        max_weight_k,
        mse_scale,
        train_cfg.weight_decay,
        model_cfg.hidden_dim,
        model_cfg.dropout,
        alpha,
        lam,
        seed,
        beta=beta,
        tag=ckpt_tag,
    )
    torch.save(
        {
            "state_dict": best_state,
            "alpha": alpha,
            "beta": beta,
            "lambda": lam,
            "seed": seed,
            "input_dim": input_dim,
            "n_assets": n_assets,
            "model_cfg": model_cfg.__dict__,
            "best_epoch": best_epoch,
        },
        ckpt_path,
    )
    with open(ckpt_path.replace(".pt", "_history.json"), "w") as f:
        json.dump({"best_epoch": best_epoch, **history}, f)

    model.load_state_dict(best_state)
    return {"model": model, "history": history, "checkpoint_path": ckpt_path}
