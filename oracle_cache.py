"""
Precomputes w_opt = w*(mu_star, Sigma) and f_opt = f(w_opt, mu_star, Sigma)
once per (dataset, lambda). These never depend on the model.

OracleAugmentedDataset also optionally carries the precomputed realized MF-DFA
log-fluctuation targets. Items are 6-tuples (no MF) or 7-tuples (with MF), so
code written for the old 6-tuple keeps working.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from models.mvo_cache import get_mvo_layer


@torch.no_grad()
def precompute_oracle(
    dataset, lam, device, max_weight_k=1, batch_size=64, num_workers=0
):
    device_t = torch.device(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device_t.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    all_w_opt, all_f_opt = [], []
    layer = None
    for x, y, cov, L in loader:
        y = y.to(device_t, non_blocking=True)
        cov = cov.to(device_t, non_blocking=True)
        L = L.to(device_t, non_blocking=True)
        if layer is None:
            layer = get_mvo_layer(y.shape[1], lam, max_weight_k, device_t)
        w_opt = layer(y, L=L)
        quad = torch.einsum("bi,bij,bj->b", w_opt, cov, w_opt)
        lin = torch.einsum("bi,bi->b", y, w_opt)
        f_opt = lam * quad - lin
        all_w_opt.append(w_opt.cpu())
        all_f_opt.append(f_opt.cpu())
    return torch.cat(all_w_opt), torch.cat(all_f_opt)


class OracleAugmentedDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        w_opt: torch.Tensor,
        f_opt: torch.Tensor,
        mf_target: torch.Tensor | None = None,
        mf_ref: float | None = None,
    ):
        assert len(base_dataset) == len(w_opt) == len(f_opt)
        if mf_target is not None:
            assert len(mf_target) == len(base_dataset)
        self.base = base_dataset
        self.w_opt = w_opt
        self.f_opt = f_opt
        self.mf_target = mf_target
        self.mf_ref = mf_ref

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y, cov, L = self.base[idx]
        if self.mf_target is None:
            return x, y, cov, L, self.w_opt[idx], self.f_opt[idx]
        return x, y, cov, L, self.w_opt[idx], self.f_opt[idx], self.mf_target[idx]

    def __getattr__(self, name):
        # Guard against recursion during unpickling (multiprocessing workers).
        if name in ("base", "w_opt", "f_opt", "mf_target", "mf_ref"):
            raise AttributeError(name)
        base = self.__dict__.get("base", None)
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)
