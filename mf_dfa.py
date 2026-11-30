"""
Differentiable MF-DFA and Multifractal Structure-Preserving Loss
================================================================

Research objective:
    Multifractal Structure-Preserving Decision-Focused Learning
    for Portfolio Optimization.

Inputs:
    realized returns:  (T, N)
    predicted returns: (T, N)

MF-DFA output:
    log F_q(s): (B, N, Q, S)

Proposed MF loss:
    L_MF = mean(
        (log F_q_pred(s) - log F_q_real(s)) ** 2
    )

Final training objective:

    L_total =
        alpha * L_regret
        + (1 - alpha) * mse_scale * L_MSE
        + beta * L_MF

where:

    L_regret:
        Decision-focused MVO regret.

    L_MSE:
        Mean squared prediction error.

    L_MF:
        Normalized direct log-fluctuation matching loss.

Important:
    - alpha controls the balance between prediction accuracy
      and decision-focused portfolio regret.
    - beta controls the contribution of multifractal
      structure preservation.
    - beta = 0 recovers the original DFL objective.
    - alpha = 0 gives MSE-based learning with optional MF regularization.
"""

import math
import warnings
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

# ============================================================
# 1. Polynomial detrending projection matrix
# ============================================================


def _detrend_matrix(s: int, order: int) -> torch.Tensor:
    """
    Construct the polynomial residual-maker projection matrix.

        P = I - A A^+

    where:
        A: polynomial design matrix, shape (s, order + 1)
        A^+: Moore-Penrose pseudoinverse

    For a row-vector segment Y:

        residual = Y @ P

    Polynomial terms have degrees 0, 1, ..., order.
    """

    if s <= order + 1:
        raise ValueError(
            f"Segment length s={s} must exceed " f"polynomial order order={order}."
        )

    # Normalized time coordinates improve numerical conditioning.
    t = torch.arange(s, dtype=torch.float64)
    t = (t - t.mean()) / t.std(unbiased=False)

    # Polynomial design matrix.
    A = torch.stack(
        [t**p for p in range(order + 1)],
        dim=1,
    )

    # Residual-maker projection matrix.
    P = torch.eye(s, dtype=torch.float64) - A @ torch.linalg.pinv(A)

    # Enforce symmetry against floating-point numerical errors.
    P = 0.5 * (P + P.T)

    return P.to(torch.float32)


# ============================================================
# 2. Differentiable MF-DFA
# ============================================================


class DifferentiableMFDFA(nn.Module):
    """
    Differentiable multifractal detrended fluctuation analysis.

    Input:
        x: (B, T, N)

    Output:
        log F_q(s): (B, N, Q, S)

    Standard MF-DFA procedure:

        1. Construct demeaned cumulative profile.
        2. Divide profile into forward and backward segments.
        3. Detrend each segment using polynomial regression.
        4. Calculate segment fluctuation variances.
        5. Calculate generalized q-order fluctuation functions.
        6. Return log F_q(s).
    """

    def __init__(
        self,
        seq_len: int,
        scales: Sequence[int],
        qs: Sequence[float],
        order: int = 1,
        eps: float = 1e-30,
    ):
        super().__init__()

        if seq_len < 8:
            raise ValueError("seq_len must be at least 8.")

        if order < 0:
            raise ValueError("Polynomial detrending order must be nonnegative.")

        if eps <= 0 or not math.isfinite(float(eps)):
            raise ValueError("eps must be positive and finite.")

        self.seq_len = int(seq_len)
        self.order = int(order)
        self.eps = float(eps)

        # ----------------------------------------------------
        # Validate q values.
        # ----------------------------------------------------

        self.qs = [float(q) for q in qs]

        if not self.qs:
            raise ValueError("At least one q value is required.")

        if not all(math.isfinite(q) for q in self.qs):
            raise ValueError("All q values must be finite.")

        if len(set(self.qs)) != len(self.qs):
            raise ValueError("Duplicate q values are not allowed.")

        # ----------------------------------------------------
        # Validate scales.
        # ----------------------------------------------------

        requested_scales = [int(s) for s in scales]

        if not requested_scales:
            raise ValueError("At least one MF-DFA scale is required.")

        if len(set(requested_scales)) != len(requested_scales):
            raise ValueError("Duplicate MF-DFA scales are not allowed.")

        # At least two distinct scales are needed to compare
        # scale-dependent fluctuation patterns.
        valid_scales = [
            s for s in requested_scales if order + 2 <= s <= self.seq_len // 2
        ]

        invalid_scales = [s for s in requested_scales if s not in valid_scales]

        if invalid_scales:
            warnings.warn(
                f"Ignoring invalid scales {invalid_scales}. "
                f"Valid scales satisfy "
                f"{order + 2} <= s <= {self.seq_len // 2}.",
                stacklevel=2,
            )

        self.scales = sorted(valid_scales)

        if len(self.scales) < 2:
            raise ValueError("At least two valid distinct scales are required.")

        # ----------------------------------------------------
        # Check the number of segments at each scale.
        # ----------------------------------------------------

        for s in self.scales:

            n_segments = self.seq_len // s

            if n_segments < 3:
                warnings.warn(
                    f"Scale s={s} has only "
                    f"{2 * n_segments} segment evaluations. "
                    "The fluctuation estimate may be unstable.",
                    stacklevel=2,
                )

        # ----------------------------------------------------
        # Register detrending matrices as buffers.
        # ----------------------------------------------------

        for i, s in enumerate(self.scales):

            self.register_buffer(
                f"P{i}",
                _detrend_matrix(s, self.order),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            Tensor of shape (B, T, N).

        Returns
        -------
        log_fq:
            Tensor of shape (B, N, Q, S).
        """

        if x.ndim != 3:
            raise ValueError(
                f"Expected input shape (B,T,N), " f"received {tuple(x.shape)}."
            )

        B, T, N = x.shape

        if B == 0 or N == 0:
            raise ValueError("Batch size and number of assets must be positive.")

        if T != self.seq_len:
            raise ValueError(
                f"Expected sequence length {self.seq_len}, " f"received {T}."
            )

        # Use float32 consistently with the projection matrices.
        # This conversion preserves gradients.
        x = x.to(dtype=torch.float32)

        # (B,T,N) -> (B,N,T)
        x = x.permute(0, 2, 1)

        # ----------------------------------------------------
        # Step 1. Construct the demeaned cumulative profile.
        #
        # Y(i) = sum_{k=1}^{i} (x_k - mean(x))
        # ----------------------------------------------------

        profile = torch.cumsum(
            x - x.mean(dim=-1, keepdim=True),
            dim=-1,
        )

        output_per_scale = []

        # ----------------------------------------------------
        # Step 2-5. Calculate generalized fluctuation
        # functions for every scale.
        # ----------------------------------------------------

        for i, s in enumerate(self.scales):

            P = getattr(self, f"P{i}")

            n_segments = T // s

            # Forward segmentation.
            head = profile[..., : n_segments * s]

            head = head.reshape(
                B,
                N,
                n_segments,
                s,
            )

            # Backward segmentation.
            tail = profile[..., T - n_segments * s :]

            tail = tail.reshape(
                B,
                N,
                n_segments,
                s,
            )

            # Combine forward and backward segments.
            segments = torch.cat(
                [head, tail],
                dim=2,
            )

            # Polynomial detrending.
            residuals = segments @ P

            # Segment fluctuation variances:
            #
            # F²(v,s) = (1/s) * sum_i residual(v,i)²
            f2 = residuals.square().mean(dim=-1)

            # Numerical protection.
            #
            # For negative q, very small fluctuations receive
            # high weight. The floor can therefore affect results.
            log_f2 = torch.log(f2.clamp_min(self.eps))

            n_total_segments = log_f2.shape[-1]

            output_per_q = []

            # ------------------------------------------------
            # Generalized q-order fluctuation functions.
            # ------------------------------------------------

            for q in self.qs:

                if abs(q) < 1e-8:

                    # q = 0 mathematical limit:
                    #
                    # log F_0(s) = (1/2) * mean(log F²(v,s))
                    #
                    log_fq = 0.5 * log_f2.mean(dim=-1)

                else:

                    # q != 0:
                    #
                    # log F_q(s) =
                    # (1/q) * log[
                    #   mean_v exp((q/2) * log F²(v,s))
                    # ]
                    #
                    log_fq = (
                        torch.logsumexp(
                            0.5 * q * log_f2,
                            dim=-1,
                        )
                        - math.log(n_total_segments)
                    ) / q

                output_per_q.append(log_fq)

            # Shape: (B,N,Q)
            scale_output = torch.stack(
                output_per_q,
                dim=-1,
            )

            output_per_scale.append(scale_output)

        # Final shape: (B,N,Q,S)
        return torch.stack(
            output_per_scale,
            dim=-1,
        )


# ============================================================
# 3. MF-DFA construction
# ============================================================


def make_mfdfa(
    mf_cfg,
    block_len: int,
) -> DifferentiableMFDFA:
    """
    Construct MF-DFA using the supplied configuration.

    Expected configuration attributes:
        scales
        qs
        order

    Optional:
        eps
    """

    return DifferentiableMFDFA(
        seq_len=block_len,
        scales=mf_cfg.scales,
        qs=mf_cfg.qs,
        order=mf_cfg.order,
        eps=getattr(mf_cfg, "eps", 1e-30),
    )


# ============================================================
# 4. Rolling MF-DFA table
# ============================================================


@torch.no_grad()
def rolling_mf_table(
    seq: torch.Tensor,
    mf: DifferentiableMFDFA,
    step: int = 1,
    chunk: int = 256,
) -> torch.Tensor:
    """
    Calculate MF-DFA statistics for consecutive rolling windows.

    Parameters
    ----------
    seq:
        (n,N) realized or predicted return sequence.

    mf:
        DifferentiableMFDFA module.

    step:
        Rolling-window stride. Use 1 for every valid start.

    chunk:
        Number of windows processed together.

    Returns
    -------
    table:
        (W,N,Q,S)

    where:
        W = floor((n - block_len) / step) + 1
    """

    if seq.ndim != 2:
        raise ValueError(
            f"Expected sequence shape (n,N), " f"received {tuple(seq.shape)}."
        )

    if step < 1:
        raise ValueError("Rolling step must be at least 1.")

    if chunk < 1:
        raise ValueError("chunk must be at least 1.")

    if len(seq) < mf.seq_len:
        raise ValueError(
            f"Sequence length {len(seq)} is shorter than "
            f"MF-DFA window length {mf.seq_len}."
        )

    if seq.shape[1] == 0:
        raise ValueError("Number of assets must be positive.")

    seq = seq.to(dtype=torch.float32)

    if not torch.isfinite(seq).all():
        raise ValueError("Sequence contains NaN or infinite values.")

    # Ensure the input and MF-DFA buffers are on the same device.
    first_buffer = next(mf.buffers(), None)

    if first_buffer is not None and seq.device != first_buffer.device:
        raise ValueError(
            "Sequence and MF-DFA module must be on the same device. "
            "Move the MF-DFA module using mf.to(seq.device)."
        )

    # Generate rolling windows.
    #
    # Shape: (W,N,T)
    windows = seq.unfold(
        dimension=0,
        size=mf.seq_len,
        step=step,
    )

    # Shape: (W,T,N)
    windows = windows.permute(0, 2, 1).contiguous()

    results = []

    for start in range(0, len(windows), chunk):

        batch = windows[start : start + chunk]

        results.append(mf(batch))

    if not results:
        raise ValueError("No valid rolling windows were generated.")

    return torch.cat(
        results,
        dim=0,
    )


# ============================================================
# 5. Precompute realized MF-DFA training targets
# ============================================================


@torch.no_grad()
def precompute_block_targets(
    y: torch.Tensor,
    block_len: int,
    mf_cfg,
    chunk: int = 256,
):
    """
    Precompute realized MF-DFA targets for all valid block starts.

    Parameters
    ----------
    y:
        Realized returns, shape (n,N).

    block_len:
        Length of each consecutive block.

    mf_cfg:
        MF-DFA configuration.

    chunk:
        Rolling-window processing chunk size.

    Returns
    -------
    targets:
        Shape (n,N,Q,S).

        targets[j] corresponds to the block:

            y[j : j + block_len]

        Rows after the last valid block start are padded with
        the final valid target. They must never be sampled.

    ref:
        Scalar normalization reference computed using only
        valid training windows.
    """

    if y.ndim != 2:
        raise ValueError("y must have shape (n,N).")

    n, N = y.shape

    if N == 0:
        raise ValueError("y must contain at least one asset.")

    if block_len < 1:
        raise ValueError("block_len must be positive.")

    if n < block_len:
        raise ValueError(f"Need at least {block_len} observations, got {n}.")

    if not torch.isfinite(y).all():
        raise ValueError("Realized returns contain NaN or infinite values.")

    y = y.to(dtype=torch.float32)

    # Construct MF-DFA on the same device as realized returns.
    mf = make_mfdfa(
        mf_cfg,
        block_len,
    ).to(y.device)

    # Every valid rolling start.
    valid_table = rolling_mf_table(
        y,
        mf,
        step=1,
        chunk=chunk,
    )

    if valid_table.shape[0] != n - block_len + 1:
        raise RuntimeError("Unexpected number of valid target windows.")

    if not torch.isfinite(valid_table).all():
        raise ValueError("MF-DFA targets contain non-finite values.")

    # --------------------------------------------------------
    # Scalar normalization reference.
    #
    # Variance is calculated over valid training windows,
    # separately for every asset, q, and scale, then averaged.
    # --------------------------------------------------------

    ref = valid_table.var(
        dim=0,
        unbiased=False,
    ).mean()

    if not torch.isfinite(ref):
        raise ValueError("MF-DFA normalization reference is not finite.")

    ref_value = max(
        float(ref.item()),
        1e-12,
    )

    # --------------------------------------------------------
    # Pad target table to length n for start-index alignment.
    #
    # Valid starts are 0,...,n-block_len.
    # The padded rows must not be sampled.
    # --------------------------------------------------------

    n_valid = valid_table.shape[0]

    pad = n - n_valid

    if pad > 0:

        padding = valid_table[-1:].expand(
            pad,
            *valid_table.shape[1:],
        )

        targets = torch.cat(
            [valid_table, padding],
            dim=0,
        )

    else:
        targets = valid_table

    return targets, ref_value


# ============================================================
# 6. Direct log-fluctuation matching loss
# ============================================================


class BlockMultifractalLoss(nn.Module):
    """
    Direct MF-DFA fluctuation-matching loss.

    Parameters
    ----------
    mu_hat:
        Predicted returns, shape (T,N).

    mf_target:
        Precomputed realized MF-DFA target.

        Accepted shapes:
            (1,N,Q,S)
            (N,Q,S)

        The target must correspond to the same block start
        as mu_hat.

    Returns
    -------
    Scalar normalized MF loss:

        mean((log F_q_pred(s) - log F_q_real(s))²) / ref
    """

    def __init__(
        self,
        mf_cfg,
        block_len: int,
        ref: float,
    ):
        super().__init__()

        if block_len < 1:
            raise ValueError("block_len must be positive.")

        if not math.isfinite(float(ref)) or ref <= 0:
            raise ValueError("MF normalization reference must be positive and finite.")

        self.block_len = int(block_len)

        self.mf = make_mfdfa(
            mf_cfg,
            block_len,
        )

        self.ref = float(ref)

    def forward(
        self,
        mu_hat: torch.Tensor,
        mf_target: torch.Tensor,
    ) -> torch.Tensor:

        if mu_hat.ndim != 2:
            raise ValueError("mu_hat must have shape (T,N).")

        if mu_hat.shape[0] != self.block_len:
            raise ValueError(
                f"Expected block length {self.block_len}, "
                f"received {mu_hat.shape[0]}."
            )

        if mf_target.ndim == 3:
            mf_target = mf_target.unsqueeze(0)

        if mf_target.ndim != 4:
            raise ValueError("mf_target must have shape (1,N,Q,S) " "or (N,Q,S).")

        if mf_target.shape[0] != 1:
            raise ValueError("Pass exactly one realized target window.")

        # Predicted log F_q(s).
        #
        # (T,N) -> (1,T,N) -> (1,N,Q,S)
        pred = self.mf(mu_hat.unsqueeze(0))

        # Realized target.
        target = mf_target.to(
            device=pred.device,
            dtype=pred.dtype,
        )

        if pred.shape != target.shape:
            raise ValueError(
                f"Predicted MF shape {tuple(pred.shape)} "
                f"does not match target shape {tuple(target.shape)}."
            )

        if not torch.isfinite(target).all():
            raise ValueError("MF-DFA target contains non-finite values.")

        # Direct log-fluctuation matching.
        #
        # No scale centering.
        # No h(q) estimation.
        # No additional spectrum calculation.
        loss = (pred - target).square().mean()

        return loss / self.ref


# ============================================================
# 7. MF-DFA evaluation
# ============================================================


@torch.no_grad()
def mf_sequence_error(
    mu_hat: np.ndarray,
    y: np.ndarray,
    mf_cfg,
    block_len: int,
    ref: float,
    step: int = 1,
    chunk: int = 256,
) -> float:
    """
    Evaluate direct log-fluctuation matching error.

    Parameters
    ----------
    mu_hat:
        Predicted return sequence, shape (n,N).

    y:
        Realized return sequence, shape (n,N).

    block_len:
        MF-DFA rolling-window length.

    ref:
        Training normalization reference.
        Use the reference calculated from training data.

    step:
        Rolling-window stride.

    Returns
    -------
    Normalized mean squared difference between predicted
    and realized log F_q(s) values.
    """

    if ref <= 0 or not math.isfinite(float(ref)):
        raise ValueError("ref must be positive and finite.")

    mu_hat = np.asarray(mu_hat)
    y = np.asarray(y)

    if mu_hat.ndim != 2 or y.ndim != 2:
        raise ValueError("mu_hat and y must both have shape (n,N).")

    if mu_hat.shape != y.shape:
        raise ValueError(
            f"Predicted and realized shapes differ: " f"{mu_hat.shape} vs {y.shape}."
        )

    if len(y) < block_len:
        raise ValueError("Test sequence is shorter than block_len.")

    if step < 1:
        raise ValueError("step must be at least 1.")

    device = torch.device("cpu")

    mf = make_mfdfa(
        mf_cfg,
        block_len,
    ).to(device)

    pred_seq = torch.as_tensor(
        mu_hat,
        dtype=torch.float32,
        device=device,
    )

    real_seq = torch.as_tensor(
        y,
        dtype=torch.float32,
        device=device,
    )

    pred_table = rolling_mf_table(
        pred_seq,
        mf,
        step=step,
        chunk=chunk,
    )

    real_table = rolling_mf_table(
        real_seq,
        mf,
        step=step,
        chunk=chunk,
    )

    # Both tables have the same shape:
    # (W,N,Q,S)
    if pred_table.shape != real_table.shape:
        raise RuntimeError("Predicted and realized MF-DFA table shapes differ.")

    # Direct log F_q(s) matching.
    error = (pred_table - real_table).square().mean() / max(float(ref), 1e-12)

    return float(error.item())

