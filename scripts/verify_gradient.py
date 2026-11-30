"""
Sanity checks for the MVO/DFL implementation.

Tests:
1. PyTorch autograd gradient vs. closed-form Eq. (8).
2. CVXPYLayers forward feasibility and backward gradient.

Run:
    python -m scripts.verify_gradient
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.mvo_layer import (
    DifferentiableMVOLayer,
    unconstrained_mvo_solution,
    analytical_dfl_gradient,
)


def test_cvxpylayers_gradient():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)

    batch = 4
    n_assets = 5
    lam = 0.5
    k = 1

    mu_hat = torch.randn(
        batch,
        n_assets,
        requires_grad=True,
        dtype=torch.float64,
    )

    A = torch.randn(batch, n_assets, n_assets)

    Sigma = torch.einsum("bij,bkj->bik", A, A) + 1e-2 * torch.eye(n_assets)

    L = torch.linalg.cholesky(Sigma)

    layer = DifferentiableMVOLayer(
        n_assets=n_assets,
        lam=lam,
        max_weight_k=k,
    )

    w = layer(mu_hat, L=L)

    # ---------------------------------------------------------
    # Forward checks
    # ---------------------------------------------------------

    assert torch.isfinite(w).all(), "CVXPYLayers returned non-finite portfolio weights."

    weight_sum_error = (w.sum(dim=-1) - 1.0).abs().max().item()

    assert weight_sum_error < 1e-4, (
        f"Fully-invested constraint violated: "
        f"max |sum(w)-1| = {weight_sum_error:.3e}"
    )

    min_weight = w.min().item()
    max_weight = w.max().item()

    assert (
        min_weight >= -1e-5
    ), f"Long-only constraint violated: min(w) = {min_weight:.3e}"

    upper_bound = 1.0 / k

    assert max_weight <= upper_bound + 1e-5, (
        f"Maximum-weight constraint violated: "
        f"max(w) = {max_weight:.3e}, "
        f"upper bound = {upper_bound:.3e}"
    )

    # ---------------------------------------------------------
    # Backward check
    # ---------------------------------------------------------

    loss = (w**2).sum()
    loss.backward()

    assert mu_hat.grad is not None, "CVXPYLayers did not produce a gradient for mu_hat."

    assert torch.isfinite(
        mu_hat.grad
    ).all(), "CVXPYLayers produced non-finite gradients."

    print("CVXPYLayers forward constraints: PASSED")
    print("CVXPYLayers backward gradient: PASSED")

    print(f"Max constraint violation: " f"{weight_sum_error:.3e}")

    print(f"Gradient norm: " f"{mu_hat.grad.norm().item():.3e}")


def test_analytical_gradient():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)

    batch, n_assets, lam = 8, 10, 0.5

    A = torch.randn(
        batch,
        n_assets,
        n_assets,
    )

    Sigma = torch.einsum("bij,bkj->bik", A, A) + 1e-2 * torch.eye(n_assets)

    Sigma_inv = torch.linalg.inv(Sigma)

    mu_star = torch.randn(
        batch,
        n_assets,
        requires_grad=False,
    )

    mu_hat = torch.randn(
        batch,
        n_assets,
        requires_grad=True,
    )

    w_hat = unconstrained_mvo_solution(
        mu_hat,
        Sigma_inv,
        lam,
    )

    U = torch.einsum(
        "bi,bi->b",
        w_hat,
        mu_star,
    ) - lam * torch.einsum(
        "bi,bij,bj->b",
        w_hat,
        Sigma,
        w_hat,
    )

    U.sum().backward()

    autograd_grad = mu_hat.grad

    analytic_grad = analytical_dfl_gradient(
        mu_hat.detach(),
        mu_star,
        Sigma_inv,
        lam,
    )

    max_abs_diff = (autograd_grad - analytic_grad).abs().max().item()

    rel_diff = max_abs_diff / (analytic_grad.abs().max().item() + 1e-12)

    print(f"Max abs difference " f"(autograd vs. analytical): " f"{max_abs_diff:.3e}")

    print(f"Relative difference: " f"{rel_diff:.3e}")

    assert max_abs_diff < 1e-4, (
        "Gradient mismatch: implementation " "does not match Eq. (8)"
    )

    print("Analytical Eq. (8) gradient: PASSED")


def main():
    print("=" * 60)
    print("MVO / DFL Gradient Verification")
    print("=" * 60)

    print("\n[1/2] Analytical Eq. (8) gradient")
    test_analytical_gradient()

    print("\n[2/2] CVXPYLayers gradient")
    test_cvxpylayers_gradient()

    print("\n" + "=" * 60)
    print("ALL GRADIENT CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
