"""
Sanity-checks Section 3 of the paper: verifies that the autograd gradient of
the (unconstrained) MVO utility w.r.t. mu_hat matches the closed-form
analytical gradient

    dU/dmu_hat = (1 / 2*lambda) * Sigma^{-1} (mu* - mu_hat)(Eq. 8)

Run with:  python -m scripts.verify_gradient
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.mvo_layer import unconstrained_mvo_solution, analytical_dfl_gradient


def main():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)  # avoid float32 noise dominating the check
    batch, n_assets, lam = 8, 10, 0.5

    # random PSD covariance matrices
    A = torch.randn(batch, n_assets, n_assets)
    Sigma = torch.einsum("bij,bkj->bik", A, A) + 1e-2 * torch.eye(n_assets)
    Sigma_inv = torch.linalg.inv(Sigma)

    mu_star = torch.randn(batch, n_assets, requires_grad=False)
    mu_hat = torch.randn(batch, n_assets, requires_grad=True)

    # U(mu*, mu_hat) = w*(mu_hat)^T mu* - lambda * w*(mu_hat)^T Sigma w*(mu_hat)
    w_hat = unconstrained_mvo_solution(mu_hat, Sigma_inv, lam)
    U = torch.einsum("bi,bi->b", w_hat, mu_star) - lam * torch.einsum(
        "bi,bij,bj->b", w_hat, Sigma, w_hat)
    U_sum = U.sum()
    U_sum.backward()

    autograd_grad = mu_hat.grad
    analytic_grad = analytical_dfl_gradient(mu_hat.detach(), mu_star, Sigma_inv, lam)

    max_abs_diff = (autograd_grad - analytic_grad).abs().max().item()
    rel_diff = max_abs_diff / (analytic_grad.abs().max().item() + 1e-12)

    print(f"Max abs difference (autograd vs. analytical): {max_abs_diff:.3e}")
    print(f"Relative difference: {rel_diff:.3e}")
    assert max_abs_diff < 1e-4, "Gradient mismatch: implementation does not match Eq. (8)"
    print("PASSED: autograd gradient matches the closed-form Eq. (8) derivation.")


if __name__ == "__main__":
    main()
