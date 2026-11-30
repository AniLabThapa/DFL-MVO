"""
Loss functions: MSE, MVO regret and multifractal MF regularization.

    L_total =
        alpha * L_regret
        + (1 - alpha) * mse_scale * L_MSE
        + beta * L_MF

beta = 0 reproduces the original MSE + MVO regret objective.
alpha = 1, beta = 0 gives the original decision-focused objective.
"""

import torch
import torch.nn as nn

from models.mvo_cache import get_mvo_layer


def mse_loss(mu_hat: torch.Tensor, mu_star: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(mu_hat, mu_star, reduction="mean")


def mvo_objective_value(
    w: torch.Tensor,
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    quad = torch.einsum("bi,bij,bj->b", w, Sigma, w)
    lin = torch.einsum("bi,bi->b", mu, w)
    return lam * quad - lin


class MVORegretLoss(nn.Module):
    def __init__(
        self,
        n_assets,
        lam,
        max_weight_k,
        device="cpu",
    ):
        super().__init__()

        self.lam = lam

        self.mvo_layer = get_mvo_layer(
            n_assets,
            lam,
            max_weight_k,
            device,
            train_mode=True,
        )

    def forward(
        self,
        mu_hat,
        mu_star,
        Sigma,
        L=None,
        w_opt=None,
        f_opt=None,
    ):
        if w_opt is None or f_opt is None:
            raise ValueError("MVO regret requires precomputed w_opt and f_opt.")

        w_hat = self.mvo_layer(mu_hat, L=L)

        f_hat = mvo_objective_value(w_hat, mu_star, Sigma, self.lam)

        return (f_hat - f_opt).mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        n_assets,
        lam,
        alpha,
        mse_scale,
        max_weight_k,
        device="cpu",
        beta: float = 0.0,
        mf_loss: nn.Module | None = None,
    ):
        super().__init__()

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        if beta < 0:
            raise ValueError("beta must be non-negative.")

        self.alpha = alpha
        self.beta = beta
        self.mse_scale = mse_scale
        self.mf_loss = mf_loss

        if beta > 0 and mf_loss is None:
            raise ValueError("beta > 0 requires an mf_loss module.")

        self.mvo_loss = (
            MVORegretLoss(
                n_assets=n_assets,
                lam=lam,
                max_weight_k=max_weight_k,
                device=device,
            )
            if alpha > 0
            else None
        )

    def forward(
        self,
        mu_hat,
        mu_star,
        Sigma,
        L=None,
        w_opt=None,
        f_opt=None,
        mf_target=None,
    ):
        l_mse = mse_loss(mu_hat, mu_star)

        if self.alpha > 0:
            l_mvo = self.mvo_loss(
                mu_hat,
                mu_star,
                Sigma,
                L=L,
                w_opt=w_opt,
                f_opt=f_opt,
            )
        else:
            l_mvo = mu_hat.new_zeros(())

        if self.beta > 0:
            if mf_target is None:
                raise ValueError("MF loss requires mf_target in the batch.")

            l_mf = self.mf_loss(mu_hat, mf_target)
        else:
            l_mf = mu_hat.new_zeros(())

        total = (
            self.alpha * l_mvo
            + (1.0 - self.alpha) * self.mse_scale * l_mse
            + self.beta * l_mf
        )

        return {
            "total": total,
            "mse": l_mse.detach(),
            "mvo_regret": l_mvo.detach(),
            "mf": l_mf.detach(),
        }
