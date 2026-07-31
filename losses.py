"""
Loss functions from Section 4.2 of the paper.

L_MSE      : Eq. (10)-style, standard prediction loss
L_MVO      : Eq. (11), the decision-focused regret loss
L_Combined : Eq. (12), alpha * L_MVO + (1 - alpha) * L_MSE
"""
import torch
import torch.nn as nn

from models.mvo_layer import DifferentiableMVOLayer


def mse_loss(mu_hat: torch.Tensor, mu_star: torch.Tensor) -> torch.Tensor:
    """L_MSE = (1/N) * sum_i (mu*_i - mu_hat_i)^2, averaged over the batch."""
    return nn.functional.mse_loss(mu_hat, mu_star, reduction="mean")


def mvo_objective_value(w: torch.Tensor, mu: torch.Tensor, Sigma: torch.Tensor,
                         lam: float) -> torch.Tensor:
    """f(w, mu) = lambda * w^T Sigma w - mu^T w   (note: this is the *risk-adjusted
    cost*, i.e. the negative of the utility maximized in Eq. 4/5, matching the
    sign convention used for the regret in Eq. 11)."""
    quad = torch.einsum("bi,bij,bj->b", w, Sigma, w)
    lin = torch.einsum("bi,bi->b", mu, w)
    return lam * quad - lin


class MVORegretLoss(nn.Module):
    """L_MVO = Regret(w*(mu_hat), mu*)
             = f(w*(mu_hat), mu*) - f(w*(mu*), mu*)                (Eq. 11)

    Requires solving the MVO problem twice per batch element: once with the
    model's prediction mu_hat (the actual decision that would be taken) and
    once with the ground truth mu* (the oracle decision), so that regret is
    always >= 0 and measures the cost of imperfect prediction *in decision
    space* rather than in prediction space.
    """

    def __init__(self, n_assets: int, lam: float, max_weight_k=None,
                 long_only: bool = True, fully_invested: bool = True):
        super().__init__()
        self.lam = lam
        self.mvo_layer = DifferentiableMVOLayer(
            n_assets=n_assets, lam=lam, max_weight_k=max_weight_k,
            long_only=long_only, fully_invested=fully_invested,
        )

    def forward(self, mu_hat: torch.Tensor, mu_star: torch.Tensor,
                Sigma: torch.Tensor):
        w_hat = self.mvo_layer(mu_hat, Sigma)          # w*(mu_hat), differentiable
        with torch.no_grad():
            w_opt = self.mvo_layer(mu_star, Sigma)     # w*(mu*), oracle decision

        f_hat = mvo_objective_value(w_hat, mu_star, Sigma, self.lam)
        f_opt = mvo_objective_value(w_opt, mu_star, Sigma, self.lam)
        regret = (f_hat - f_opt).mean()
        return regret, w_hat, w_opt


class CombinedLoss(nn.Module):
    """L_Combined = alpha * L_MVO + (1 - alpha) * mse_scale * L_MSE   (Eq. 12)"""

    def __init__(self, n_assets: int, lam: float, alpha: float,
                 mse_scale: float = 1.0, max_weight_k=None,
                 long_only: bool = True, fully_invested: bool = True):
        super().__init__()
        self.alpha = alpha
        self.mse_scale = mse_scale
        self.mvo_loss = MVORegretLoss(
            n_assets=n_assets, lam=lam, max_weight_k=max_weight_k,
            long_only=long_only, fully_invested=fully_invested,
        )

    def forward(self, mu_hat: torch.Tensor, mu_star: torch.Tensor,
                Sigma: torch.Tensor):
        l_mse = mse_loss(mu_hat, mu_star)
        if self.alpha > 0:
            l_mvo, w_hat, w_opt = self.mvo_loss(mu_hat, mu_star, Sigma)
        else:
            # skip the (expensive) optimization solve entirely when alpha == 0
            l_mvo = torch.zeros((), device=mu_hat.device)
            w_hat, w_opt = None, None

        total = self.alpha * l_mvo + (1 - self.alpha) * self.mse_scale * l_mse
        return {
            "total": total,
            "mse": l_mse.detach(),
            "mvo_regret": l_mvo.detach() if torch.is_tensor(l_mvo) else l_mvo,
            "w_hat": w_hat,
            "w_opt": w_opt,
        }
