# DFL-MVO: Decision-Focused Learning for Mean-Variance Portfolio Selection

A full, GPU-ready reproduction of:

> Lee, Jeon, Bae & Lee (2025). *Return Prediction for Mean-Variance Portfolio
> Selection: How Decision-Focused Learning Shapes Forecasting Models*. ICAIF '25.

This implements the paper's full pipeline: a return-prediction MLP, a
**differentiable MVO layer** (via `cvxpylayers`) that lets gradients flow from
portfolio decisions back into the prediction model, the combined
MSE/decision-focused loss, and the empirical analysis that reproduces the
paper's tables and figures (asset concentration, portfolio performance, and
the characteristic DFL prediction-bias polarization).

## Key theoretical result implemented

For the unconstrained MVO problem, the paper shows the DFL gradient is the
MSE gradient **tilted by the inverse covariance matrix**:

```
dU(mu*, mu_hat)/dmu_hat = (1 / 2*lambda) * Sigma^-1 * (mu* - mu_hat)
```

`scripts/verify_gradient.py` numerically verifies that autograd through our
implementation matches this closed form to numerical precision (see below).

## Project structure

```
dfl_mvo/
├── config.py              # All experiment hyperparameters (dataclasses)
├── data/
│   ├── data_loader.py      # DOW30/S&P100 download (yfinance) + synthetic data,
│   │                        # rolling (X, y, Sigma) windowing, torch Dataset
│   └── __init__.py
├── models/
│   ├── predictor.py         # 4-layer MLP: F_theta(x) -> mu_hat
│   ├── mvo_layer.py          # Differentiable MVO solve (cvxpylayers) +
│   │                          # closed-form unconstrained solution / gradient
│   └── __init__.py
├── losses.py                # MSE, MVO regret (Eq. 11), combined loss (Eq. 12)
├── train.py                 # Training loop: early stopping, checkpointing
├── evaluate.py               # Backtesting, Table 1 & 2 metrics, bias analysis
├── figures.py                 # Reproduces Figures 2-5 as matplotlib PNGs
├── main.py                    # CLI entry point: runs the full alpha x lambda
│                                # x seed grid and saves all tables/figures
├── scripts/
│   └── verify_gradient.py      # Sanity-checks Eq. (8) against autograd
├── requirements.txt
└── outputs/
    ├── checkpoints/            # Saved model weights per (alpha, lambda, seed)
    ├── results/                 # table2_performance.csv, run_config.json
    ├── figures/                  # figure2-5 PNGs
    └── logs/                      # per-run training logs
```

## Setup

```bash
pip install -r requirements.txt
```

GPU is used automatically if available (`torch.cuda.is_available()`); the
`--device` flag lets you force `cpu` or `cuda`. Note: `cvxpylayers`' SCS
solver runs on CPU internally regardless of device — the MVO layer
transparently moves tensors to CPU for the solve and back to your chosen
device afterward, so the rest of the model (the MLP forward/backward pass)
still trains on GPU.

## Quick start

```bash
# Fast smoke test (synthetic data, tiny model, ~1 minute, CPU or GPU)
python main.py --synthetic --quick

# Verify the Section 3 theoretical gradient derivation
python -m scripts.verify_gradient

# Full reproduction on real DOW30 data (downloads via yfinance)
python main.py --universe dow30 --epochs 200 --seeds 5

# Full reproduction on S&P100
python main.py --universe sp100 --epochs 200 --seeds 5 \
    --alphas 0.0 0.25 0.5 0.75 1.0 --lambdas 0.1 0.5 1.0 5.0
```

Outputs:
- `outputs/results/table2_performance.csv` — annualized return, Sharpe, MDD,
  terminal wealth, and average active-asset count per (lambda, alpha),
  matching Table 2 of the paper.
- `outputs/figures/figure2_mse_regret_vs_alpha.png` — MSE vs. regret trade-off.
- `outputs/figures/figure3_updown_bias.png` — Up/Down group bias polarization.
- `outputs/figures/figure4_inout_distributions.png` — predicted-return
  distributions for portfolio-included vs. excluded assets.
- `outputs/figures/figure5_topbottom_bias_timeseries.png` — bias time series
  for top vs. bottom-weighted assets, MSE (alpha=0) vs. pure DFL (alpha=1).

## Implementation notes / design decisions

1. **Differentiable MVO layer (`models/mvo_layer.py`).** `cvxpy`'s DPP rules
   forbid a quadratic form `w^T Sigma w` where `Sigma` is itself a
   `Parameter`. We use the standard reformulation: pass the **Cholesky
   factor** `L` (`Sigma = L L^T`) as the parameter and write the risk term as
   `sum_squares(L^T w)`, which is DPP-compliant and mathematically identical.
2. **Regret loss (Eq. 11)** solves the MVO problem twice per batch: once with
   the model's prediction `mu_hat` (differentiable, gradients flow back into
   the MLP) and once with the ground truth `mu*` (wrapped in `no_grad`, since
   it only defines the oracle baseline for the regret).
3. **`alpha=0` fast path.** When `alpha=0` the combined loss skips the (much
   more expensive) MVO solve entirely and trains on pure MSE, matching the
   paper's baseline while keeping training fast.
4. **Synthetic data mode (`--synthetic`).** A factor-model return generator
   is included so the full pipeline can be developed/tested without network
   access or waiting on `yfinance` downloads; it preserves realistic
   cross-sectional correlation structure, which is what DFL's `Sigma^-1`
   tilting mechanism exploits. Swap to real data by omitting `--synthetic`.
5. **Universe lists.** `DOW30_TICKERS` reflects current index composition;
   `SP100_TICKERS` is a representative list — refresh against the current
   index membership for exact reproduction, since composition drifts over
   time.
6. **Numerical stability.** Rolling covariance matrices get a small `1e-6`
   diagonal jitter before use, and the MVO layer adds a further `1e-8`
   jitter before Cholesky factorization, to guard against near-singular
   covariance estimates on short lookback windows.

## Verified correctness

- `scripts/verify_gradient.py` confirms the autograd gradient through the
  unconstrained closed-form solution matches Eq. (8) to ~1e-11 absolute
  error (float64).
- The constrained `cvxpylayers` MVO layer was verified to produce valid
  portfolios (weights sum to 1, non-negative, upper-bounded) and to support
  full backpropagation into upstream model parameters.
- The full `alpha x lambda x seed` training grid, backtesting, table
  generation, and figure generation were run end-to-end on synthetic data.

## Extending to real data

By default (`--universe dow30`, no `--synthetic`), `main.py` will call
`yfinance` to download adjusted close prices for 2010-01-01 to 2024-12-31,
cache them to `data/cache/`, and proceed with the same pipeline. This
requires network access to Yahoo Finance from wherever you run the script.
