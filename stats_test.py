"""
Paired significance tests: MF variants (beta > 0) vs the same method with beta = 0,
paired over seeds, for every (lambda, alpha, beta, metric).

    python stats_test.py outputs/dfl_mvo_dow30/results_mf/mf_per_seed_TEST.csv

Notes
  * Holm correction is applied per metric over all (lambda, alpha, beta) tests.
  * Wilcoxon needs at least 6 paired seeds to be able to reach p < 0.05
    (n=5 has a minimum two-sided p of 0.0625). Use --seeds 10.
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["sharpe", "mdd", "mse", "mf_err", "logFq_err", "h_err", "regret"]


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def main(path):
    df = pd.read_csv(path)
    rows = []
    for (lam, a), g in df.groupby(["lambda", "alpha"]):
        base = g[g.beta == 0].set_index("seed")
        if base.empty:
            continue
        for b, gb in g[g.beta > 0].groupby("beta"):
            gb = gb.set_index("seed")
            for m in METRICS:
                d = (gb[m] - base[m]).dropna()
                if len(d) < 3:
                    continue
                p_t = stats.ttest_rel(gb[m].loc[d.index], base[m].loc[d.index]).pvalue
                p_w = (
                    stats.wilcoxon(d).pvalue
                    if len(d) >= 6 and (d != 0).any()
                    else np.nan
                )
                rows.append(
                    dict(
                        lam=lam,
                        alpha=a,
                        beta=b,
                        metric=m,
                        n_seeds=len(d),
                        delta=d.mean(),
                        p_t=p_t,
                        p_w=p_w,
                    )
                )

    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("No paired comparisons found (need beta=0 and beta>0 rows).")
    out["p_t_holm"] = out.groupby("metric")["p_t"].transform(lambda p: holm(p))
    print(out.round(4).to_string(index=False))
    out.to_csv(path.replace(".csv", "_stats.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
