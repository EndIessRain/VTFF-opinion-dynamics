# -*- coding: utf-8 -*-
"""Statistics for Supplementary Notes 6-8 (batch 3), computed from repository CSVs.

Run from the repository root:  python scripts/paper_stats/stats_batch3.py
Output: results/paper_stats/stats_batch3.txt
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "results", "paper_stats")
os.makedirs(OUT, exist_ok=True)
lines = []


def welch(a, b, label):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = a.mean() - b.mean()
    se = np.sqrt(va + vb)
    tcrit = stats.t.ppf(0.975, df)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    d = diff / sp
    g = d * (1 - 3 / (4 * (len(a) + len(b)) - 9))
    lines.append(f"{label}: n = {len(a)} vs {len(b)}; mean {a.mean():.4f} vs {b.mean():.4f}; "
                 f"difference {diff:.4f} (95% CI {diff - tcrit * se:.4f} to {diff + tcrit * se:.4f}); "
                 f"Welch t = {t:.3f}, df = {df:.1f}, two-sided p = {p:.4f}; Hedges g = {g:.2f}")


rw = pd.read_csv(os.path.join(REPO, "results", "summary", "reconnect_ablation_results.csv"))
on, off = rw[rw.reconnect == True], rw[rw.reconnect == False]  # noqa: E712
welch(on.gl_ratio, off.gl_ratio, "Rewiring ablation, final G/L (on vs off)")
welch(on.local_variance, off.local_variance, "Rewiring ablation, final local variance (on vs off)")
same_t0 = (on.sort_values("seed").first_fission_t.values == off.sort_values("seed").first_fission_t.values).all()
lines.append(f"Rewiring ablation: first-fission time identical seed by seed: {same_t0}")
lines.append(f"Rewiring ablation: edge count on {on.n_edges.mean():.1f}, off {off.n_edges.mean():.1f}, "
             f"reduction {(1 - off.n_edges.mean() / on.n_edges.mean()) * 100:.1f}%")

asym = pd.read_csv(os.path.join(REPO, "results", "summary", "asymmetric_signal_results.csv"))
rho, p = stats.spearmanr(asym.p_signal_A, asym.first_fission_t)
lines.append(f"Asymmetric signals: Spearman rho(p_A, t0) over all runs = {rho:.3f}, p = {p:.2e}, n = {len(asym)}")

txt = "\n".join(lines)
open(os.path.join(OUT, "stats_batch3.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
