# -*- coding: utf-8 -*-
"""Check of the circular-shift permutation test of the longitudinal panel (read-only).

Re-runs the logic of scripts/experiments/temporal_validation/update_permutation_test.py
(same seed, 1000 draws) on results/validation/temporal/panel_quantile.csv and reports
how many observations the shift can move and where the permuted coefficients lie
relative to the observed one. The within-month opinion shuffle is summarized from the
stored draws (permutation_draws.npz).

Run from the repository root:  python scripts/paper_stats/check_circular_perm.py
Output: results/paper_stats/check_circular_perm.txt
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TV = os.path.join(REPO, "results", "validation", "temporal")
sys.path.insert(0, os.path.join(REPO, "scripts", "experiments", "temporal_validation"))
import quantile_inference as L  # noqa: E402

CONTROLS = ["log_community_size", "mean_internal_degree", "log_community_activity",
            "activity_log_change", "mean_extremity_q", "mean_hostility_ratio", "community_age"]
HERE = os.path.dirname(os.path.abspath(__file__))
out = []

panel = pd.read_csv(os.path.join(TV, "panel_quantile.csv"))
panel = panel.assign(activity_log_change=panel["activity_log_change"].fillna(0.0))
df = panel.dropna(subset=["edge_dissolution"] + CONTROLS).copy()
y = df["edge_dissolution"].to_numpy(float)
cl = df["community_id"].to_numpy()
Xc, _ = L.design(df, CONTROLS)
v = df["var_local_q"].to_numpy(float)
obs = float(L.ols_cluster(np.hstack([Xc, L.zscore(v).reshape(-1, 1)]), y, cl)["beta"][-1])
groups = df.groupby("community_id").indices
movable = sum(len(i) for i in groups.values() if len(i) > 1)
out.append(f"observed coefficient {obs:.4f}; observations in tracks of two or more months {movable} of {len(df)}")

rng = np.random.default_rng(11)
draws = []
for _ in range(1000):
    vp = v.copy()
    for _, idx in groups.items():
        if len(idx) > 1:
            vp[idx] = np.roll(v[idx], rng.integers(1, len(idx)))
    draws.append(float(L.ols_cluster(np.hstack([Xc, L.zscore(vp).reshape(-1, 1)]), y, cl)["beta"][-1]))
d = np.array(draws)
out.append(f"circular shift: permuted coefficients mean {d.mean():.4f}, 2.5-97.5% {np.percentile(d, 2.5):.4f}-"
           f"{np.percentile(d, 97.5):.4f}, max {d.max():.4f}; share >= observed {np.mean(np.abs(d) >= abs(obs)):.3f}")
sh = np.load(os.path.join(TV, "permutation_draws.npz"))["shuffle"]
out.append(f"within-month shuffle (stored): mean {sh.mean():.4f}, 2.5-97.5% {np.percentile(sh, 2.5):.4f}-"
           f"{np.percentile(sh, 97.5):.4f}, max |coef| {np.abs(sh).max():.4f}; share >= observed "
           f"{np.mean(np.abs(sh) >= abs(obs)):.3f}")
txt = "\n".join(out)
print(txt)
open(os.path.join(REPO, "results", "paper_stats", "check_circular_perm.txt"), "w", encoding="utf-8").write(txt + "\n")
