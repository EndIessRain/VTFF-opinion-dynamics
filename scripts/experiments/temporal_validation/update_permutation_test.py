"""Circular-shift permutation, rolling within each community's observed months."""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantile_inference as L
from quantile_panel_analysis import build_quantile_panel, CONTROLS

REPO_ROOT = Path(os.environ.get("VTFF_REPO_ROOT", Path(__file__).resolve().parents[3]))
OUT = Path(os.environ.get("VTFF_TEMPORAL_OUTPUT", REPO_ROOT / "outputs" / "temporal_validation"))
panel, nodes = build_quantile_panel()
df = panel.dropna(subset=["edge_dissolution"]+CONTROLS).copy()
y = df["edge_dissolution"].to_numpy(float); cl = df["community_id"].to_numpy()
Xc,_ = L.design(df, CONTROLS)
v_obs = L.zscore(df["var_local_q"].to_numpy(float))
r = L.ols_cluster(np.hstack([Xc, v_obs.reshape(-1,1)]), y, cl)
obs = float(r["beta"][-1])
rng = np.random.default_rng(11)
groups = df.groupby("community_id").indices
draws = []
v_base = df["var_local_q"].to_numpy(float)
for it in range(1000):
    v_perm = v_base.copy()
    for _, idx in groups.items():
        if len(idx) > 1:
            v_perm[idx] = np.roll(v_base[idx], rng.integers(1, len(idx)))
    vz = L.zscore(v_perm)
    rr = L.ols_cluster(np.hstack([Xc, vz.reshape(-1,1)]), y, cl)
    draws.append(float(rr["beta"][-1]))
p = float(np.mean(np.abs(draws) >= abs(obs)))
prev = json.load(open(OUT/"permutation_quantile.json"))
prev.update(p_circular=p, n_a=len(draws), observed=obs)
json.dump(prev, open(OUT/"permutation_quantile.json","w"), indent=2)
print("circular perm p =", p, "obs =", obs)
