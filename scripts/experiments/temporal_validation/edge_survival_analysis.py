"""Edge-level survival analysis for the temporal validation.

Unit: (undirected edge active in month t) -> does it survive to t+1?
Predictor: |q_i - q_j| (per-period quantile opinions). The direct micro test
of the VTFF mechanism: discordant ties should dissolve at higher rates.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantile_inference as L  # noqa: E402

REPO_ROOT = Path(os.environ.get("VTFF_REPO_ROOT", Path(__file__).resolve().parents[3]))
ROOT = Path(os.environ.get("VTFF_TEMPORAL_INPUT", REPO_ROOT / "outputs" / "temporal_validation"))
CHECKPOINTS = Path(os.environ.get("VTFF_TEMPORAL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = Path(os.environ.get("VTFF_TEMPORAL_OUTPUT", ROOT))
OUT.mkdir(parents=True, exist_ok=True)


def build_edge_panel():
    ev = pickle.load(open(CHECKPOINTS / "fixed_universe_events.pkl", "rb"))
    ev["period"] = ev["period"].astype(str)
    nodes = pickle.load(open(CHECKPOINTS / "panel_nodes.pkl", "rb"))
    nodes = nodes.copy()
    nodes["period"] = nodes["period"].astype(str)
    q = nodes.groupby("period")["opinion"].rank(method="average")
    n = nodes.groupby("period")["opinion"].transform("count")
    nodes["q"] = q / (n + 1.0)
    qmap = {(r.period, r.node): r.q for r in nodes.itertuples()}
    cmap = {(r.period, r.node): r.community_id for r in nodes.itertuples()}

    periods = sorted(ev["period"].unique())
    # per-period aggregates
    per = {}
    for p, g in ev.groupby("period"):
        w = {}
        for s, t in zip(g["SOURCE_SUBREDDIT"], g["TARGET_SUBREDDIT"]):
            if s == t:
                continue
            e = (s, t) if s < t else (t, s)
            w[e] = w.get(e, 0) + 1
        act = pd.concat([g["SOURCE_SUBREDDIT"], g["TARGET_SUBREDDIT"]]).value_counts()
        deg = {}
        for (u, v) in w:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        per[p] = dict(w=w, act=act, deg=deg)

    rows = []
    new_edge_gaps, dissolved_gaps, survived_gaps = [], [], []
    for i in range(len(periods) - 1):
        p, p2 = periods[i], periods[i + 1]
        E, E2 = per[p]["w"], per[p2]["w"]
        act2 = per[p2]["act"]
        for (u, v), w in E.items():
            qu, qv = qmap.get((p, u)), qmap.get((p, v))
            if qu is None or qv is None:
                continue
            if u not in act2.index or v not in act2.index:
                continue  # eligibility: both endpoints still active at t+1
            gap = abs(qu - qv)
            dissolved = (u, v) not in E2
            cu, cv = cmap.get((p, u)), cmap.get((p, v))
            rows.append(dict(
                month=p, u=u, v=v, dissolved=int(dissolved), abs_dq=gap,
                log_w=np.log1p(w),
                log_deg_u=np.log1p(per[p]["deg"].get(u, 0)),
                log_deg_v=np.log1p(per[p]["deg"].get(v, 0)),
                log_act_u=np.log1p(per[p]["act"].get(u, 0)),
                log_act_v=np.log1p(per[p]["act"].get(v, 0)),
                same_comm=int(cu == cv) if (cu is not None and cv is not None) else 0,
            ))
            (dissolved_gaps if dissolved else survived_gaps).append(gap)
        # placebo: newly formed edges at t+1
        for (u, v) in E2:
            if (u, v) in E:
                continue
            qu, qv = qmap.get((p2, u)), qmap.get((p2, v))
            if qu is not None and qv is not None:
                new_edge_gaps.append(abs(qu - qv))
    df = pd.DataFrame(rows)
    placebo = dict(
        mean_abs_dq_new_edges=float(np.mean(new_edge_gaps)),
        mean_abs_dq_dissolved=float(np.mean(dissolved_gaps)),
        mean_abs_dq_survived=float(np.mean(survived_gaps)),
        n_new=len(new_edge_gaps), n_dissolved=len(dissolved_gaps),
        n_survived=len(survived_gaps))
    return df, placebo


CTRL = ["log_w", "log_deg_u", "log_deg_v", "log_act_u", "log_act_v"]


def fit_edge_models(df):
    df = df.copy()
    df["edge_id"] = df["u"] + "|" + df["v"]
    df["abs_dq_z"] = L.zscore(df["abs_dq"])
    y = df["dissolved"].to_numpy(float)
    results = {}
    for label, cols in (("controls_only", CTRL),
                        ("controls_plus_dq", CTRL + ["abs_dq_z"]),
                        ("controls_dq_samecomm", CTRL + ["same_comm", "abs_dq_z"])):
        X, names = L.design(df, cols, periods_col="month")
        r_edge = L.logit_cluster(X, y, df["edge_id"].to_numpy())
        row = dict(model=label, n=r_edge["n"], aic=r_edge["aic"], bic=r_edge["bic"])
        if "abs_dq_z" in cols:
            j = names.index("abs_dq_z")
            r_month = L.logit_cluster(X, y, df["month"].to_numpy())
            row.update(coef_dq=float(r_edge["beta"][j]),
                       p_cluster_edge=float(r_edge["p"][j]),
                       p_cluster_month=float(r_month["p"][j]))
        if "same_comm" in cols:
            js = names.index("same_comm")
            row.update(coef_same_comm=float(r_edge["beta"][js]),
                       p_same_comm=float(r_edge["p"][js]))
        results[label] = row
    return pd.DataFrame(results.values()), df


def binned_curve(df):
    x = df["abs_dq"].to_numpy(float)
    y = df["dissolved"].to_numpy(float)
    qs = np.quantile(x, np.linspace(0, 1, 11))
    rows = []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (x >= lo) & (x <= hi)
        k, n = int(y[m].sum()), int(m.sum())
        lo_ci, hi_ci = L.wilson(k, n)
        rows.append(dict(bin_lo=float(lo), bin_hi=float(hi), n=n,
                         rate=k / n if n else np.nan, ci_lo=lo_ci, ci_hi=hi_ci,
                         mid=float((lo + hi) / 2)))
    b = pd.DataFrame(rows)
    b.to_csv(OUT / "edge_binned_dissolution.csv", index=False)
    return b


def permutation_edge(df, n_perm=200, seed=7):
    rng = np.random.default_rng(seed)
    y = df["dissolved"].to_numpy(float)
    X_base, names = L.design(df, CTRL + ["abs_dq_z"], periods_col="month")
    j = names.index("abs_dq_z")
    beta_obs, _, _ = L.logit_fit(X_base, y)
    obs = float(beta_obs[j])
    # shuffle node opinions within period, recompute |dq|
    nodes = pickle.load(open(CHECKPOINTS / "panel_nodes.pkl", "rb"))
    nodes["period"] = nodes["period"].astype(str)
    qq = nodes.groupby("period")["opinion"].rank(method="average")
    nn = nodes.groupby("period")["opinion"].transform("count")
    nodes["q"] = qq / (nn + 1.0)
    draws = []
    for it in range(n_perm):
        nodes["q_s"] = nodes.groupby("period")["q"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        qmap = {(r.period, r.node): r.q_s for r in nodes.itertuples()}
        dq = np.array([abs(qmap[(m, u)] - qmap[(m, v)])
                       for m, u, v in zip(df["month"], df["u"], df["v"])])
        Xp = X_base.copy()
        Xp[:, j] = L.zscore(dq)
        bp, _, _ = L.logit_fit(Xp, y, max_iter=50)
        draws.append(float(bp[j]))
        if (it + 1) % 50 == 0:
            print(f"[edge-perm] {it+1}/{n_perm}", flush=True)
    p = float(np.mean(np.abs(draws) >= abs(obs)))
    json.dump(dict(observed=obs, p_perm=p, n=len(draws)),
              open(OUT / "edge_permutation.json", "w"), indent=2)
    np.save(OUT / "edge_perm_draws.npy", np.asarray(draws))
    return obs, p


def main():
    df, placebo = build_edge_panel()
    print("edge-month rows:", len(df), "dissolution rate:",
          round(df['dissolved'].mean(), 4), flush=True)
    json.dump(placebo, open(OUT / "edge_placebo_homophily.json", "w"), indent=2)
    df.to_csv(OUT / "edge_panel.csv.gz", index=False, compression="gzip")
    res, df = fit_edge_models(df)
    res.to_csv(OUT / "edge_level_survival.csv", index=False)
    print(res.to_string(index=False), flush=True)
    binned_curve(df)
    print("binned done", flush=True)
    obs, p = permutation_edge(df)
    print("edge permutation:", obs, p, flush=True)


if __name__ == "__main__":
    main()
