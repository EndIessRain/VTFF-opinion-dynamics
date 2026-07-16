"""Opinion-window robustness branches (2 and 6 months) under the quantile spec.
Re-runs phase1b-style label propagation + hostility mix on rolling-window
graphs, keeps the SAME monthly Leiden communities and outcomes."""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantile_inference as L
from quantile_panel_analysis import CONTROLS, OUTCOMES, run_regressions

REPO_ROOT = Path(os.environ.get("VTFF_REPO_ROOT", Path(__file__).resolve().parents[3]))
ROOT = Path(os.environ.get("VTFF_TEMPORAL_INPUT", REPO_ROOT / "outputs" / "temporal_validation"))
CHECKPOINTS = Path(os.environ.get("VTFF_TEMPORAL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = Path(os.environ.get("VTFF_TEMPORAL_OUTPUT", ROOT))

LEFT = {"politics","democrats","hillaryclinton","sandersforpresident","liberal",
        "progressive","bluepolitics","politicaldiscussion"}
RIGHT = {"the_donald","republican","conservative","trump","asktrumpsupporters",
         "libertarian","metacanada"}

ev = pickle.load(open(CHECKPOINTS/"fixed_universe_events.pkl","rb"))
ev["period"] = ev["period"].astype(str)
periods = sorted(ev["period"].unique())
pn = pickle.load(open(CHECKPOINTS/"panel_nodes.pkl","rb"))
pn["period"] = pn["period"].astype(str)
panel = pd.read_csv(ROOT/"panel.csv")

def window_opinions(window):
    """label propagation (alpha=.85, seeds pinned +-1, minmax) 0.7 + hostility 0.3."""
    out = {}
    ev_by_p = dict(tuple(ev.groupby("period")))
    for i, p in enumerate(periods):
        win = [periods[j] for j in range(max(0, i-window+1), i+1)]
        g = pd.concat([ev_by_p[w] for w in win if w in ev_by_p])
        # weighted undirected graph
        pairs = {}
        neg_out = {}
        tot_out = {}
        for s, t, sent in zip(g["SOURCE_SUBREDDIT"], g["TARGET_SUBREDDIT"], g["LINK_SENTIMENT"]):
            if s == t: continue
            e = (s, t) if s < t else (t, s)
            pairs[e] = pairs.get(e, 0) + 1
        nodes = sorted({n for e in pairs for n in e})
        idx = {n: k for k, n in enumerate(nodes)}
        n = len(nodes)
        import scipy.sparse as sp
        rows, cols, vals = [], [], []
        for (u, v), w in pairs.items():
            rows += [idx[u], idx[v]]; cols += [idx[v], idx[u]]; vals += [w, w]
        A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=float), where=deg>0)
        W = sp.diags(inv) @ A
        y = np.zeros(n); pinned = np.zeros(n, bool)
        for sname in LEFT:
            if sname in idx: y[idx[sname]] = -1; pinned[idx[sname]] = True
        for sname in RIGHT:
            if sname in idx: y[idx[sname]] = 1; pinned[idx[sname]] = True
        seed_vals = y.copy()
        for _ in range(100):
            y_new = 0.85 * (W @ y)
            y_new[pinned] = seed_vals[pinned]
            if np.abs(y_new - y).max() < 1e-6: y = y_new; break
            y = y_new
        if y.max() > y.min():
            y = 2 * (y - y.min()) / (y.max() - y.min()) - 1
        # hostility-based score
        h = np.zeros(n)
        att = {}
        for s, t, sent in zip(g["SOURCE_SUBREDDIT"], g["TARGET_SUBREDDIT"], g["LINK_SENTIMENT"]):
            if sent >= 0: continue
            for node, target, direction in ((s, t, "out"), (t, s, "in")):
                if node not in idx: continue
                d = att.setdefault(node, dict(l=0.0, r=0.0))
                if target in LEFT: d["l"] += 1
                elif target in RIGHT: d["r"] += 1
        for node, d in att.items():
            tot = d["l"] + d["r"]
            if tot > 0:
                # attacks左派 -> 右倾 (right_signal = attack_left)
                h[idx[node]] = (d["l"] - d["r"]) / tot
        comb = 0.7 * y + 0.3 * h
        for node in nodes:
            out[(p, node)] = (comb[idx[node]] + 1) / 2
    return out

for window in (2, 6):
    op = window_opinions(window)
    dfp = pn.copy()
    dfp["opinion_w"] = [op.get((p, nd), np.nan) for p, nd in zip(dfp["period"], dfp["node"])]
    dfp = dfp.dropna(subset=["opinion_w"])
    q = dfp.groupby("period")["opinion_w"].rank(method="average")
    cnt = dfp.groupby("period")["opinion_w"].transform("count")
    dfp["q"] = q / (cnt + 1.0)
    agg = dfp.groupby(["period","community_id"]).agg(
        var_local_q=("q", lambda s: float(np.var(s))),
        mean_extremity_q=("q", lambda s: float(np.mean(np.abs(s-0.5)))),
    ).reset_index().rename(columns={"period":"month"})
    merged = panel.drop(columns=[c for c in ("mean_extremity_q",) if c in panel]).merge(
        agg, on=["month","community_id"], how="inner")
    merged["var_local_q_z"] = L.zscore(merged["var_local_q"])
    merged["activity_log_change"] = merged["activity_log_change"].fillna(0.0)
    res = run_regressions(merged, f"branch_window{window}")
    print(f"window={window} rows={len(merged)}")
    print(res[res.model=='controls_plus_variance'][['outcome','coef','p']].to_string(index=False), flush=True)
