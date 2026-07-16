"""Quantile-spec panel regressions, CV, permutations,
lead-lag/Granger, nonlinearity, plus opinion-window and min-members branches.

Uses the fixed-universe checkpoints so that community structure (Leiden) and all
outcome/control variables are IDENTICAL to the linear-spec run; only the
opinion scale (per-period quantile transform) changes.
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

CONTROLS = ["log_community_size", "mean_internal_degree", "log_community_activity",
            "activity_log_change", "mean_extremity_q", "mean_hostility_ratio",
            "community_age"]
OUTCOMES = {"edge_dissolution": "ols", "interaction_decay": "ols",
            "cross_frac_change": "ols", "split": "logit"}


def quantile_by_period(df, value_col="opinion", period_col="period"):
    q = df.groupby(period_col)[value_col].rank(method="average")
    n = df.groupby(period_col)[value_col].transform("count")
    return q / (n + 1.0)


def build_quantile_panel():
    panel = pd.read_csv(ROOT / "panel.csv")
    nodes = pickle.load(open(CHECKPOINTS / "panel_nodes.pkl", "rb"))
    nodes = nodes.copy()
    nodes["q"] = quantile_by_period(nodes)
    agg = nodes.groupby(["period", "community_id"]).agg(
        var_local_q=("q", lambda s: float(np.var(s))),
        mean_extremity_q=("q", lambda s: float(np.mean(np.abs(s - 0.5)))),
        n_nodes_q=("q", "size"),
    ).reset_index().rename(columns={"period": "month"})
    merged = panel.merge(agg, on=["month", "community_id"], how="left")
    assert merged["var_local_q"].notna().mean() > 0.99, "merge coverage problem"
    merged["var_local_q_z"] = L.zscore(merged["var_local_q"])
    merged = merged.assign(activity_log_change=merged["activity_log_change"].fillna(0.0))
    return merged, nodes


def run_regressions(panel, out_prefix, pred="var_local_q_z"):
    rows = []
    for outcome, kind in OUTCOMES.items():
        df = panel.dropna(subset=[outcome] + CONTROLS).copy()
        y = df[outcome].to_numpy(float)
        cl = df["community_id"].to_numpy()
        Xc, _ = L.design(df, CONTROLS)
        Xf, names = L.design(df, CONTROLS + [pred])
        j = names.index(pred)
        if kind == "ols":
            r0 = L.ols_cluster(Xc, y, cl)
            r1 = L.ols_cluster(Xf, y, cl)
            rows.append(dict(outcome=outcome, model="controls_only", n=r0["n"],
                             coef=np.nan, p=np.nan, fit=r0["r2"], aic=r0["aic"], bic=r0["bic"]))
            rows.append(dict(outcome=outcome, model="controls_plus_variance", n=r1["n"],
                             coef=r1["beta"][j], p=r1["p"][j], fit=r1["r2"],
                             aic=r1["aic"], bic=r1["bic"]))
        else:
            r0 = L.logit_cluster(Xc, y, cl)
            r1 = L.logit_cluster(Xf, y, cl)
            rows.append(dict(outcome=outcome, model="controls_only", n=r0["n"],
                             coef=np.nan, p=np.nan, fit=np.nan, aic=r0["aic"], bic=r0["bic"]))
            rows.append(dict(outcome=outcome, model="controls_plus_variance", n=r1["n"],
                             coef=r1["beta"][j], p=r1["p"][j], fit=np.nan,
                             aic=r1["aic"], bic=r1["bic"]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"{out_prefix}_regressions.csv", index=False)
    return res


def expanding_cv(panel, pred="var_local_q_z", n_folds=5):
    months = sorted(panel["month"].unique())
    cut0 = 8
    folds = np.array_split(np.arange(cut0, len(months)), n_folds)
    rows = []
    for outcome in ("edge_dissolution", "split"):
        df_all = panel.dropna(subset=[outcome] + CONTROLS).copy()
        for fi, f in enumerate(folds):
            if len(f) == 0:
                continue
            train_m = set(months[: f[0]])
            test_m = set(months[f[0]: f[-1] + 1])
            tr = df_all[df_all["month"].isin(train_m)]
            te = df_all[df_all["month"].isin(test_m)]
            if len(tr) < 40 or len(te) < 5:
                rows.append(dict(outcome=outcome, fold=fi, status="skipped_small"))
                continue
            for label, cols in (("controls_only", CONTROLS),
                                ("controls_plus_variance", CONTROLS + [pred])):
                Xtr = np.hstack([np.ones((len(tr), 1)), tr[cols].to_numpy(float)])
                Xte = np.hstack([np.ones((len(te), 1)), te[cols].to_numpy(float)])
                ytr, yte = tr[outcome].to_numpy(float), te[outcome].to_numpy(float)
                if outcome == "split":
                    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                        rows.append(dict(outcome=outcome, fold=fi, model=label,
                                         status="degenerate_fold"))
                        continue
                    beta, _, _ = L.logit_fit(Xtr, ytr)
                    score = 1 / (1 + np.exp(-np.clip(Xte @ beta, -30, 30)))
                    order = np.argsort(score)
                    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
                    n1, n0 = int(yte.sum()), int((1 - yte).sum())
                    auc = (ranks[yte == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
                    rows.append(dict(outcome=outcome, fold=fi, model=label,
                                     status="ok", metric=float(auc)))
                else:
                    beta = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
                    pred_te = Xte @ beta
                    ss_res = float(((yte - pred_te) ** 2).sum())
                    ss_tot = float(((yte - ytr.mean()) ** 2).sum())
                    rows.append(dict(outcome=outcome, fold=fi, model=label, status="ok",
                                     metric=1 - ss_res / ss_tot if ss_tot > 0 else np.nan))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "cv_quantile.csv", index=False)
    return cv


def permutations(panel, nodes, n_perm=1000, seed=42):
    rng = np.random.default_rng(seed)
    df = panel.dropna(subset=["edge_dissolution"] + CONTROLS).copy()
    y = df["edge_dissolution"].to_numpy(float)
    cl = df["community_id"].to_numpy()
    Xc, _ = L.design(df, CONTROLS)

    def coef_for(var_series):
        v = L.zscore(var_series.to_numpy(float))
        X = np.hstack([Xc, v.reshape(-1, 1)])
        r = L.ols_cluster(X, y, cl)
        return float(r["beta"][-1])

    obs = coef_for(df["var_local_q"])

    # (a) circular shift of each community's var_local_q series
    wide = df.pivot_table(index="community_id", columns="month", values="var_local_q")
    coefs_a = []
    for _ in range(n_perm):
        shifted = wide.apply(lambda row: pd.Series(
            np.roll(row.to_numpy(), rng.integers(1, max(row.notna().sum(), 2))),
            index=row.index), axis=1)
        long = shifted.stack().rename("var_perm").reset_index()
        m = df.merge(long, on=["community_id", "month"], how="left")
        ok = m["var_perm"].notna()
        if ok.mean() < 0.9:
            continue
        v = L.zscore(m.loc[ok, "var_perm"].to_numpy(float))
        X = np.hstack([Xc[ok.to_numpy()], v.reshape(-1, 1)])
        r = L.ols_cluster(X, y[ok.to_numpy()], cl[ok.to_numpy()])
        coefs_a.append(float(r["beta"][-1]))

    # (b) shuffle node opinions within period, recompute community variance
    key = nodes[["period", "community_id", "q"]].copy()
    coefs_b = []
    for _ in range(n_perm):
        key["q_s"] = key.groupby("period")["q"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        agg = key.groupby(["period", "community_id"])["q_s"].var(ddof=0).rename(
            "var_perm").reset_index().rename(columns={"period": "month"})
        m = df.merge(agg, on=["month", "community_id"], how="left")
        ok = m["var_perm"].notna()
        v = L.zscore(m.loc[ok, "var_perm"].to_numpy(float))
        X = np.hstack([Xc[ok.to_numpy()], v.reshape(-1, 1)])
        r = L.ols_cluster(X, y[ok.to_numpy()], cl[ok.to_numpy()])
        coefs_b.append(float(r["beta"][-1]))

    res = dict(observed=obs,
               p_circular=float(np.mean(np.abs(coefs_a) >= abs(obs))) if coefs_a else np.nan,
               p_shuffle=float(np.mean(np.abs(coefs_b) >= abs(obs))) if coefs_b else np.nan,
               n_a=len(coefs_a), n_b=len(coefs_b))
    json.dump(res, open(OUT / "permutation_quantile.json", "w"), indent=2)
    np.savez(OUT / "permutation_draws.npz", circular=coefs_a, shuffle=coefs_b)
    return res


def network_series_and_leadlag(nodes):
    """Quantile network-level series + fragmentation series recomputed from events."""
    ev = pickle.load(open(CHECKPOINTS / "fixed_universe_events.pkl", "rb"))
    ev["period"] = ev["period"].astype(str)
    nodes = nodes.copy()
    nodes["period"] = nodes["period"].astype(str)

    # mean size-weighted local variance of quantile opinions
    lv = nodes.groupby(["period", "community_id"])["q"].agg(["var", "size"]).reset_index()
    lv["var"] = lv["var"].fillna(0.0)
    series_var = lv.groupby("period").apply(
        lambda g: np.average(g["var"], weights=g["size"]), include_groups=False)

    periods = sorted(series_var.index)
    # monthly undirected edge sets among the fixed universe
    edges_by_p = {}
    for p, g in ev.groupby("period"):
        pairs = {tuple(sorted((s, t))) for s, t in
                 zip(g["SOURCE_SUBREDDIT"], g["TARGET_SUBREDDIT"]) if s != t}
        edges_by_p[p] = pairs
    active_by_p = {p: set(g["SOURCE_SUBREDDIT"]).union(g["TARGET_SUBREDDIT"])
                   for p, g in ev.groupby("period")}
    comm = {(r.period, r.node): r.community_id for r in nodes.itertuples()}

    rows = []
    for i, p in enumerate(periods):
        row = dict(period=p, mean_local_var_q=float(series_var.loc[p]))
        E = edges_by_p.get(p, set())
        cross = sum(1 for u, v in E
                    if comm.get((p, u)) is not None and comm.get((p, v)) is not None
                    and comm[(p, u)] != comm[(p, v)])
        denom = sum(1 for u, v in E
                    if comm.get((p, u)) is not None and comm.get((p, v)) is not None)
        row["cross_comm_frac"] = cross / denom if denom else np.nan
        if i + 1 < len(periods):
            p2 = periods[i + 1]
            E2, act2 = edges_by_p.get(p2, set()), active_by_p.get(p2, set())
            elig = [e for e in E if e[0] in act2 and e[1] in act2]
            row["edge_dissolution_rate"] = (np.mean([e not in E2 for e in elig])
                                            if elig else np.nan)
        rows.append(row)
    ns = pd.DataFrame(rows)
    ns.to_csv(OUT / "network_series_quantile.csv", index=False)

    a = np.diff(ns["mean_local_var_q"].to_numpy(float))
    results = {}
    for target in ("edge_dissolution_rate", "cross_comm_frac"):
        b_raw = ns[target].to_numpy(float)
        b = np.diff(b_raw)
        ok = ~(np.isnan(a) | np.isnan(b))
        cc = L.crosscorr(a[ok], b[ok])
        g_ab = L.granger(a[ok], b[ok])
        g_ba = L.granger(b[ok], a[ok])
        results[target] = dict(crosscorr=cc, granger_var_to_frag=g_ab,
                               granger_frag_to_var=g_ba,
                               peak_lag=int(max(cc, key=lambda k: abs(cc[k]) if not np.isnan(cc[k]) else -1)))
    json.dump(results, open(OUT / "leadlag_quantile.json", "w"), indent=2, default=float)
    return ns, results


def nonlinearity(panel):
    out = {}
    for outcome in ("edge_dissolution", "split"):
        df = panel.dropna(subset=[outcome] + CONTROLS).copy()
        y = df[outcome].to_numpy(float)
        cl = df["community_id"].to_numpy()
        x = df["var_local_q"].to_numpy(float)
        Xc, _ = L.design(df, CONTROLS)
        # binned curve (deciles)
        qs = np.quantile(x, np.linspace(0, 1, 11))
        binned = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (x >= lo) & (x <= hi)
            if outcome == "split":
                k, n = int(y[m].sum()), int(m.sum())
                lo_ci, hi_ci = L.wilson(k, n)
                binned.append(dict(bin_lo=lo, bin_hi=hi, n=n, rate=k / n if n else np.nan,
                                   ci_lo=lo_ci, ci_hi=hi_ci))
            else:
                binned.append(dict(bin_lo=lo, bin_hi=hi, n=int(m.sum()),
                                   rate=float(y[m].mean()),
                                   ci_lo=float(y[m].mean() - 1.96 * y[m].std() / np.sqrt(max(m.sum(), 1))),
                                   ci_hi=float(y[m].mean() + 1.96 * y[m].std() / np.sqrt(max(m.sum(), 1)))))
        pd.DataFrame(binned).to_csv(OUT / f"binned_{outcome}_quantile.csv", index=False)
        # linear vs spline vs threshold (OLS/LPM scale for comparability)
        X_lin = np.hstack([Xc, x.reshape(-1, 1)])
        r_lin = L.ols_cluster(X_lin, y, cl)
        B = L.bspline_basis(x, df=4)
        r_spl = L.ols_cluster(np.hstack([Xc, B]), y, cl)
        thr = L.threshold_test_bootstrap(x, y, Xc, cl, n_boot=200)
        ci_lo, ci_hi, _ = L.threshold_ci_bootstrap(x, y, Xc, cl, n_boot=300)
        out[outcome] = dict(aic_linear=r_lin["aic"], aic_spline=r_spl["aic"],
                            aic_threshold=thr["fit_thr"]["aic"],
                            bic_linear=r_lin["bic"], bic_spline=r_spl["bic"],
                            bic_threshold=thr["fit_thr"]["bic"],
                            c_hat=thr["c_hat"], davies_boot_p=thr["p_boot"],
                            c_ci=[ci_lo, ci_hi])
    json.dump(out, open(OUT / "nonlinear_quantile.json", "w"), indent=2, default=float)
    return out


def main():
    panel, nodes = build_quantile_panel()
    panel.to_csv(OUT / "panel_quantile.csv", index=False)
    print("panel rows:", len(panel), flush=True)
    reg = run_regressions(panel, "main_quantile")
    print(reg.to_string(index=False), flush=True)
    cv = expanding_cv(panel)
    print("cv done", flush=True)
    ns, ll = network_series_and_leadlag(nodes)
    print("leadlag done", flush=True)
    nl = nonlinearity(panel)
    print("nonlinearity done", flush=True)
    perm = permutations(panel, nodes, n_perm=1000)
    print("permutations:", perm, flush=True)

    # branches: min members 20 (cheap filter)
    b1 = run_regressions(panel[panel["community_size"] >= 20], "branch_min20")
    print("min20 branch done", flush=True)


if __name__ == "__main__":
    main()
