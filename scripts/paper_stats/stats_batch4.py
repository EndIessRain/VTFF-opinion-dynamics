# -*- coding: utf-8 -*-
"""Statistics for Supplementary Notes 9 and 10 (batch 4), computed from repository files.

Note 9 (critical field strength)
  - bootstrap confidence intervals of the parameters of Relations A and B: in each
    replicate, runs are resampled with replacement within each gamma of each
    condition, gamma50 is re-estimated by the same logistic maximum-likelihood fit
    as in the repository, and both relations are refitted (percentile intervals);
  - checks of Relation A: separate fits per network, F test of a common s, fit
    without the Watts-Strogatz network, relative errors and residuals by V0,
    observation windows of 300 and 400 steps, leave-one-network-out prediction;
  - checks of Relation B: separate fits per threshold, leave-one-threshold-out
    prediction, observation windows of 300 and 400 steps;
  - mean degree: gamma50 of Holme-Kim networks and the comparison of
    p_media * gamma50 with the earlier sweep (p_media = 0.3);
  - run counts of the blocks used in the Note.
Note 10 (descriptive fits of the variance trajectories)
  - refit of the six trajectories with the model of the figure script; first-fission
    time from the recorded fission history; standard errors of the fitted midpoint.

Run from the repository root:  python scripts/paper_stats/stats_batch4.py [--boot 1000] [--workers 24]
Output: results/paper_stats/stats_batch4.txt, results/paper_stats/relation_bootstrap.csv,
        results/paper_stats/relation_checks.csv, results/paper_stats/variance_fits.csv
"""
import argparse
import glob
import math
import os
import sys
from ast import literal_eval
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "results", "paper_stats")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "scripts", "experiments", "gamma_critical"))
from analyze_gamma_critical import fit_logistic  # noqa: E402

GC = os.path.join(REPO, "results", "validation", "gamma_critical")
RUNS = os.path.join(GC, "runs.csv")
TABLE = os.path.join(GC, "analysis", "gamma_c_table.csv")
REL = os.path.join(GC, "analysis", "relation_fits.csv")
OLD = os.path.join(REPO, "results", "summary", "phase_diagram_results.csv")
FIT_DIR = os.path.join(REPO, "results", "legacy", "fig4_scaling")
NET_ORDER = ["hk_k4", "hk_k8", "hk_k16", "hk_k32", "er_k8", "ws_k8", "polblogs"]
lines = []


def say(s=""):
    lines.append(s)
    print(s)


def r_squared(y, pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


# ---------------------------------------------------------------------------
# Relations (same model functions and starting values as fit_relations.py)
# ---------------------------------------------------------------------------
def fit_a(T, nets=None):
    nets = nets or [n for n in NET_ORDER if n in set(T.net)]
    T = T[T.net.isin(nets)]
    idx = T.net.map({n: i for i, n in enumerate(nets)}).to_numpy()

    def model(X, *p):
        i, v = X
        return np.asarray(p[:-1])[i.astype(int)] * (1 - p[-1] * v)

    X = (idx, T.V0.to_numpy())
    p, _ = curve_fit(model, X, T.gamma50.to_numpy(), p0=[0.15] * len(nets) + [6.0], maxfev=20000)
    pred = model(X, *p)
    return dict(s=p[-1], g0=dict(zip(nets, p[:-1])), pred=pred, y=T.gamma50.to_numpy(),
                rss=float(np.sum((T.gamma50.to_numpy() - pred) ** 2)),
                r2=r_squared(T.gamma50.to_numpy(), pred), n=len(T))


def fit_a_single(d):
    f = lambda v, g0, s: g0 * (1 - s * v)  # noqa: E731
    q, c = curve_fit(f, d.V0.to_numpy(), d.gamma50.to_numpy(), p0=[0.15, 6.0], maxfev=20000)
    pred = f(d.V0.to_numpy(), *q)
    return q, np.sqrt(np.diag(c)), float(np.sum((d.gamma50.to_numpy() - pred) ** 2))


def fit_b(B):
    def model(X, c, b, s):
        v, th = X
        return c * th ** b * (1 - s * v)

    X = (B.V0.to_numpy(), B.sigma_th.to_numpy())
    p, _ = curve_fit(model, X, B.gamma50.to_numpy(), p0=[0.3, 0.25, 6.0], maxfev=20000)
    pred = model(X, *p)
    return dict(c=p[0], b=p[1], s=p[2], pred=pred, r2=r_squared(B.gamma50.to_numpy(), pred), model=model)


def select(tab):
    T = tab[(tab.block == "T") & tab.net.isin(NET_ORDER)].copy()
    B = tab[(tab.net == "hk_k8") & (tab.homophily == 0) & tab.block.isin(["S", "T"])].copy()
    return T, B


# ---------------------------------------------------------------------------
# gamma50 of every condition from the runs, for a given observation window
# ---------------------------------------------------------------------------
def gamma50_table(runs, tab, horizon):
    r = runs.copy()
    r["fis"] = ((r.fission == 1) & (r.t0 <= horizon)).astype(int)
    out = []
    for cid, d in r.groupby("cond_id"):
        a = d.groupby("gamma").fis.agg(["sum", "count"]).reset_index()
        g50, w = fit_logistic(a.gamma.to_numpy(), a["sum"].to_numpy(), a["count"].to_numpy())
        out.append((cid, g50, w))
    g = pd.DataFrame(out, columns=["cond_id", "gamma50", "width"])
    keep = ["cond_id", "block", "net", "V0", "V0_target", "sigma_th", "homophily", "mean_degree"]
    return g.merge(tab[keep], on="cond_id")


# ---------------------------------------------------------------------------
# bootstrap: one worker per condition
# ---------------------------------------------------------------------------
def boot_condition(args):
    cid, gam, groups, n_boot, seed = args
    rng = np.random.default_rng(seed)
    n = np.array([len(x) for x in groups])
    res = np.empty(n_boot)
    for b in range(n_boot):
        kb = np.array([rng.choice(x, len(x)).sum() for x in groups])
        res[b] = fit_logistic(gam, kb, n)[0]
    return cid, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()

    tab = pd.read_csv(TABLE)
    runs = pd.read_csv(RUNS)
    runs = runs[runs.status == "ok"].copy()
    T, B = select(tab)

    # ---------------- run counts ----------------
    say("Run counts (status ok)")
    for blk in ["E", "T", "S", "H"]:
        d = runs[runs.block == blk]
        say(f"  block {blk}: {d.cond_id.nunique()} conditions, {len(d)} runs")
    used = runs[runs.block.isin(["E", "T", "S"])]
    say(f"  blocks E, T, S together: {used.cond_id.nunique()} conditions, {len(used)} runs; "
        f"runs per condition {used.groupby('cond_id').size().min()}-{used.groupby('cond_id').size().max()}")
    say(f"  T block widths {T.width.min():.4f}-{T.width.max():.4f}; S block widths "
        f"{tab[tab.block == 'S'].width.min():.4f}-{tab[tab.block == 'S'].width.max():.4f}")
    say(f"  V0 range in T: {T.V0.min():.4f}-{T.V0.max():.4f}; in B: {B.V0.min():.4f}-{B.V0.max():.4f}")
    say()

    # ---------------- point estimates of the relations ----------------
    A = fit_a(T)
    Bf = fit_b(B)
    rel_err = np.abs(A["pred"] - A["y"]) / A["y"]
    worst = T.iloc[int(np.argmax(rel_err))]
    say(f"Relation A (n = {A['n']}): s = {A['s']:.3f}, R2 = {A['r2']:.4f}; relative error median "
        f"{np.median(rel_err) * 100:.1f}%, max {rel_err.max() * 100:.1f}% ({worst.net}, V0 = {worst.V0:.4f})")
    say("  gamma0: " + ", ".join(f"{k} {v:.3f}" for k, v in A["g0"].items()))
    resid = (A["y"] - A["pred"]) / A["pred"]
    by_v = pd.Series(resid).groupby(T.V0_target.to_numpy()).mean()
    say("  mean relative residual by V0 target: " + ", ".join(f"{k:g}: {v * 100:+.2f}%" for k, v in by_v.items()))
    rel_err_b = np.abs(Bf["pred"] - B.gamma50.to_numpy()) / B.gamma50.to_numpy()
    say(f"Relation B (n = {len(B)}): c = {Bf['c']:.3f}, b = {Bf['b']:.3f}, s = {Bf['s']:.3f}, R2 = {Bf['r2']:.4f}; "
        f"relative error median {np.median(rel_err_b) * 100:.1f}%, max {rel_err_b.max() * 100:.1f}%")
    say(f"  gamma50 ratio for sigma_th 0.11 vs 0.05 implied by b: {(0.11 / 0.05) ** Bf['b']:.3f}")
    say()

    # ---------------- bootstrap ----------------
    conds = list(T.cond_id) + [c for c in B.cond_id if c not in set(T.cond_id)]
    jobs = []
    for i, cid in enumerate(conds):
        d = runs[runs.cond_id == cid]
        gam = np.array(sorted(d.gamma.unique()))
        groups = [d[d.gamma == g].fission.to_numpy() for g in gam]
        jobs.append((cid, gam, groups, a.boot, [20261009, i]))
    with ProcessPoolExecutor(a.workers) as ex:
        boot = dict(ex.map(boot_condition, jobs))
    rows = []
    n_fail = 0
    for b in range(a.boot):
        Tb, Bb = T.copy(), B.copy()
        Tb["gamma50"] = [boot[c][b] for c in Tb.cond_id]
        Bb["gamma50"] = [boot[c][b] for c in Bb.cond_id]
        if not (np.isfinite(Tb.gamma50).all() and np.isfinite(Bb.gamma50).all()):
            n_fail += 1
            continue
        ra, rb = fit_a(Tb), fit_b(Bb)
        rows.append(dict(rep=b, A_s=ra["s"], B_c=rb["c"], B_b=rb["b"], B_s=rb["s"]))
    bt = pd.DataFrame(rows)
    bt.to_csv(os.path.join(OUT, "relation_bootstrap.csv"), index=False)
    say(f"Bootstrap of the relations: {a.boot} replicates, {len(bt)} usable ({n_fail} with a non-finite gamma50); "
        f"runs resampled within each gamma of each of {len(conds)} conditions; percentile 95% intervals")
    for col, est in [("A_s", A["s"]), ("B_c", Bf["c"]), ("B_b", Bf["b"]), ("B_s", Bf["s"])]:
        lo, hi = np.percentile(bt[col], [2.5, 97.5])
        say(f"  {col}: estimate {est:.3f}, 95% CI {lo:.3f}-{hi:.3f}, bootstrap s.d. {bt[col].std(ddof=1):.3f}")
    say()

    # ---------------- checks of Relation A ----------------
    rel = pd.read_csv(REL)
    per = rel[rel.quantity == "A_s_per_network"].set_index("network")
    say("Relation A, s fitted separately for each network (repository relation_fits.csv):")
    say("  " + ", ".join(f"{n} {per.loc[n, 'value']:.2f} (R2 {per.loc[n, 'r2']:.3f})" for n in NET_ORDER))
    rss_full = sum(fit_a_single(T[T.net == n])[2] for n in NET_ORDER)
    df1, df2 = len(NET_ORDER) - 1, len(T) - 2 * len(NET_ORDER)
    F = ((A["rss"] - rss_full) / df1) / (rss_full / df2)
    say(f"  F test of a common s against separate s: F({df1}, {df2}) = {F:.2f}, p = {stats.f.sf(F, df1, df2):.2e}")
    A6 = fit_a(T, [n for n in NET_ORDER if n != "ws_k8"])
    say(f"  without ws_k8: s = {A6['s']:.3f}, R2 = {A6['r2']:.4f}")
    say("  leave one network out (s from the other six; gamma0 of the held-out network from its point at "
        "V0 target 0.0225; prediction of its other six points):")
    loo = []
    for n in NET_ORDER:
        s6 = fit_a(T, [m for m in NET_ORDER if m != n])["s"]
        d = T[T.net == n].sort_values("V0_target")
        ref = d[np.isclose(d.V0_target, 0.0225)].iloc[0]
        g0 = ref.gamma50 / (1 - s6 * ref.V0)
        rest = d[~np.isclose(d.V0_target, 0.0225)]
        err = np.abs(g0 * (1 - s6 * rest.V0) - rest.gamma50) / rest.gamma50
        loo.append((n, s6, err.mean(), err.max()))
        say(f"    {n}: s = {s6:.2f}, mean error {err.mean() * 100:.1f}%, max {err.max() * 100:.1f}%")
    loo = pd.DataFrame(loo, columns=["net", "s", "mean_err", "max_err"])
    say(f"    range: s {loo.s.min():.2f}-{loo.s.max():.2f}; mean error {loo.mean_err.min() * 100:.1f}%-"
        f"{loo.mean_err.max() * 100:.1f}%; largest single error {loo.max_err.max() * 100:.1f}%")
    say()

    # ---------------- checks of Relation B ----------------
    say("Relation B, separate fit gamma50 = c_th * (1 - s V0) for each threshold:")
    for th, d in B.groupby("sigma_th"):
        q, se, _ = fit_a_single(d)
        say(f"  sigma_th {th:g}: s = {q[1]:.2f} (n = {len(d)})")
    say("  leave one threshold out (fit on the other three, predict the held-out threshold):")
    for th in sorted(B.sigma_th.unique()):
        fit = fit_b(B[B.sigma_th != th])
        d = B[B.sigma_th == th]
        pred = fit["model"]((d.V0.to_numpy(), d.sigma_th.to_numpy()), fit["c"], fit["b"], fit["s"])
        err = np.abs(pred - d.gamma50.to_numpy()) / d.gamma50.to_numpy()
        say(f"    sigma_th {th:g}: b = {fit['b']:.3f}, s = {fit['s']:.2f}, mean error {err.mean() * 100:.1f}%, "
            f"max {err.max() * 100:.1f}%")
    say()

    # ---------------- observation windows ----------------
    say("Observation window (fission counted only if t0 <= horizon; point estimates):")
    checks = [dict(check="window 500", A_s=A["s"], A_r2=A["r2"], B_b=Bf["b"], B_s=Bf["s"], B_r2=Bf["r2"])]
    for h in (300, 400):
        g = gamma50_table(runs[runs.block.isin(["T", "S"])], tab, h)
        Th, Bh = select(g)
        ah, bh = fit_a(Th), fit_b(Bh)
        chg = (Th.set_index("cond_id").gamma50 / T.set_index("cond_id").gamma50 - 1).abs()
        chg_net = chg.groupby(T.set_index("cond_id").net).max()
        say(f"  {h} steps: A s = {ah['s']:.3f} (R2 {ah['r2']:.4f}); B b = {bh['b']:.3f}, s = {bh['s']:.3f} "
            f"(R2 {bh['r2']:.4f}); largest change of gamma50 vs 500 steps by network: "
            + ", ".join(f"{k} {v * 100:.1f}%" for k, v in chg_net.items()))
        checks.append(dict(check=f"window {h}", A_s=ah["s"], A_r2=ah["r2"], B_b=bh["b"], B_s=bh["s"], B_r2=bh["r2"]))
    checks.append(dict(check="without ws_k8", A_s=A6["s"], A_r2=A6["r2"]))
    pd.DataFrame(checks).to_csv(os.path.join(OUT, "relation_checks.csv"), index=False)
    say()

    # ---------------- mean degree ----------------
    hk = T[T.net.str.startswith("hk_k")].pivot_table(index="V0_target", columns="net", values="gamma50")
    say("Mean degree (Holme-Kim), gamma50 by V0 target:")
    for v, r in hk.iterrows():
        say(f"  V0 {v:g}: k4 {r.hk_k4:.3f}, k8 {r.hk_k8:.3f}, k16 {r.hk_k16:.3f}, k32 {r.hk_k32:.3f}; "
            f"k32/k4 = {r.hk_k32 / r.hk_k4:.2f}")
    old = pd.read_csv(OLD)
    say("Earlier sweep (p_media 0.3, sigma_th 0.07; logistic ML gamma50 over all runs per m):")
    old_g = {}
    for m, g in old.groupby("m"):
        agg = g.groupby("gamma").fission_occurred.agg(["sum", "count"]).reset_index()
        g50 = fit_logistic(agg.gamma.to_numpy(), agg["sum"].to_numpy(), agg["count"].to_numpy())[0]
        old_g[int(round(g.avg_degree.mean()))] = g50
        say(f"  m = {m}: mean degree {g.avg_degree.mean():.1f}, {len(g)} runs, {g.seed.nunique()} seeds, "
            f"gamma {g.gamma.min():.2f}-{g.gamma.max():.2f}, gamma50 {g50:.3f}")
    say("  p_media * gamma50, new sweep (V0 target 0.0225) vs earlier sweep:")
    new = T[T.net.str.startswith("hk_k") & np.isclose(T.V0_target, 0.0225)].sort_values("mean_degree")
    for _, r in new.iterrows():
        k = int(round(r.mean_degree))
        o = old_g[k]
        say(f"    <k> {k}: new 0.4 x {r.gamma50:.3f} = {0.4 * r.gamma50:.4f}; earlier 0.3 x {o:.3f} = {0.3 * o:.4f}; "
            f"difference {(0.3 * o / (0.4 * r.gamma50) - 1) * 100:+.1f}%")
    say()

    # ---------------- Note 10: variance fits ----------------
    def vmodel(t, A_, lam, K, r, tau, C):
        return A_ * np.exp(-lam * t) + K / (1.0 + np.exp(-r * (t - tau))) + C

    say("Descriptive fits of the six trajectories (model and bounds of fig_si_legacy.py):")
    vrows = []
    lo_b, hi_b = [0, 0, 0, 0.001, 0, -0.1], [1, 1, 1, 1.0, 500, 0.5]
    names = ["A", "lambda", "K", "r", "tau", "C"]
    for f in sorted(glob.glob(os.path.join(FIT_DIR, "Result_Gamma*.csv"))):
        gam = float(os.path.basename(f).split("Gamma")[1].split("_")[0])
        d = pd.read_csv(f, usecols=["step", "global_variance", "n_communities", "fission_history"])
        t, v = d.step.to_numpy(float), d.global_variance.to_numpy(float)
        p0 = [v.min(), 0.02, v.max() - v.min(), 0.05, t[np.argmax(np.gradient(v))], 0.0]
        p, cov = curve_fit(vmodel, t, v, p0=p0, bounds=(lo_b, hi_b), maxfev=10000)
        se = np.sqrt(np.diag(cov))
        r2 = r_squared(v, vmodel(t, *p))
        hist = literal_eval(d.fission_history.iloc[-1])
        t0 = hist[0][0] if hist else math.nan
        at_bound = [nm for nm, x, lo, hi in zip(names, p, lo_b, hi_b) if np.isclose(x, lo) or np.isclose(x, hi)]
        vrows.append(dict(gamma=gam, t0=t0, tau=p[4], tau_se=se[4], r=p[3], r_se=se[3], K=p[2], K_se=se[2],
                          r2=r2, v_initial=v[0], v_min=v.min(), v_final=v[-1],
                          comps_final=int(d.n_communities.iloc[-1]), n_steps=len(d), at_bound=";".join(at_bound)))
        say(f"  gamma {gam:.2f}: t0 {t0}, tau {p[4]:.1f} (s.e. {se[4]:.1f}), r {p[3]:.4f} (s.e. {se[3]:.4f}), "
            f"K {p[2]:.3f} (s.e. {se[2]:.3f}), R2 {r2:.4f}; variance initial {v[0]:.4f}, min {v.min():.4f}, "
            f"final {v[-1]:.4f}; components {int(d.n_communities.iloc[-1])}; parameters at a bound: "
            f"{', '.join(at_bound) or 'none'}")
    pd.DataFrame(vrows).to_csv(os.path.join(OUT, "variance_fits.csv"), index=False)

    open(os.path.join(OUT, "stats_batch4.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
