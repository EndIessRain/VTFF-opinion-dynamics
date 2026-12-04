"""Analyse the gamma_c sweep: estimate the critical field strength per condition
and look for what it depends on (initial variance V0, network structure, shape,
homophily, threshold, size).

Usage (from the repository root):
  python scripts/experiments/gamma_critical/analyze_gamma_critical.py
  python scripts/experiments/gamma_critical/analyze_gamma_critical.py --horizon 300

Outputs in outputs/gamma_critical/analysis/:
  gamma_c_table.csv        gamma50 (+ 95% bootstrap CI, width) per condition, with features
  fits.txt                 all fitted relations in plain text
  fig1_gamma_c_vs_V0.png   gamma50 vs V0 for every network (log-log)
  fig2_threshold.png       threshold block: gamma50 vs V0 and vs V0/sigma_th
  fig3_structure.png       gamma50 vs network features at fixed V0
  fig4_shape_homophily.png shape and homophily blocks
  fig5_empirical.png       empirical inputs placed on the fitted relation
  fig6_curves.png          raw fission-probability curves for a few conditions
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[3]


# ----------------------------------------------------------------------------
# gamma50 from binomial data: logistic in gamma, maximum likelihood
# ----------------------------------------------------------------------------
def fit_logistic(g: np.ndarray, k: np.ndarray, n: np.ndarray):
    """P(fission | gamma) = 1 / (1 + exp(-(gamma - g50) / w)). Returns g50, w."""
    if k.sum() == 0:
        return math.inf, math.nan  # never splits within the tested range
    if k.sum() == n.sum():
        return -math.inf, math.nan  # always splits
    p = k / n
    g50_0 = float(np.interp(0.5, *zip(*sorted(zip(p, g)))) if p.min() < .5 < p.max() else np.median(g))

    def nll(th):
        g50, lw = th
        w = math.exp(lw)
        z = np.clip((g - g50) / w, -40, 40)
        q = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
        return -np.sum(k * np.log(q) + (n - k) * np.log(1 - q))

    best = None
    for lw0 in (math.log(0.005), math.log(0.02), math.log(0.06)):
        r = minimize(nll, [g50_0, lw0], method="Nelder-Mead",
                     options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(math.exp(best.x[1]))


def gamma50_with_ci(d: pd.DataFrame, n_boot: int, rng) -> dict:
    agg = d.groupby("gamma")["fis"].agg(["sum", "count"]).reset_index()
    g, k, n = agg["gamma"].to_numpy(), agg["sum"].to_numpy(), agg["count"].to_numpy()
    g50, w = fit_logistic(g, k, n)
    out = dict(gamma50=g50, width=w, n_runs=int(n.sum()), gamma_min=g.min(), gamma_max=g.max())
    if not np.isfinite(g50):
        out.update(ci_lo=math.nan, ci_hi=math.nan, censored=("above" if g50 > 0 else "below"))
        return out
    # bootstrap: resample runs within each gamma
    boots = []
    groups = [grp["fis"].to_numpy() for _, grp in d.groupby("gamma")]
    for _ in range(n_boot):
        kb = np.array([rng.choice(x, len(x)).sum() for x in groups])
        b50, _ = fit_logistic(g, kb, n)
        if np.isfinite(b50):
            boots.append(b50)
    out.update(ci_lo=float(np.percentile(boots, 2.5)) if boots else math.nan,
               ci_hi=float(np.percentile(boots, 97.5)) if boots else math.nan, censored="")
    return out


# ----------------------------------------------------------------------------
# plain least squares with standard errors (no statsmodels dependency)
# ----------------------------------------------------------------------------
def ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> str:
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = max(len(y) - X1.shape[1], 1)
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(X1.T @ X1)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)
    lines = [f"  n={len(y)}  R2={r2:.3f}"]
    for nm, b, e in zip(["const"] + names, beta, se):
        lines.append(f"  {nm:>24s} = {b:+.4f}  (se {e:.4f}, t {b / e if e > 0 else float('nan'):+.1f})")
    return "\n".join(lines)


def power_fit(v, g):
    """g = A * v^(-alpha) on log-log. Returns A, alpha, R2."""
    x, y = np.log(v), np.log(g)
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
    return math.exp(a), -b, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO_ROOT / "outputs" / "gamma_critical"))
    ap.add_argument("--horizon", type=int, default=500,
                    help="count a run as fission only if t0 <= horizon (<= 500)")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    base = Path(a.dir)
    outd = base / "analysis"
    outd.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    runs = pd.read_csv(base / "runs.csv")
    runs = runs[runs["status"] == "ok"].copy()
    runs["fis"] = ((runs["fission"] == 1) & (runs["t0"] <= a.horizon)).astype(int)
    feats = pd.read_csv(base / "condition_features.csv").drop_duplicates("cond_id")

    rows = []
    for cid, d in runs.groupby("cond_id"):
        r = gamma50_with_ci(d, a.boot, rng)
        r["cond_id"] = cid
        # variance plateau just below gamma50 (how close sub-critical runs get to the threshold)
        if np.isfinite(r["gamma50"]):
            sub = d[(d["gamma"] < r["gamma50"]) & (d["fis"] == 0)]
            r["plateau_below_gc"] = float(sub.loc[sub["gamma"] == sub["gamma"].max(), "var_plateau"].mean()) if len(sub) else math.nan
            fis = d[(d["gamma"] >= r["gamma50"]) & (d["fis"] == 1)]
            r["t0_just_above_gc"] = float(fis.loc[fis["gamma"] == fis["gamma"].min(), "t0"].mean()) if len(fis) else math.nan
        rows.append(r)
    tab = pd.DataFrame(rows).merge(feats, on="cond_id", how="left")
    tab["V0_over_th"] = tab["V0"] / tab["sigma_th"]
    tab["gap_to_th"] = tab["sigma_th"] - tab["V0"]
    tab.to_csv(outd / "gamma_c_table.csv", index=False)

    ok = tab[np.isfinite(tab["gamma50"]) & (tab["gamma50"] > 0)].copy()
    rep = [f"gamma_c analysis (horizon = {a.horizon} steps)", "=" * 60,
           f"conditions: {len(tab)}   with a finite gamma50: {len(ok)}",
           f"censored above range: {int((tab['censored'] == 'above').sum())}   "
           f"splitting at every gamma: {int((tab['censored'] == 'below').sum())}", ""]

    # 1) V0 relation per network (block T, random placement, normal opinions)
    T = ok[ok["block"] == "T"]
    rep.append("1) gamma50 vs V0 within each network (block T): gamma50 = A * V0^(-alpha)")
    per_net = []
    for net, d in T.groupby("net"):
        if len(d) >= 3:
            A, al, r2 = power_fit(d["V0"].to_numpy(), d["gamma50"].to_numpy())
            lin = np.polyfit(d["gap_to_th"], d["gamma50"], 1)
            per_net.append(dict(net=net, A=A, alpha=al, R2_power=r2,
                                slope_vs_gap=lin[0], intercept_vs_gap=lin[1],
                                mean_degree=d["mean_degree"].iloc[0],
                                clustering=d["clustering"].iloc[0],
                                degree_cv=d["degree_cv"].iloc[0], N=d["N"].iloc[0]))
            rep.append(f"  {net:>16s}: A={A:.3f}  alpha={al:.3f}  R2={r2:.3f}   "
                       f"<k>={d['mean_degree'].iloc[0]:.1f}  C={d['clustering'].iloc[0]:.2f}  N={d['N'].iloc[0]}")
    pn = pd.DataFrame(per_net)
    pn.to_csv(outd / "per_network_V0_fits.csv", index=False)
    if len(T) >= 6:
        A, al, r2 = power_fit(T["V0"].to_numpy(), T["gamma50"].to_numpy())
        rep.append(f"  pooled: A={A:.3f} alpha={al:.3f} R2={r2:.3f}  "
                   f"(alpha = 1 would be an exact inverse proportion)")
        rep.append("")
        rep.append("2) Which network features shift gamma50 at equal V0? (block T, pooled OLS)")
        cols = ["log_V0", "log_mean_degree", "clustering", "degree_cv", "log_N"]
        X = np.column_stack([np.log(T["V0"]), np.log(T["mean_degree"]), T["clustering"],
                             T["degree_cv"], np.log(T["N"])])
        rep.append("  log(gamma50) ~ " + " + ".join(cols))
        rep.append(ols(np.log(T["gamma50"].to_numpy()), X, cols))
        X2 = np.column_stack([np.log(T["gap_to_th"]), np.log(T["mean_degree"]), T["clustering"],
                              T["degree_cv"], np.log(T["N"])])
        cols2 = ["log(sigma_th - V0)"] + cols[1:]
        rep.append("  alternative: log(gamma50) ~ " + " + ".join(cols2))
        rep.append(ols(np.log(T["gamma50"].to_numpy()), X2, cols2))
    rep.append("")

    # 3) threshold block: does gamma50 depend on V0 alone, or on V0 / sigma_th?
    S = ok[(ok["net"] == "hk_k8") & (ok["block"].isin(["S", "T"])) & (ok["init"] == "normal")
           & (ok["homophily"].fillna(0) == 0)]
    if S["sigma_th"].nunique() > 1:
        rep.append("3) Threshold block (hk_k8): compare predictors")
        for lab, x in [("V0", S["V0"]), ("V0/sigma_th", S["V0_over_th"]),
                       ("sigma_th - V0", S["gap_to_th"])]:
            A, al, r2 = power_fit(x.to_numpy(), S["gamma50"].to_numpy())
            rep.append(f"  gamma50 ~ ({lab})^({-al:+.3f})   R2={r2:.3f}")
        rep.append("")

    # 4) shape and homophily at equal V0 (hk_k8)
    ref = ok[(ok["block"] == "T") & (ok["net"] == "hk_k8")][["V0_target", "gamma50"]].rename(
        columns={"gamma50": "gamma50_normal_random"})
    for blk, key in (("D", "init"), ("H", "homophily")):
        B = ok[ok["block"] == blk]
        if len(B):
            m = B.merge(ref, on="V0_target", how="left")
            rep.append(f"4{blk}) block {blk}: gamma50 relative to normal/random placement at the same target V0")
            for _, r in m.sort_values([key, "V0_target"]).iterrows():
                rel = r["gamma50"] / r["gamma50_normal_random"] if r["gamma50_normal_random"] else math.nan
                rep.append(f"   {key}={r[key]!s:>14s}  V0={r['V0']:.4f}  gamma50={r['gamma50']:.3f}  "
                           f"ratio={rel:.3f}  op_assort={r['opinion_assortativity']:.2f}  skew={r['x_skew']:.2f}")
            rep.append("")

    # 5) empirical inputs vs the fitted structural model
    E = tab[tab["block"] == "E"]
    if len(E):
        rep.append("5) Empirical inputs (their own opinions): gamma50 and the prediction from V0 + network")
        for _, r in E.iterrows():
            pred = math.nan
            if len(T) >= 6:
                X1 = np.column_stack([np.ones(len(T)), np.log(T["V0"]), np.log(T["mean_degree"]),
                                      T["clustering"], T["degree_cv"], np.log(T["N"])])
                beta, *_ = np.linalg.lstsq(X1, np.log(T["gamma50"]), rcond=None)
                x = np.array([1, math.log(r["V0"]), math.log(r["mean_degree"]), r["clustering"],
                              r["degree_cv"], math.log(r["N"])])
                pred = float(math.exp(x @ beta))
            rep.append(f"  {r['net']:>16s}: V0={r['V0']:.4f}  gamma50={r['gamma50']:.3f} "
                       f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  predicted={pred:.3f}  "
                       f"op_assort={r['opinion_assortativity']:.2f}  mean={r['x_mean']:.2f}  "
                       f"skew={r['x_skew']:.2f}")
        rep.append("")

    txt = "\n".join(rep)
    (outd / "fits.txt").write_text(txt, encoding="utf-8")
    print(txt)

    # ------------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipped figures")
        return

    def errbar(ax, d, x, label, **kw):
        d = d.sort_values(x)
        yerr = np.vstack([d["gamma50"] - d["ci_lo"], d["ci_hi"] - d["gamma50"]]).clip(min=0)
        ax.errorbar(d[x], d["gamma50"], yerr=yerr, marker="o", ms=4, capsize=2, lw=1.2, label=label, **kw)

    if len(T):
        fig, ax = plt.subplots(figsize=(7, 5))
        for net, d in T.groupby("net"):
            errbar(ax, d, "V0", net)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("initial opinion variance $V_0$"); ax.set_ylabel(r"critical field $\gamma_{50}$")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig(outd / "fig1_gamma_c_vs_V0.png", dpi=200); plt.close(fig)

    if len(S) and S["sigma_th"].nunique() > 1:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
        for s, d in S.groupby("sigma_th"):
            errbar(axs[0], d, "V0", rf"$\sigma^2_{{th}}$={s}")
            errbar(axs[1], d, "V0_over_th", rf"$\sigma^2_{{th}}$={s}")
        axs[0].set_xlabel("$V_0$"); axs[1].set_xlabel(r"$V_0/\sigma^2_{th}$")
        for ax in axs:
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel(r"$\gamma_{50}$")
            ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig(outd / "fig2_threshold.png", dpi=200); plt.close(fig)

    if len(T):
        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        for v, d in T.groupby("V0_target"):
            if v in (0.01, 0.0225, 0.04):
                for ax, feat in zip(axs, ["mean_degree", "clustering", "degree_cv"]):
                    dd = d.sort_values(feat)
                    ax.plot(dd[feat], dd["gamma50"], "o", label=f"V0={v}")
                    for _, r in dd.iterrows():
                        ax.annotate(r["net"], (r[feat], r["gamma50"]), fontsize=5, alpha=.6)
        for ax, feat in zip(axs, ["mean degree", "clustering", "degree CV"]):
            ax.set_xlabel(feat); ax.set_ylabel(r"$\gamma_{50}$"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        axs[0].set_xscale("log")
        fig.tight_layout(); fig.savefig(outd / "fig3_structure.png", dpi=200); plt.close(fig)

    D = ok[ok["block"].isin(["D", "H"])]
    if len(D):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        errbar(ax, ok[(ok["block"] == "T") & (ok["net"] == "hk_k8")], "V0", "normal, random placement", color="k")
        for (blk, init, h), d in D.groupby(["block", "init", "homophily"]):
            errbar(ax, d, "V0", f"{init}" if blk == "D" else f"homophily {h}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$V_0$"); ax.set_ylabel(r"$\gamma_{50}$")
        ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig(outd / "fig4_shape_homophily.png", dpi=200); plt.close(fig)

    if len(E):
        fig, ax = plt.subplots(figsize=(7, 5))
        if len(T):
            for net, d in T.groupby("net"):
                ax.plot(d.sort_values("V0")["V0"], d.sort_values("V0")["gamma50"], "-", color="0.8", lw=1)
        Ef = E[np.isfinite(E["gamma50"])]
        errbar(ax, Ef, "V0", "empirical inputs", color="C3", ls="none")
        for _, r in Ef.iterrows():
            ax.annotate(r["net"], (r["V0"], r["gamma50"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$V_0$"); ax.set_ylabel(r"$\gamma_{50}$")
        ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(outd / "fig5_empirical.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    pick = [c for c in tab["cond_id"] if c.startswith("E:")][:5] or list(tab["cond_id"])[:5]
    for cid in pick:
        d = runs[runs["cond_id"] == cid].groupby("gamma")["fis"].mean()
        ax.plot(d.index, d.values, "o-", ms=3, label=cid.split("net=")[-1].split("|")[0])
    ax.set_xlabel(r"$\gamma$"); ax.set_ylabel("fission probability"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outd / "fig6_curves.png", dpi=200); plt.close(fig)
    print(f"\nfigures and tables written to {outd}")


if __name__ == "__main__":
    main()
