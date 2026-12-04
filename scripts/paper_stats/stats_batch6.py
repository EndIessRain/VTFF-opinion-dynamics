# -*- coding: utf-8 -*-
"""Statistics for Supplementary Note 12 (longitudinal Reddit panel), batch 6.

Reads the repository files of the temporal validation (results/validation/temporal)
and recomputes, with the repository's own estimation code (quantile_inference.py):
  - the community-level regressions with 95% CIs (must reproduce the repository
    coefficients and p values);
  - panel descriptives (months, communities per month, sizes, tracks);
  - the five expanding-window folds;
  - a summary of the robustness branches, the network-level lead-lag tests,
    the nonlinear models and the edge-level models.

Run from the repository root:  python scripts/paper_stats/stats_batch6.py
Output: results/paper_stats/stats_batch6.txt, results/paper_stats/panel_regressions.csv,
        results/paper_stats/panel_robustness.csv
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TV = os.path.join(REPO, "results", "validation", "temporal")
sys.path.insert(0, os.path.join(REPO, "scripts", "experiments", "temporal_validation"))
import quantile_inference as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "results", "paper_stats")
os.makedirs(OUT, exist_ok=True)
if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
CONTROLS = ["log_community_size", "mean_internal_degree", "log_community_activity",
            "activity_log_change", "mean_extremity_q", "mean_hostility_ratio", "community_age"]
OUTCOMES = {"edge_dissolution": "ols", "interaction_decay": "ols", "cross_frac_change": "ols", "split": "logit"}
lines = []


def say(s=""):
    lines.append(s)
    print(s)


def main():
    panel = pd.read_csv(os.path.join(TV, "panel_quantile.csv"))
    panel = panel.assign(activity_log_change=panel["activity_log_change"].fillna(0.0))
    ref = pd.read_csv(os.path.join(TV, "main_quantile_regressions.csv"))

    # ---------------- descriptives ----------------
    per_month = panel.groupby("month").size()
    tracks = panel.community_id.value_counts()
    say(f"Panel: {len(panel)} community-months; months {panel.month.min()} to {panel.month.max()} "
        f"({panel.month.nunique()} months); communities per month {per_month.min()}-{per_month.max()} "
        f"(median {per_month.median():.0f})")
    say(f"  community size: median {panel.community_size.median():.0f}, IQR {panel.community_size.quantile(.25):.0f}-"
        f"{panel.community_size.quantile(.75):.0f}, range {panel.community_size.min()}-{panel.community_size.max()}")
    say(f"  tracks (clusters): {len(tracks)}; observed in one month {int((tracks == 1).sum())}, in two or more "
        f"{int((tracks >= 2).sum())}, longest {tracks.max()} months")
    say(f"  edge removal rate: mean {panel.edge_dissolution.mean():.3f}, s.d. {panel.edge_dissolution.std(ddof=1):.3f}; "
        f"splits {int(panel.split.sum())} of {len(panel)}")
    say(f"  community opinion variance (quantile scale): median {panel.var_local_q.median():.4f}, "
        f"range {panel.var_local_q.min():.4f}-{panel.var_local_q.max():.4f}")
    say()

    # ---------------- main regressions with CIs ----------------
    rows = []
    z = stats.norm.ppf(0.975)
    for outcome, kind in OUTCOMES.items():
        df = panel.dropna(subset=[outcome] + CONTROLS).copy()
        y = df[outcome].to_numpy(float)
        cl = df["community_id"].to_numpy()
        X, names = L.design(df, CONTROLS + ["var_local_q_z"])
        j = names.index("var_local_q_z")
        r = L.ols_cluster(X, y, cl) if kind == "ols" else L.logit_cluster(X, y, cl)
        b, se, p = float(r["beta"][j]), float(r["se"][j]), float(r["p"][j])
        want = ref[(ref.outcome == outcome) & (ref.model == "controls_plus_variance")].iloc[0]
        base = ref[(ref.outcome == outcome) & (ref.model == "controls_only")].iloc[0]
        ok = np.isclose(b, want["coef"]) and np.isclose(p, want["p"], rtol=1e-3)
        rows.append(dict(outcome=outcome, model=kind, n=r["n"], clusters=r["n_clusters"], beta=b,
                         ci_lo=b - z * se, ci_hi=b + z * se, p=p, fit_controls=base["fit"],
                         fit_full=want["fit"], aic_controls=base["aic"], aic_full=want["aic"],
                         bic_controls=base["bic"], bic_full=want["bic"], reproduces=ok))
        say(f"{outcome}: beta {b:.4f} (95% CI {b - z * se:.4f} to {b + z * se:.4f}), p {p:.2e}, n {r['n']}, "
            f"clusters {r['n_clusters']}; fit {base['fit']:.3f} -> {want['fit']:.3f}; BIC {base['bic']:.1f} -> "
            f"{want['bic']:.1f}; reproduces repository: {ok}")
    reg = pd.DataFrame(rows)
    reg.to_csv(os.path.join(OUT, "panel_regressions.csv"), index=False)
    say(f"  edge removal: odds-free scale; one s.d. of variance = {100 * reg.beta[0]:.1f} percentage points")
    say()

    # ---------------- cross-validation ----------------
    cv = pd.read_csv(os.path.join(TV, "cv_quantile.csv"))
    for outcome, metric in (("edge_dissolution", "R2"), ("split", "AUC")):
        w = cv[cv.outcome == outcome].pivot_table(index="fold", columns="model", values="metric")
        better = int((w.controls_plus_variance > w.controls_only).sum())
        say(f"CV {outcome} ({metric}): controls only {w.controls_only.mean():.3f} (folds "
            + ", ".join(f"{x:.2f}" for x in w.controls_only) + f"); with variance {w.controls_plus_variance.mean():.3f} "
            "(folds " + ", ".join(f"{x:.2f}" for x in w.controls_plus_variance) + f"); improved in {better} of {len(w)}")
    say()

    # ---------------- permutations ----------------
    perm = json.load(open(os.path.join(TV, "permutation_quantile.json")))
    say(f"Permutation tests: observed {perm['observed']:.4f}; circular shift p = {perm['p_circular']} "
        f"({perm['n_a']} draws); within-month shuffle p = {perm['p_shuffle']} ({perm['n_b']} draws)")
    dr = np.load(os.path.join(TV, "permutation_draws.npz"))
    for k in dr.files:
        a = np.abs(dr[k])
        if len(a):
            say(f"  {k}: {len(a)} stored draws; |coef| 99th percentile {np.percentile(a, 99):.4f}, max {a.max():.4f}")
        else:
            say(f"  {k}: no stored draws in permutation_draws.npz")
    say()

    # ---------------- robustness branches ----------------
    rb = []
    files = [("Opinion window 2 months", os.path.join(TV, "branch_window2_regressions.csv")),
             ("Opinion window 6 months", os.path.join(TV, "branch_window6_regressions.csv")),
             ("Communities of 20 or more", os.path.join(TV, "branch_min20_regressions.csv"))]
    for label, f in files:
        d = pd.read_csv(f)
        d = d[d.model == "controls_plus_variance"]
        for _, r in d.iterrows():
            rb.append(dict(branch=label, outcome=r.outcome, n=int(r.n), coef=r.coef, p=r.p))
    ex = pd.read_csv(os.path.join(TV, "branch_quantile_extra.csv"))
    ex = ex[ex.model == "controls_plus_variance"]
    for key, label in [("quantile_bimonthly_leiden", "Two-month periods"),
                       ("quantile_quarterly_leiden", "Three-month periods"),
                       ("quantile_monthly_louvain", "Louvain communities")]:
        for _, r in ex[ex.branch == key].iterrows():
            rb.append(dict(branch=label, outcome=r.outcome, n=int(r.n_obs), coef=r.var_local_coefficient,
                           p=r.var_local_pvalue))
    rb = pd.DataFrame(rb)
    rb.to_csv(os.path.join(OUT, "panel_robustness.csv"), index=False)
    say("Robustness branches (coefficient of standardized variance, p):")
    for b, g in rb.groupby("branch", sort=False):
        say(f"  {b} (n {g.n.iloc[0]}): " + "; ".join(f"{r.outcome} {r.coef:+.4f} (p {r.p:.2g})" for r in g.itertuples()))
    say()

    # ---------------- lead-lag ----------------
    ll = json.load(open(os.path.join(TV, "leadlag_quantile.json")))
    ns = pd.read_csv(os.path.join(TV, "network_series_quantile.csv"))
    say(f"Network-level series: {len(ns)} months; differenced series of {len(ns) - 1} values")
    for t, v in ll.items():
        say(f"  {t}: Granger variance -> outcome F {v['granger_var_to_frag']['F']:.3f}, p {v['granger_var_to_frag']['p']:.2f} "
            f"(lag {v['granger_var_to_frag']['lag']}); outcome -> variance F {v['granger_frag_to_var']['F']:.3f}, "
            f"p {v['granger_frag_to_var']['p']:.2f}; largest |cross-correlation| at lag {v['peak_lag']} "
            f"({v['crosscorr'][str(v['peak_lag'])]:.2f})")
    say()

    # ---------------- nonlinear ----------------
    nl = json.load(open(os.path.join(TV, "nonlinear_quantile.json")))
    for o, v in nl.items():
        say(f"Nonlinear {o}: AIC linear {v['aic_linear']:.1f}, spline {v['aic_spline']:.1f}, threshold {v['aic_threshold']:.1f}; "
            f"BIC {v['bic_linear']:.1f}, {v['bic_spline']:.1f}, {v['bic_threshold']:.1f}; breakpoint {v['c_hat']:.4f} "
            f"(95% CI {v['c_ci'][0]:.4f}-{v['c_ci'][1]:.4f}); bootstrap sup-F p {v['davies_boot_p']}")
    bs = pd.read_csv(os.path.join(TV, "binned_split_quantile.csv"))
    be = pd.read_csv(os.path.join(TV, "binned_edge_dissolution_quantile.csv"))
    say("Deciles of community variance: edge removal rate and split rate")
    for (_, e), (_, s) in zip(be.iterrows(), bs.iterrows()):
        say(f"  {e.bin_lo:.4f}-{e.bin_hi:.4f}: n {int(e.n)}; removal {e.rate:.3f} ({e.ci_lo:.3f}-{e.ci_hi:.3f}); "
            f"split {s.rate:.3f} ({s.ci_lo:.3f}-{s.ci_hi:.3f}), {int(round(s.rate * s.n))} of {int(s.n)}")
    say()

    # ---------------- edge level ----------------
    el = pd.read_csv(os.path.join(TV, "edge_level_survival.csv"))
    ep = json.load(open(os.path.join(TV, "edge_permutation.json")))
    edges = pd.read_csv(os.path.join(TV, "edge_panel.csv.gz"))
    say(f"Edge panel: {len(edges)} edge-months; distinct edges {edges[['u', 'v']].drop_duplicates().shape[0]}; "
        f"removal rate {edges.dissolved.mean():.3f}; months {edges.month.nunique()}")
    for _, r in el.iterrows():
        if pd.notna(r.coef_dq):
            say(f"  {r.model}: coef {r.coef_dq:.4f} (odds ratio {np.exp(r.coef_dq):.3f}), p clustered by edge "
                f"{r.p_cluster_edge:.2e}, by month {r.p_cluster_month:.2e}"
                + (f"; same community {r.coef_same_comm:.3f} (p {r.p_same_comm:.2g})" if pd.notna(r.coef_same_comm) else ""))
    say(f"  edge permutation: observed {ep['observed']:.4f}, p {ep['p_perm']} ({ep['n']} draws)")
    eb = pd.read_csv(os.path.join(TV, "edge_binned_dissolution.csv"))
    say("  removal rate by decile of |q_i - q_j|: " + ", ".join(f"{r.rate:.3f}" for r in eb.itertuples()))

    open(os.path.join(OUT, "stats_batch6.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
