"""Assemble extended-baseline tables and terminal-opinion snapshots."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import datasets as ds  # noqa: E402
import metrics as mx  # noqa: E402
from friedkin_johnsen import run_friedkin_johnsen  # noqa: E402
from sasahara import SasaharaModel  # noqa: E402
from run_extended_baselines import _run_baumann_chunked  # noqa: E402

import os
REPO_ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("VTFF_BASELINE_OUTPUT", REPO_ROOT / "outputs" / "extended_baselines"))

# ---------- VTFF reference rows ----------
# reddit2016 / synthetic_hk: recomputed_full_B (post RNG-fix, p_cut=1.0, n=20)
# reddit2015 / covid: manuscript Table 1 (main matrix); centrist masses not
# recomputed there -> NaN, noted in RESULTS.md.
VTFF_REF = [
    dict(model="VTFF", dataset="reddit2016", gl_ratio_meso=9.68, gl_ratio_components=9.59,
         centrist_mass_040_060=0.164, init_centrist_mass_040_060=np.nan,
         bimodal_rate=1.0, t0_mean=165.0, t0_cv=50.2 / 165.0, n_communities=2.7,
         source="recomputed_full_B p_cut=1.0"),
    dict(model="VTFF", dataset="reddit2015", gl_ratio_meso=np.nan, gl_ratio_components=1.12,
         centrist_mass_040_060=np.nan, init_centrist_mass_040_060=np.nan,
         bimodal_rate=0.0, t0_mean=np.nan, t0_cv=np.nan, n_communities=1.1,
         source="manuscript Table 1 (fission 1/20 seeds)"),
    dict(model="VTFF", dataset="covid", gl_ratio_meso=np.nan, gl_ratio_components=78.89,
         centrist_mass_040_060=np.nan, init_centrist_mass_040_060=np.nan,
         bimodal_rate=1.0, t0_mean=40.0, t0_cv=0.0, n_communities=2.0,
         source="manuscript Table 1"),
    dict(model="VTFF", dataset="synthetic_hk", gl_ratio_meso=60.66, gl_ratio_components=60.59,
         centrist_mass_040_060=0.0028, init_centrist_mass_040_060=np.nan,
         bimodal_rate=1.0, t0_mean=46.5, t0_cv=7.26 / 46.5, n_communities=2.0,
         source="recomputed_full_B p_cut=1.0"),
]

AGG_COLS = [
    "gl_ratio_components", "gl_ratio_meso", "global_variance",
    "local_variance_components", "local_variance_meso", "louvain_modularity",
    "n_communities", "n_meso_communities", "centrist_mass_025_075",
    "centrist_mass_040_060", "centrist_mass_relative", "sarle_bimodality",
    "kde_n_peaks", "opinion_assortativity", "cross_opinion_edge_fraction",
    "t0_rewire_5pct", "cumulative_rewires",
]


def aggregate(df):
    rows = []
    for (model, dataset, config), grp in df.groupby(["model", "dataset", "config"]):
        row = {"model": model, "dataset": dataset, "config": config, "n_seeds": len(grp)}
        for c in AGG_COLS:
            if c in grp:
                row[f"{c}_mean"] = float(grp[c].mean())
                row[f"{c}_sd"] = float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0
        bimodal = (grp["kde_n_peaks"] >= 2) & (grp["sarle_bimodality"] > 0.555)
        row["bimodal_rate"] = float(bimodal.mean())
        for c in ("init_centrist_mass_040_060", "init_centrist_mass_relative",
                  "init_global_variance"):
            row[c] = float(grp[c].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def checklist(agg):
    """Signature checklist with the prespecified numeric thresholds."""
    out = []
    for _, r in agg.iterrows():
        gl = r.get("gl_ratio_meso_mean", np.nan)
        if r["model"] == "Baumann":
            term_c, init_c = r.get("centrist_mass_relative_mean"), r.get("init_centrist_mass_relative")
        else:
            term_c, init_c = r.get("centrist_mass_040_060_mean"), r.get("init_centrist_mass_040_060")
        t0m, t0s = r.get("t0_rewire_5pct_mean", np.nan), r.get("t0_rewire_5pct_sd", np.nan)
        t0cv = t0s / t0m if (t0m and not np.isnan(t0m) and t0m > 0) else np.nan
        unit_scale = not np.isnan(r.get("centrist_mass_025_075_mean", np.nan))
        var_g = r.get("global_variance_mean", np.nan)
        init_var = r.get("init_global_variance", np.nan)
        # G/L only counts as macro-micro decoupling when the global variance is
        # (a) non-negligible on the unit scale and (b) has GROWN vs t=0 --
        # bounded-confidence sorting into micro-consensus clusters keeps
        # var_g ~= init var and must not be scored as polarization.
        grew = bool(var_g >= 1.5 * init_var) if not (np.isnan(var_g) or np.isnan(init_var)) else True
        gl_valid = (bool(var_g >= 0.01) and grew) if unit_scale else True
        bimodal = bool(r["bimodal_rate"] >= 0.5)
        out.append({
            "model": r["model"], "dataset": r["dataset"], "config": r["config"],
            "gl_meso_valid": gl_valid,
            "sig_bimodal": bimodal,
            "sig_gl_meso": bool(gl >= 5 and gl_valid) if not np.isnan(gl) else False,
            # vacuum = the CENTRE empties into two poles: requires bimodality,
            # not merely a shrinking relative band (degree-stratified
            # radicalization would otherwise score a false positive).
            "sig_vacuum": bool(term_c <= 0.5 * init_c and bimodal)
                          if (init_c and not np.isnan(term_c) and not np.isnan(init_c)) else False,
            # delayed (>= 2.5 * tau_struct = 25 steps) AND synchronized
            # (CV <= 0.35) rupture onset; immediate steady erosion from t~1
            # (HN-like, Sasahara-like) does not qualify.
            "sig_discrete_t0": bool(t0cv <= 0.35 and t0m >= 25) if not np.isnan(t0cv) else False,
            "gl_meso_mean": gl, "bimodal_rate": r["bimodal_rate"],
            "centrist_terminal": term_c, "centrist_initial": init_c, "t0_cv": t0cv,
        })
    return pd.DataFrame(out)


def main():
    df = pd.read_csv(OUT / "runs_matrix.csv")
    agg = aggregate(df)
    agg.to_csv(OUT / "main_table.csv", index=False)

    chk = checklist(agg)
    # specificity: signature on 2016 AND clean on 2015
    spec = []
    for model, grp in chk.groupby("model"):
        g16 = grp[grp.dataset == "reddit2016"].iloc[0]
        g15 = grp[grp.dataset == "reddit2015"].iloc[0]
        pos16 = bool(g16.sig_gl_meso or g16.sig_bimodal)
        neg15 = bool((not g15.sig_bimodal) and (not g15.sig_gl_meso))
        spec.append({"model": model, "signature_2016": pos16, "clean_2015": neg15,
                     "discriminates": pos16 and neg15})
    chk.to_csv(OUT / "signature_checklist.csv", index=False)
    pd.DataFrame(spec).to_csv(OUT / "specificity.csv", index=False)

    vtff = pd.DataFrame(VTFF_REF)
    vtff.to_csv(OUT / "vtff_reference_rows.csv", index=False)
    print(agg[["model", "dataset", "n_seeds", "gl_ratio_meso_mean", "bimodal_rate",
               "centrist_mass_040_060_mean"]].to_string(index=False))
    print()
    print(chk[["model", "dataset", "sig_bimodal", "sig_gl_meso", "sig_vacuum",
               "sig_discrete_t0"]].to_string(index=False))
    print()
    print(pd.DataFrame(spec).to_string(index=False))


def snapshots():
    """Terminal opinion vectors (seed 0, chosen configs) for the KDE figure."""
    chosen = json.loads((OUT / "chosen_configs.json").read_text())
    store = {}
    for dsname in ds.ALL_DATASETS:
        g, x0, stub = ds.load(dsname, seed=0)
        store[f"{dsname}__initial"] = x0
        r = run_friedkin_johnsen(g, x0, stub)
        store[f"{dsname}__FJ"] = r.opinions
        cfg = json.loads(chosen["Baumann"])
        xt, _ = _run_baumann_chunked(g, 2 * x0 - 1, cfg["alpha"], cfg["coupling"])
        store[f"{dsname}__Baumann"] = xt
        cfg = json.loads(chosen["Sasahara"])
        sm = SasaharaModel(g, 2 * x0 - 1, epsilon=cfg["epsilon"], q=cfg["q"],
                           mode=cfg["mode"], mu=0.5, seed=0)
        sr = sm.run(steps=500, record_interval=100)
        store[f"{dsname}__Sasahara"] = (np.clip(sr.opinions, -1, 1) + 1) / 2
        print("snapshot done", dsname, flush=True)
    np.savez_compressed(OUT / "terminal_opinions_seed0.npz", **store)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "snapshots":
        snapshots()
    else:
        main()
