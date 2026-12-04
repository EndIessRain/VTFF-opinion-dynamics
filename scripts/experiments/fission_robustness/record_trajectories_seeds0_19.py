"""Record per-step variance trajectories for the VTFF runs behind the main-text numbers.

Why (2026-11-21): the main text reports VTFF on Reddit 2016 and the synthetic Holme-Kim
network from the complete-cutting condition of the fission-robustness runs
(results/validation/fission_robustness/partial_cut_sweep.csv, p_cut = 1, seeds 0-19:
t0 = 165 +/- 52, G/L = 9.59 on Reddit 2016). Those runs stored only terminal values, so
Fig. 3a (variance trajectories and the t0 band) still used an older set of runs
(results/matrix, seeds 42-61). This script reruns exactly the same runs with the same code
path (run_fission_robustness._make_model and the same seeding), records the global variance,
the local variance and the number of components at every step, and checks that the terminal
values reproduce partial_cut_sweep.csv.

Usage (repository root):
  python scripts/experiments/fission_robustness/record_trajectories_seeds0_19.py --check   # seed 0 of each dataset only
  python scripts/experiments/fission_robustness/record_trajectories_seeds0_19.py --workers 20

Output: results/validation/fission_robustness/trajectories_pcut1_seeds0-19/
  <dataset>_seed<k>.csv   step, global_variance, local_variance, n_communities, n_edges, opinions (step 0 and 500)
  summary.csv             terminal values, reproduction check and signature inputs per run
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "extended_baselines"))
import run_fission_robustness as rfr  # noqa: E402  (configures its own imports)
import metrics as mx  # noqa: E402

OUT = ROOT / "results" / "validation" / "fission_robustness" / "trajectories_pcut1_seeds0-19"
SWEEP = ROOT / "results" / "validation" / "fission_robustness" / "partial_cut_sweep.csv"
STEPS = 500


def run(dataset: str, seed: int) -> dict:
    np.random.seed(seed)
    random.seed(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{dataset}_{seed}_") as tmp:
        model = rfr._make_model(ROOT, dataset, seed, 1.0, False, Path(tmp))
        graph0 = model.G.copy()
        x0 = np.asarray(model.opinions, float).copy()
        p = rfr.MODEL_PARAMS[dataset]
        rows = []

        def record(step: int, with_opinions: bool) -> None:
            m = model.get_metrics()   # deterministic; does not touch the random-number streams
            rows.append(dict(step=step, global_variance=float(m["global_variance"]),
                             local_variance=float(m["local_variance"]), n_communities=int(m["n_communities"]),
                             n_edges=model.G.number_of_edges(),
                             opinions=";".join(f"{v:.6f}" for v in model.opinions) if with_opinions else ""))

        record(0, True)
        for t in range(1, STEPS + 1):
            model.step(gamma=p["gamma"], p_media=p["p_media"], G_signal=p["G_signal"],
                       sigma_th=p["sigma_th"], lambda_tanh=p["lambda_tanh"])
            record(t, t == STEPS)
        pd.DataFrame(rows).to_csv(OUT / f"{dataset}_seed{seed}.csv", index=False)

        m = model.get_metrics()
        x = np.asarray(model.opinions, float)
        term = mx.terminal_metrics(model.G, x_unit=x)
        init = mx.initial_metrics(graph0, x0)
        lv = float(m["local_variance"])
        return dict(dataset=dataset, seed=seed, global_variance=float(m["global_variance"]),
                    local_variance=lv, gl_ratio=float(m["global_variance"] / max(lv, 1e-6)),
                    n_communities=int(m["n_communities"]), t0=model.first_fission_t,
                    initial_components=int(nx.number_connected_components(graph0)),
                    init_global_variance=float(np.var(x0)),
                    kde_n_peaks=term["kde_n_peaks"], sarle_bimodality=term["sarle_bimodality"],
                    centrist_mass_040_060=term["centrist_mass_040_060"],
                    init_centrist_mass_040_060=init["init_centrist_mass_040_060"])


def check_against_sweep(df: pd.DataFrame) -> pd.DataFrame:
    s = pd.read_csv(SWEEP)
    s = s[(s.p_cut == 1.0) & (~s.adaptive_k.astype(bool)) & (s.status == "ok")]
    s = s.rename(columns={"t0_structural_fragmentation": "t0"})
    keys = ["global_variance", "local_variance", "n_communities", "t0"]
    m = df.merge(s[["dataset", "seed"] + keys], on=["dataset", "seed"], suffixes=("", "_stored"))
    ok = np.ones(len(m), bool)
    for k in keys:
        a, b = m[k].astype(float), m[f"{k}_stored"].astype(float)
        ok &= np.isclose(a, b, rtol=1e-9, atol=1e-12) | (a.isna() & b.isna())
    m["reproduces_stored"] = ok
    return m


def signatures(df: pd.DataFrame) -> pd.DataFrame:
    """Four signatures with the criteria of Supplementary Note 2.2 (connected components for VTFF)."""
    out = []
    for ds, g in df.groupby("dataset"):
        bimodal = ((g.kde_n_peaks >= 2) & (g.sarle_bimodality > 0.555)).mean()
        gl, gv, iv = g.gl_ratio.mean(), g.global_variance.mean(), g.init_global_variance.mean()
        valid = gv >= 0.01 and gv >= 1.5 * iv
        t0 = g.t0.astype(float)
        out.append(dict(dataset=ds, runs=len(g), B=bimodal >= 0.5, C=bool(gl >= 5 and valid),
                        V=bool(bimodal >= 0.5 and g.centrist_mass_040_060.mean() <= 0.5 * g.init_centrist_mass_040_060.mean()),
                        D=bool(t0.notna().all() and t0.mean() >= 25 and t0.std() / t0.mean() <= 0.35),
                        bimodal_share=bimodal, gl_mean=gl, t0_mean=t0.mean(), t0_sd=t0.std()))
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run seed 0 of each dataset only")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    seeds = [0] if a.check else list(range(20))
    jobs = [(ds, s) for ds in ("reddit2016", "synthetic_hk") for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
        futs = {ex.submit(run, ds, s): (ds, s) for ds, s in jobs}
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"{r['dataset']} seed {r['seed']}: t0 {r['t0']}, G/L {r['gl_ratio']:.2f}", flush=True)
    df = check_against_sweep(pd.DataFrame(rows).sort_values(["dataset", "seed"]))
    print(f"\nreproduces partial_cut_sweep.csv: {int(df.reproduces_stored.sum())}/{len(df)} runs")
    if not a.check:
        df.to_csv(OUT / "summary.csv", index=False)
        print(signatures(df).to_string(index=False))


if __name__ == "__main__":
    main()
