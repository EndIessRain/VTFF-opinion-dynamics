"""Run grid selection on Reddit 2016, then the extended-baseline matrix.

Checkpointed: every completed run is appended to runs_grid.csv /
runs_matrix.csv and skipped on restart. Determinism notes:
- FJ and static-network Baumann are deterministic given (graph, x0);
  on the real datasets (fixed x0) they are executed once and recorded with
  n_effective_seeds=1; on synthetic_hk the graph and x0 vary by seed, so all
  seeds are executed.
- Sasahara is stochastic and is executed for every seed everywhere.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import datasets as ds
import metrics as mx
from baumann import run_baumann
from friedkin_johnsen import run_friedkin_johnsen
from sasahara import SasaharaModel

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[2]
OUT_DIR = Path(os.environ.get("VTFF_BASELINE_OUTPUT", REPO_ROOT / "outputs" / "extended_baselines"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

M2_GRID = [{"alpha": a, "coupling": k} for a in (0.05, 0.5, 3.0) for k in (1.0, 2.0, 3.0)]
M3_GRID = [
    {"epsilon": e, "q": q, "mode": m}
    for e in (0.3, 0.6) for q in (0.1, 0.5) for m in ("random", "rec")
]
GRID_SEEDS = list(range(5))
MATRIX_SEEDS = list(range(20))
T_STEPS = 500


def _run_baumann_chunked(graph, x_native, alpha, coupling,
                         chunk: float = 50.0, total: float = 1000.0):
    x = np.asarray(x_native, dtype=float)
    elapsed = 0.0
    while elapsed < total:
        res = run_baumann(graph, x, alpha=alpha, coupling=coupling,
                          dt=0.01, total_time=chunk, record_interval=chunk)
        delta = float(np.max(np.abs(res.opinions - x)))
        x = res.opinions
        elapsed += chunk
        if delta < 1e-6:
            break
    return x, elapsed


def one_run(job):
    model, dataset, cfg, seed = job
    t_start = time.time()
    g, x0, stub = ds.load(dataset, seed=seed)
    row = {"model": model, "dataset": dataset, "seed": seed,
           "config": json.dumps(cfg, sort_keys=True)}
    row.update(mx.initial_metrics(g, x0))
    t0_val, n_rewires = float("nan"), float("nan")
    if model == "FJ":
        res = run_friedkin_johnsen(g, x0, stub, max_steps=T_STEPS)
        m = mx.terminal_metrics(g, x_unit=res.opinions)
        row["converged"] = float(res.converged)
    elif model == "Baumann":
        x_native = 2.0 * x0 - 1.0
        x_term, t_used = _run_baumann_chunked(g, x_native, cfg["alpha"], cfg["coupling"])
        m = mx.terminal_metrics(g, x_native=x_term)
        row["converged"] = float(t_used < 1000.0)
    elif model == "Sasahara":
        x_native = 2.0 * x0 - 1.0
        model_obj = SasaharaModel(g, x_native, epsilon=cfg["epsilon"], q=cfg["q"],
                                  mode=cfg["mode"], mu=0.5, seed=seed)
        res = model_obj.run(steps=T_STEPS, record_interval=50)
        x_unit = (np.clip(res.opinions, -1, 1) + 1.0) / 2.0
        m = mx.terminal_metrics(res.graph, x_unit=x_unit)
        t0_val = float(res.t0_five_percent) if res.t0_five_percent is not None else float("nan")
        n_rewires = float(res.cumulative_rewires)
        row["converged"] = float("nan")
    else:
        raise ValueError(model)
    row.update(m)
    row["t0_rewire_5pct"] = t0_val
    row["cumulative_rewires"] = n_rewires
    row["runtime_s"] = round(time.time() - t_start, 2)
    return row


def _existing_keys(path: Path):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["model"], df["dataset"], df["config"], df["seed"]))


def _append(path: Path, row: dict):
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_jobs(jobs, path: Path, workers: int = 2):
    done = _existing_keys(path)
    todo = [j for j in jobs
            if (j[0], j[1], json.dumps(j[2], sort_keys=True), j[3]) not in done]
    print(f"[runner] {len(todo)} to run, {len(jobs) - len(todo)} cached -> {path.name}",
          flush=True)
    if not todo:
        return
    with Pool(workers) as pool:
        for row in pool.imap_unordered(one_run, todo):
            _append(path, row)
            print(f"[done] {row['model']} {row['dataset']} seed={row['seed']} "
                  f"cfg={row['config']} {row['runtime_s']}s", flush=True)


def grid_jobs():
    jobs = []
    for cfg in M2_GRID:  # deterministic -> single effective seed
        jobs.append(("Baumann", "reddit2016", cfg, 0))
    for cfg, seed in itertools.product(M3_GRID, GRID_SEEDS):
        jobs.append(("Sasahara", "reddit2016", cfg, seed))
    return jobs


def select_configs(grid_path: Path):
    df = pd.read_csv(grid_path)
    rows = []
    for (model, config), grp in df.groupby(["model", "config"]):
        bimodal = (grp["kde_n_peaks"] >= 2) & (grp["sarle_bimodality"] > 0.555)
        # Validity guard: a G/L ratio only counts as polarization evidence
        # when the numerator is non-negligible. On the unit scale require
        # global variance >= 0.01 (analogue of the manuscript dagger rule);
        # otherwise the ratio is degenerate (consensus with floored meso var).
        unit_scale = grp["centrist_mass_025_075"].notna().all()
        if unit_scale:
            valid = grp["global_variance"] >= 0.01
            valid_gl = float((grp["gl_ratio_meso"].where(valid, 0.0)).mean())
        else:
            valid_gl = float(grp["gl_ratio_meso"].mean())
        rows.append({
            "model": model, "config": config,
            "bimodal_rate": float(bimodal.mean()),
            "valid_gl_meso": valid_gl,
            "global_variance_mean": float(grp["global_variance"].mean()),
            "sarle_mean": float(grp["sarle_bimodality"].mean()),
            "gl_meso_mean": float(grp["gl_ratio_meso"].mean()),
            "n": len(grp),
        })
    sel = pd.DataFrame(rows).sort_values(
        ["model", "bimodal_rate", "valid_gl_meso", "global_variance_mean"],
        ascending=[True, False, False, False])
    sel.to_csv(OUT_DIR / "grid_selection.csv", index=False)
    chosen = {m: g.iloc[0]["config"] for m, g in sel.groupby("model")}
    (OUT_DIR / "chosen_configs.json").write_text(json.dumps(chosen, indent=2))
    return {m: json.loads(c) for m, c in chosen.items()}


def matrix_jobs(chosen):
    jobs = []
    for dsname in ds.ALL_DATASETS:
        det_seeds = MATRIX_SEEDS if dsname == "synthetic_hk" else [0]
        for seed in det_seeds:
            jobs.append(("FJ", dsname, {}, seed))
            jobs.append(("Baumann", dsname, chosen.get("Baumann", M2_GRID[-1]), seed))
        for seed in MATRIX_SEEDS:
            jobs.append(("Sasahara", dsname, chosen.get("Sasahara", M3_GRID[0]), seed))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["grid", "matrix", "all"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    grid_path = OUT_DIR / "runs_grid.csv"
    matrix_path = OUT_DIR / "runs_matrix.csv"
    if args.phase in ("grid", "all"):
        run_jobs(grid_jobs(), grid_path, args.workers)
    if args.phase in ("matrix", "all"):
        chosen = select_configs(grid_path)
        print(f"[select] chosen configs: {chosen}", flush=True)
        run_jobs(matrix_jobs(chosen), matrix_path, args.workers)
    print("[runner] finished", flush=True)


if __name__ == "__main__":
    main()
