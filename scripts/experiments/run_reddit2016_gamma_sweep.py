# -*- coding: utf-8 -*-
"""Run the Task 4 Reddit 2016 gamma calibration sweep.

This script is intentionally narrow:
- dataset: Reddit 2016 only
- model: VTFF only
- split method: kmeans
- no manuscript edits

Outputs:
- outputs/reddit2016_gamma_sweep.csv
- figures/reddit2016_gamma_sweep.png

Recommended command:
    python run_reddit2016_gamma_sweep.py --workers 16
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, Tuple

# Avoid CPU oversubscription when running many worker processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from vtff.model_v3_realdata import OpinionNetwork


BASE = Path(__file__).resolve().parent
NODES = BASE / "outputs" / "processed_for_vtff_2016" / "vtff_ready_nodes.csv"
EDGES = BASE / "outputs" / "processed_for_vtff_2016" / "phase1_lcc_edges.csv"
OUT_CSV = BASE / "outputs" / "reddit2016_gamma_sweep.csv"
FIG_PATH = BASE / "figures" / "reddit2016_gamma_sweep.png"

DEFAULT_GAMMAS = [round(x, 2) for x in np.arange(0.10, 0.701, 0.10)]
DEFAULT_SEEDS = list(range(20))
DEFAULT_WORKERS = 16

VTFF_STEP_PARAMS = {
    "p_media": 0.4,
    "G_signal": [0.1, 0.9],
    "sigma_th": 0.07,
    "lambda_tanh": 5.0,
}

REDDIT2016_AVG_DEGREE = 13.495887975105578
DENSITY_SCALED_GAMMA = 0.35 * REDDIT2016_AVG_DEGREE / 8.0
A10_SYNTHETIC_GAMMA50 = 0.141 + 0.006 * REDDIT2016_AVG_DEGREE


def run_one(args: Tuple[float, int, int]) -> Dict:
    gamma, seed_idx, steps = args
    seed = 50000 + seed_idx
    model = OpinionNetwork.from_real_data(
        edges_csv=EDGES,
        nodes_csv=NODES,
        epsilon=0.5,
        mu=0.3,
        fission_interval=10,
        min_cluster_size=15,
        refractory_steps=0,
        split_method="kmeans",
        auto_correct=False,
        verbose=False,
        seed=seed,
    )

    t0 = None
    for _ in range(steps):
        model.step(gamma=gamma, **VTFF_STEP_PARAMS)
        if t0 is None and model.first_fission_t is not None:
            t0 = int(model.first_fission_t)

    met = model.get_metrics()
    global_variance = float(met["global_variance"])
    local_variance = float(met["local_variance"])
    gl_ratio = global_variance / max(local_variance, 1e-6)
    n_communities = int(met["n_communities"])

    return {
        "dataset": "reddit2016",
        "gamma": float(gamma),
        "seed_index": int(seed_idx),
        "seed": int(seed),
        "steps": int(steps),
        "fission_occurred": bool(t0 is not None or n_communities > 1),
        "first_fission_t": t0,
        "terminal_gl_ratio": float(gl_ratio),
        "terminal_n_communities": int(n_communities),
        "terminal_global_variance": global_variance,
        "terminal_local_variance": local_variance,
        "terminal_n_edges": int(met["n_edges"]),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return center - half, center + half


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gamma, sub in raw.groupby("gamma"):
        n = len(sub)
        k = int(sub["fission_occurred"].sum())
        ci_low, ci_high = wilson_ci(k, n)
        fission_sub = sub[sub["fission_occurred"] & sub["first_fission_t"].notna()]
        rows.append(
            {
                "dataset": "reddit2016",
                "gamma": float(gamma),
                "n_seeds": int(n),
                "n_fission": int(k),
                "fission_probability": float(k / n),
                "fission_ci_low": float(ci_low),
                "fission_ci_high": float(ci_high),
                "mean_t0": float(fission_sub["first_fission_t"].mean()) if len(fission_sub) else math.nan,
                "std_t0": float(fission_sub["first_fission_t"].std(ddof=1)) if len(fission_sub) > 1 else math.nan,
                "mean_terminal_gl_ratio": float(sub["terminal_gl_ratio"].mean()),
                "std_terminal_gl_ratio": float(sub["terminal_gl_ratio"].std(ddof=1)),
                "mean_terminal_n_communities": float(sub["terminal_n_communities"].mean()),
                "std_terminal_n_communities": float(sub["terminal_n_communities"].std(ddof=1)),
                "mean_terminal_global_variance": float(sub["terminal_global_variance"].mean()),
                "std_terminal_global_variance": float(sub["terminal_global_variance"].std(ddof=1)),
                "mean_terminal_local_variance": float(sub["terminal_local_variance"].mean()),
                "std_terminal_local_variance": float(sub["terminal_local_variance"].std(ddof=1)),
                "mean_terminal_n_edges": float(sub["terminal_n_edges"].mean()),
            }
        )
    return pd.DataFrame(rows)


def save_combined_csv(raw: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    raw_out = raw.copy()
    raw_out.insert(0, "row_type", "run")
    summary_out = summary.copy()
    summary_out.insert(0, "row_type", "summary")
    all_cols = list(dict.fromkeys(list(summary_out.columns) + list(raw_out.columns)))
    combined = pd.concat(
        [summary_out.reindex(columns=all_cols), raw_out.reindex(columns=all_cols)],
        ignore_index=True,
    )
    combined.to_csv(path, index=False)


def plot_summary(summary: pd.DataFrame, path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8.2, 5.2))
    x = summary["gamma"].to_numpy()
    y = summary["fission_probability"].to_numpy()
    yerr_low = y - summary["fission_ci_low"].to_numpy()
    yerr_high = summary["fission_ci_high"].to_numpy() - y

    ax1.errorbar(
        x,
        y,
        yerr=[yerr_low, yerr_high],
        marker="o",
        color="#1f77b4",
        capsize=3,
        label="Fission probability",
    )
    ax1.axvline(0.55, color="#d62728", linestyle="--", linewidth=1.5, label="Main text gamma=0.55")
    ax1.axvline(
        DENSITY_SCALED_GAMMA,
        color="#ff7f0e",
        linestyle=":",
        linewidth=1.8,
        label=f"Density-scaled gamma={DENSITY_SCALED_GAMMA:.3f}",
    )
    ax1.axvline(
        A10_SYNTHETIC_GAMMA50,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.5,
        label=f"A10 synthetic gamma50={A10_SYNTHETIC_GAMMA50:.3f}",
    )
    ax1.set_xlabel("gamma")
    ax1.set_ylabel("Fission probability")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        summary["mean_terminal_gl_ratio"].to_numpy(),
        marker="s",
        color="#9467bd",
        label="Mean terminal G/L",
    )
    ax2.set_ylabel("Mean terminal G/L")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def parse_gammas(text: str) -> Iterable[float]:
    return [round(float(x), 2) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reddit 2016 VTFF gamma sweep for Task 4 audit.")
    parser.add_argument("--gammas", default=",".join(str(g) for g in DEFAULT_GAMMAS))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of parallel worker processes. Default: 16.",
    )
    args = parser.parse_args()

    gammas = list(parse_gammas(args.gammas))
    seed_indices = list(range(args.seeds))
    tasks = [(g, s, args.steps) for g in gammas for s in seed_indices]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    print("Starting Reddit 2016 gamma sweep")
    print("gammas=", gammas)
    print("seeds_per_gamma=", len(seed_indices), "steps=", args.steps, "workers=", args.workers)
    print("parallel_backend=ProcessPoolExecutor")
    print(
        "thread_limits=",
        {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
    )
    print("python=", sys.version.replace("\n", " "))
    print("platform=", platform.platform())
    print("pandas=", pd.__version__, "networkx=", nx.__version__)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, task): task for task in tasks}
        for i, fut in enumerate(as_completed(futures), start=1):
            rows.append(fut.result())
            if i % 10 == 0 or i == len(tasks):
                elapsed = (time.time() - start) / 60
                print(f"completed {i}/{len(tasks)} runs in {elapsed:.1f} min")

    raw = pd.DataFrame(rows).sort_values(["gamma", "seed_index"]).reset_index(drop=True)
    summary = summarize(raw)
    save_combined_csv(raw, summary, OUT_CSV)
    plot_summary(summary, FIG_PATH)

    print("Saved CSV:", OUT_CSV)
    print("Saved figure:", FIG_PATH)
    print(summary.to_string(index=False))
    print("Elapsed minutes:", (time.time() - start) / 60)


if __name__ == "__main__":
    main()
