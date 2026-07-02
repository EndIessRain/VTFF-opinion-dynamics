# -*- coding: utf-8 -*-
"""
run_size_scaling.py
-------------------
Task 3: Network Size Scaling Test

Experiment Design:
- Network: Holme-Kim (powerlaw_cluster_graph), m=4, p=0.3
- Size scan: N in {100, 500, 1000, 5000, 10000}
- VTFF params: gamma=0.30, sigma_th=0.07, lambda_tanh=5.0,
  p_media=0.3, G_signal=[0.1, 0.9]
- 20 seeds per N, 500 steps

Records:
- gl_ratio
- n_communities
- global_variance
- local_variance
- first_fission_t
- n_edges
- mean_opinion

Output:
- outputs/matrix/size_scaling/size_scaling_results.csv
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

from vtff.model_v3_realdata import OpinionNetwork as VTFFModel


# =============================================================================
# Configuration
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT
OUTPUT_DIR = REPO_ROOT / "outputs" / "matrix" / "size_scaling"

VTFF_PARAMS = {
    "gamma": 0.30,
    "sigma_th": 0.07,
    "lambda_tanh": 5.0,
    "p_media": 0.3,
    "G_signal": [0.1, 0.9],
    "tau_struct": 10,
}

NET_PARAMS = {
    "m": 4,
    "p": 0.3,
}

N_VALUES = [100, 500, 1000, 5000, 10000]
STEPS = 500
N_SEEDS = 20


# =============================================================================
# Helper Functions
# =============================================================================

def generate_synthetic_data(
    n: int,
    m: int = 4,
    p: float = 0.3,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate Holme-Kim synthetic network with default initial distributions."""
    rng = np.random.default_rng(seed)

    g = nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)

    # N(0.5, 0.15^2) clipped to [0, 1]
    x0 = rng.normal(0.5, 0.15, n)
    x0 = np.clip(x0, 0.0, 1.0)

    s = rng.uniform(0, 1, n)
    omega = rng.beta(2, 2, n)

    nodes_df = pd.DataFrame(
        {
            "node": [f"n{i}" for i in range(n)],
            "x0": x0,
            "S": s,
            "Omega": omega,
        }
    )

    edges_df = pd.DataFrame(
        {
            "source": [f"n{u}" for u, _ in g.edges()],
            "target": [f"n{v}" for _, v in g.edges()],
            "weight": 1,
            "neg_cnt": 0,
        }
    )

    return nodes_df, edges_df


def create_vtff_model(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    n: int,
    seed: int,
) -> VTFFModel:
    """Create VTFF model with from_real_data and auto_correct disabled."""
    tmp_dir = OUTPUT_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tmp_nodes = tmp_dir / f"nodes_N{n}_seed{seed}.csv"
    tmp_edges = tmp_dir / f"edges_N{n}_seed{seed}.csv"

    nodes_df.to_csv(tmp_nodes, index=False)
    edges_df.to_csv(tmp_edges, index=False)

    try:
        model = VTFFModel.from_real_data(
            edges_csv=str(tmp_edges),
            nodes_csv=str(tmp_nodes),
            epsilon=0.5,
            mu=0.3,
            fission_interval=VTFF_PARAMS["tau_struct"],
            min_cluster_size=15,
            refractory_steps=0,
            split_method="kmeans",
            auto_correct=False,
            verbose=False,
            seed=seed,
        )
    finally:
        if tmp_nodes.exists():
            os.remove(tmp_nodes)
        if tmp_edges.exists():
            os.remove(tmp_edges)

    return model


def run_single(n: int, seed: int, steps: int) -> Dict:
    """Run one VTFF simulation for a specific network size and seed."""
    nodes_df, edges_df = generate_synthetic_data(
        n=n,
        m=NET_PARAMS["m"],
        p=NET_PARAMS["p"],
        seed=seed,
    )

    model = create_vtff_model(nodes_df, edges_df, n=n, seed=seed)

    for _ in range(steps):
        model.step(
            gamma=VTFF_PARAMS["gamma"],
            p_media=VTFF_PARAMS["p_media"],
            G_signal=VTFF_PARAMS["G_signal"],
            sigma_th=VTFF_PARAMS["sigma_th"],
            lambda_tanh=VTFF_PARAMS["lambda_tanh"],
        )

    metrics = model.get_metrics()
    if metrics["local_variance"] > 1e-12:
        gl_ratio = metrics["global_variance"] / metrics["local_variance"]
    else:
        gl_ratio = float("inf")

    return {
        "N": n,
        "seed": seed,
        "global_variance": metrics["global_variance"],
        "local_variance": metrics["local_variance"],
        "gl_ratio": gl_ratio,
        "n_communities": metrics["n_communities"],
        "n_edges": metrics["n_edges"],
        "first_fission_t": metrics["first_fission_t"],
        "mean_opinion": float(np.mean(model.opinions)),
    }


def run_single_task(task: Tuple[int, int, int]) -> Dict:
    """Wrapper for multiprocessing map/as_completed (n, seed, steps)."""
    n, seed, steps = task
    return run_single(n=n, seed=seed, steps=steps)


def _completed_seed_set(df: pd.DataFrame, n: int) -> set:
    """Return completed seeds for a given N from existing results DataFrame."""
    if df.empty:
        return set()
    subset = df[df["N"] == n]
    return set(subset["seed"].astype(int).tolist())


def _print_group_summary(subset: pd.DataFrame, n: int) -> None:
    """Print group summary for one N."""
    gl = subset["gl_ratio"]
    nc = subset["n_communities"]
    t0 = subset["first_fission_t"].dropna()

    print(f"\n[N={n}]")
    print(f"  G/L ratio:     {gl.mean():.2f} +- {gl.std():.2f}")
    print(f"  n_communities: {nc.mean():.2f} +- {nc.std():.2f}")
    if len(t0) > 0:
        print(f"  first_fission_t: {t0.mean():.2f} +- {t0.std():.2f} (n={len(t0)})")
    else:
        print("  first_fission_t: no fission occurred")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="VTFF Size Scaling Experiment")
    parser.add_argument("--seeds", type=int, default=N_SEEDS, help="Seeds per N (default: 20)")
    parser.add_argument("--steps", type=int, default=STEPS, help="Simulation steps (default: 500)")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel workers over seeds (default: 1; use 2-8 on multi-core CPU)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing CSV and skip completed (N, seed) pairs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing CSV and start from scratch",
    )
    parser.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        default=N_VALUES,
        help="Network sizes to scan (default: 100 500 1000 5000 10000)",
    )
    args = parser.parse_args()

    n_seeds = args.seeds
    steps = args.steps
    jobs = args.jobs
    n_values = args.n_values
    resume = args.resume
    overwrite = args.overwrite

    if any(n < 20 for n in n_values):
        raise ValueError("All N values must be >= 20.")
    if jobs < 1:
        raise ValueError("--jobs must be >= 1")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTPUT_DIR / "size_scaling_results.csv"

    existing_df = pd.DataFrame()
    if results_path.exists() and not overwrite:
        existing_df = pd.read_csv(results_path)
        required_cols = {
            "N",
            "seed",
            "global_variance",
            "local_variance",
            "gl_ratio",
            "n_communities",
            "n_edges",
            "first_fission_t",
            "mean_opinion",
        }
        if not required_cols.issubset(set(existing_df.columns)):
            raise ValueError(
                "Existing CSV has incompatible schema. Use --overwrite or fix the file."
            )

    print("=" * 72)
    print("VTFF Size Scaling Experiment")
    print(f"  Network: Holme-Kim, m={NET_PARAMS['m']}, p={NET_PARAMS['p']}")
    print(
        f"  gamma={VTFF_PARAMS['gamma']}, sigma_th={VTFF_PARAMS['sigma_th']}, "
        f"lambda={VTFF_PARAMS['lambda_tanh']}, p_media={VTFF_PARAMS['p_media']}"
    )
    print(f"  G_signal={VTFF_PARAMS['G_signal']}")
    print(f"  N values: {n_values}")
    print(f"  Seeds per N: {n_seeds}, Steps: {steps}")
    print(f"  Jobs: {jobs}")
    print(f"  Resume: {resume}")
    print(f"  Overwrite: {overwrite}")
    print("=" * 72)

    all_results: List[Dict] = existing_df.to_dict(orient="records") if (resume and not overwrite) else []

    outer_bar = tqdm(n_values, desc="N scan", position=0)
    for n in outer_bar:
        outer_bar.set_postfix_str(f"N={n}")
        target_seeds = [idx + 42 for idx in range(n_seeds)]
        completed = _completed_seed_set(pd.DataFrame(all_results), n) if resume else set()
        pending = [s for s in target_seeds if s not in completed]

        if pending:
            if jobs == 1:
                inner_bar = tqdm(pending, desc=f"N={n}", position=1, leave=False)
                for seed in inner_bar:
                    result = run_single(n=n, seed=seed, steps=steps)
                    all_results.append(result)
            else:
                tasks = [(n, seed, steps) for seed in pending]
                inner_bar = tqdm(total=len(tasks), desc=f"N={n}", position=1, leave=False)
                with ProcessPoolExecutor(max_workers=jobs) as ex:
                    futures = [ex.submit(run_single_task, t) for t in tasks]
                    for fut in as_completed(futures):
                        all_results.append(fut.result())
                        inner_bar.update(1)
                inner_bar.close()
        else:
            print(f"\n[N={n}] all {n_seeds} seeds already completed, skipped.")

        # Save checkpoint after each N, deduplicate by (N, seed)
        tmp_df = pd.DataFrame(all_results)
        tmp_df = tmp_df.sort_values(["N", "seed"]).drop_duplicates(subset=["N", "seed"], keep="last")
        tmp_df.to_csv(results_path, index=False)

        subset = tmp_df[tmp_df["N"] == n]
        if len(subset) > 0:
            _print_group_summary(subset, n)

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(["N", "seed"]).drop_duplicates(subset=["N", "seed"], keep="last")
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 72)
    print("Results Summary")
    print("=" * 72)
    for n in n_values:
        subset = results_df[results_df["N"] == n]
        gl = subset["gl_ratio"]
        nc = subset["n_communities"]
        t0 = subset["first_fission_t"].dropna()

        print(f"\n[N={n}]")
        print(f"  G/L ratio:     {gl.mean():.2f} +- {gl.std():.2f}")
        print(f"  n_communities: {nc.mean():.2f} +- {nc.std():.2f}")
        if len(t0) > 0:
            print(f"  first_fission_t: {t0.mean():.2f} +- {t0.std():.2f} (n={len(t0)})")
        else:
            print("  first_fission_t: no fission occurred")

    print(f"\nResults saved to: {results_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
