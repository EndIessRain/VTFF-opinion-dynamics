# -*- coding: utf-8 -*-
"""
run_asymmetric_signal.py
------------------------
Task 2: Asymmetric External Signal Robustness Test

Experiment Design:
- Synthetic Holme-Kim network (N=1000, m=4, p=0.3)
- VTFF default params (gamma=0.30, sigma_th=0.07, lambda=5.0, p_media=0.4)
- Fixed signals: G_signal=[0.1, 0.9]
- Variable: p_signal_A in {0.5, 0.4, 0.3, 0.2}
- signal_weights=[p_signal_A, 1-p_signal_A]
- 20 seeds each, 500 steps

Records:
- gl_ratio
- n_communities
- global_variance
- mean_opinion
- first_fission_t
- delta_x = mean_opinion - 0.5
"""

import argparse
import os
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
OUTPUT_DIR = REPO_ROOT / "outputs" / "matrix" / "asymmetric_signal"

VTFF_PARAMS = {
    "gamma": 0.30,
    "sigma_th": 0.07,
    "lambda_tanh": 5.0,
    "p_media": 0.3,
    "G_signal": [0.1, 0.9],
    "tau_struct": 10,
}

NET_PARAMS = {
    "N": 1000,
    "m": 4,
    "p": 0.3,
}

P_SIGNAL_A_VALUES = [0.5, 0.4, 0.3, 0.2]
STEPS = 500
N_SEEDS = 20


# =============================================================================
# Helper Functions
# =============================================================================

def generate_synthetic_data(
    n: int = 1000,
    m: int = 4,
    p: float = 0.3,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate Holme-Kim synthetic network and node attributes."""
    rng = np.random.default_rng(seed)

    g = nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)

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

    edges_list = []
    for u, v in g.edges():
        edges_list.append({"source": f"n{u}", "target": f"n{v}", "weight": 1, "neg_cnt": 0})
    edges_df = pd.DataFrame(edges_list)

    return nodes_df, edges_df


def create_vtff_model(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    seed: int,
) -> VTFFModel:
    """Create VTFF model from synthetic CSV snapshots."""
    tmp_dir = OUTPUT_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tmp_nodes = tmp_dir / f"nodes_{seed}.csv"
    tmp_edges = tmp_dir / f"edges_{seed}.csv"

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


def run_single(seed: int, p_signal_a: float, steps: int) -> Dict:
    """Run one simulation and return final metrics."""
    nodes_df, edges_df = generate_synthetic_data(
        n=NET_PARAMS["N"],
        m=NET_PARAMS["m"],
        p=NET_PARAMS["p"],
        seed=seed,
    )

    model = create_vtff_model(nodes_df, edges_df, seed)

    signal_weights = [p_signal_a, 1.0 - p_signal_a]

    for _ in range(steps):
        model.step(
            gamma=VTFF_PARAMS["gamma"],
            p_media=VTFF_PARAMS["p_media"],
            G_signal=VTFF_PARAMS["G_signal"],
            signal_weights=signal_weights,
            sigma_th=VTFF_PARAMS["sigma_th"],
            lambda_tanh=VTFF_PARAMS["lambda_tanh"],
        )

    metrics = model.get_metrics()
    gl_ratio = (
        metrics["global_variance"] / metrics["local_variance"]
        if metrics["local_variance"] > 1e-12
        else float("inf")
    )

    mean_opinion = float(np.mean(model.opinions))
    delta_x = mean_opinion - 0.5

    return {
        "seed": seed,
        "p_signal_A": p_signal_a,
        "global_variance": metrics["global_variance"],
        "local_variance": metrics["local_variance"],
        "gl_ratio": gl_ratio,
        "n_communities": metrics["n_communities"],
        "mean_opinion": mean_opinion,
        "delta_x": delta_x,
        "first_fission_t": metrics["first_fission_t"],
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="VTFF Asymmetric Signal Experiment")
    parser.add_argument("--seeds", type=int, default=N_SEEDS, help="Number of seeds (default: 20)")
    parser.add_argument("--steps", type=int, default=STEPS, help="Simulation steps (default: 500)")
    parser.add_argument(
        "--p-signal-a",
        type=float,
        nargs="+",
        default=P_SIGNAL_A_VALUES,
        help="List of p_signal_A values (default: 0.5 0.4 0.3 0.2)",
    )
    args = parser.parse_args()

    n_seeds = args.seeds
    steps = args.steps
    p_values = args.p_signal_a

    if any((p < 0.0 or p > 1.0) for p in p_values):
        raise ValueError("All p_signal_A values must be in [0, 1].")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("VTFF Asymmetric Signal Experiment")
    print(f"  N={NET_PARAMS['N']}, m={NET_PARAMS['m']}, p={NET_PARAMS['p']}")
    print(
        f"  gamma={VTFF_PARAMS['gamma']}, sigma_th={VTFF_PARAMS['sigma_th']}, "
        f"lambda={VTFF_PARAMS['lambda_tanh']}, p_media={VTFF_PARAMS['p_media']}"
    )
    print(f"  G_signal={VTFF_PARAMS['G_signal']}")
    print(f"  p_signal_A values: {p_values}")
    print(f"  Seeds per group: {n_seeds}, Steps: {steps}")
    print("=" * 68)

    all_results: List[Dict] = []

    for p_signal_a in p_values:
        label = f"p_signal_A={p_signal_a:.2f}"
        print(f"\n--- Running {label} ---")

        for seed_idx in tqdm(range(n_seeds), desc=label):
            seed = seed_idx + 42
            result = run_single(seed=seed, p_signal_a=p_signal_a, steps=steps)
            all_results.append(result)

    results_df = pd.DataFrame(all_results)
    results_path = OUTPUT_DIR / "asymmetric_signal_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 68)
    print("Results Summary")
    print("=" * 68)

    for p_signal_a in p_values:
        subset = results_df[np.isclose(results_df["p_signal_A"], p_signal_a)]

        gl = subset["gl_ratio"]
        mo = subset["mean_opinion"]
        dx = subset["delta_x"]

        print(f"\n[p_signal_A={p_signal_a:.2f}]")
        print(f"  G/L ratio:     {gl.mean():.2f} +- {gl.std():.2f}")
        print(f"  mean_opinion:  {mo.mean():.4f} +- {mo.std():.4f}")
        print(f"  Delta x:       {dx.mean():.4f} (vs 0.5 baseline)")

    print(f"\nResults saved to: {results_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
