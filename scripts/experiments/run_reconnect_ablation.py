# -*- coding: utf-8 -*-
"""
run_reconnect_ablation.py
--------------------------
Task 1: Reconnect Mechanism Robustness Ablation

Experiment Design:
- Synthetic Holme-Kim network (N=1000, m=4, p=0.3)
- VTFF default params (γ=0.30, σ²_th=0.07, λ=5.0, p_media=0.4)
- Two conditions: reconnect=True vs reconnect=False
- 20 seeds each
- Record: final G/L ratio, n_communities, global_variance, first_fission_t

If both groups have G/L >> 1 at the same order of magnitude,
then reconnect is purely a topological maintenance mechanism
and does not drive the polarization effect.
Date: 2026-04-11
"""

import argparse
import csv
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
OUTPUT_DIR = REPO_ROOT / "outputs" / "matrix" / "reconnect_ablation"

# VTFF parameters (synthetic HK network baseline)
VTFF_PARAMS = {
    "gamma": 0.30,
    "sigma_th": 0.07,
    "lambda_tanh": 5.0,
    "p_media": 0.3,
    "G_signal": [0.1, 0.9],
    "tau_struct": 10,
}

# Network parameters
NET_PARAMS = {
    "N": 1000,
    "m": 4,
    "p": 0.3,
}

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
    """Generate Holme-Kim synthetic network with default initial distributions."""
    rng = np.random.default_rng(seed)
    
    G = nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)
    
    x0 = rng.normal(0.5, 0.15, n)
    x0 = np.clip(x0, 0.0, 1.0)
    
    S = rng.uniform(0, 1, n)
    Omega = rng.beta(2, 2, n)
    
    nodes_df = pd.DataFrame({
        "node": [f"n{i}" for i in range(n)],
        "x0": x0,
        "S": S,
        "Omega": Omega,
    })
    
    edges_list = []
    for u, v in G.edges():
        edges_list.append({"source": f"n{u}", "target": f"n{v}", "weight": 1, "neg_cnt": 0})
    edges_df = pd.DataFrame(edges_list)
    
    return nodes_df, edges_df


def create_vtff_model(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    seed: int,
    reconnect: bool = True,
) -> VTFFModel:
    """Create VTFF model with specified reconnect setting."""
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
            reconnect=reconnect,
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


def run_single(seed: int, reconnect: bool) -> Dict:
    """Run one VTFF simulation and return final metrics."""
    # Generate data with this seed
    nodes_df, edges_df = generate_synthetic_data(
        n=NET_PARAMS["N"],
        m=NET_PARAMS["m"],
        p=NET_PARAMS["p"],
        seed=seed,
    )
    
    model = create_vtff_model(nodes_df, edges_df, seed, reconnect=reconnect)
    
    # Run simulation
    for t in range(STEPS):
        model.step(
            gamma=VTFF_PARAMS["gamma"],
            p_media=VTFF_PARAMS["p_media"],
            G_signal=VTFF_PARAMS["G_signal"],
            sigma_th=VTFF_PARAMS["sigma_th"],
            lambda_tanh=VTFF_PARAMS["lambda_tanh"],
        )
    
    # Compute final metrics
    metrics = model.get_metrics()
    gl_ratio = (
        metrics["global_variance"] / metrics["local_variance"]
        if metrics["local_variance"] > 1e-12
        else float("inf")
    )
    
    return {
        "seed": seed,
        "reconnect": reconnect,
        "global_variance": metrics["global_variance"],
        "local_variance": metrics["local_variance"],
        "gl_ratio": gl_ratio,
        "n_communities": metrics["n_communities"],
        "n_edges": metrics["n_edges"],
        "first_fission_t": metrics["first_fission_t"],
        "mean_opinion": float(np.mean(model.opinions)),
    }


# =============================================================================
# Main
# =============================================================================

def main():
    global STEPS

    parser = argparse.ArgumentParser(
        description="VTFF Reconnect Ablation Experiment"
    )
    parser.add_argument("--seeds", type=int, default=N_SEEDS, help="Number of seeds (default: 20)")
    parser.add_argument("--steps", type=int, default=STEPS, help="Simulation steps (default: 500)")
    args = parser.parse_args()
    
    STEPS = args.steps
    n_seeds = args.seeds
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("VTFF Reconnect Ablation Experiment")
    print(f"  N={NET_PARAMS['N']}, m={NET_PARAMS['m']}, p={NET_PARAMS['p']}")
    print(f"  γ={VTFF_PARAMS['gamma']}, σ²_th={VTFF_PARAMS['sigma_th']}")
    print(f"  Seeds: {n_seeds}, Steps: {STEPS}")
    print("=" * 60)
    
    all_results = []
    
    for reconnect_val in [True, False]:
        label = "reconnect=True" if reconnect_val else "reconnect=False"
        print(f"\n--- Running {label} ---")
        
        for seed_idx in tqdm(range(n_seeds), desc=label):
            seed = seed_idx + 42
            result = run_single(seed, reconnect_val)
            all_results.append(result)
    
    # Save all results to CSV
    results_df = pd.DataFrame(all_results)
    results_path = OUTPUT_DIR / "reconnect_ablation_results.csv"
    results_df.to_csv(results_path, index=False)
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    
    for reconnect_val in [True, False]:
        label = f"reconnect={'True' if reconnect_val else 'False'}"
        subset = results_df[results_df["reconnect"] == reconnect_val]
        
        gl = subset["gl_ratio"]
        nc = subset["n_communities"]
        gv = subset["global_variance"]
        ne = subset["n_edges"]
        t0 = subset["first_fission_t"].dropna()
        
        print(f"\n[{label}]")
        print(f"  G/L ratio:       {gl.mean():.2f} ± {gl.std():.2f}  (median: {gl.median():.2f})")
        print(f"  n_communities:   {nc.mean():.1f} ± {nc.std():.1f}")
        print(f"  global_variance: {gv.mean():.4f} ± {gv.std():.4f}")
        print(f"  n_edges:         {ne.mean():.0f} ± {ne.std():.0f}")
        if len(t0) > 0:
            print(f"  first_fission_t: {t0.mean():.1f} ± {t0.std():.1f}  (n={len(t0)})")
        else:
            print(f"  first_fission_t: no fission occurred")
    
    # Welch's t-test on G/L ratio
    from scipy import stats
    gl_true = results_df[results_df["reconnect"] == True]["gl_ratio"]
    gl_false = results_df[results_df["reconnect"] == False]["gl_ratio"]
    
    if len(gl_true) > 1 and len(gl_false) > 1:
        t_stat, p_val = stats.ttest_ind(gl_true, gl_false, equal_var=False)
        print(f"\n[Welch's t-test on G/L ratio]")
        print(f"  t = {t_stat:.3f}, p = {p_val:.4f}")
        if p_val > 0.05:
            print(f"  → No significant difference (p > 0.05)")
            print(f"  → Reconnect mechanism does NOT affect polarization conclusion")
        else:
            print(f"  → Significant difference (p ≤ 0.05)")
            print(f"  → BUT check if both G/L >> 1 (same order of magnitude)")
    
    print(f"\nResults saved to: {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
