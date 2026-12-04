# -*- coding: utf-8 -*-
"""
run_experiment_matrix.py
------------------------
Systematic experiment runner for 4 datasets × 5 models comparison.

Datasets:
- reddit2016: Real Reddit data from 2016 US election period
- reddit2015: Real Reddit data from 2015 H1
- covid: COVID-19 vaccine stance Twitter data (Poddar et al. ICWSM 2022)
- synthetic_hk: Holme-Kim synthetic network

Models:
- DW: Deffuant-Weisbuch bounded confidence model
- HK: Hegselmann-Krause consensus model
- HN: Holme-Newman coevolution model
- KB: Kozma-Barrat adaptive bounded confidence model
- VTFF: Variance-Triggered Fission and Fusion model
Updates (v2):
- VTFF γ calibrated by dataset average degree: γ_real = γ_synth × (⟨k⟩_real / ⟨k⟩_synth)
- refractory_steps=0 (disabled, γ calibration handles cascade prevention)
- Opinions recorded every 10 steps as comma-separated string in CSV
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

# Import models
from vtff.classical_models import (
    DeffuantModel,
    HegselmannKrauseModel,
    HolmeNewmanModel,
    KozmaBarratModel,
)
from vtff.model_v3_realdata import OpinionNetwork as VTFFModel


# =============================================================================
# Constants
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT
OUTPUT_DIR = REPO_ROOT / "outputs" / "matrix"

# Baseline average degree for synthetic Holme-Kim network (N=1000, m=4)
BASELINE_AVG_DEGREE = 8.0
BASELINE_GAMMA = 0.35

# Classical model parameters (literature standard values, same for all datasets)
CLASSICAL_MODEL_PARAMS = {
    "DW": {"epsilon": 0.2, "mu": 0.5},
    "HK": {"epsilon": 0.2},
    "HN": {"phi": 0.5, "G_opinions": 10},
    "KB": {"epsilon": 0.3, "phi": 0.5, "mu": 0.5},
}

VTFF_PARAMS_BY_DATASET = {
    "synthetic_hk": {
        "gamma": 0.30,  # Baseline γ for ⟨k⟩≈8.0
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
    "reddit2016": {
        "gamma": 0.55,  # γ = 0.30 × (13.5/8.0) ≈ 0.50, use 0.55
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
    "reddit2015": {
        "gamma": 0.4,  # Auto-calibrate based on actual ⟨k⟩
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
    "covid": {
        "gamma": "auto",   # Auto-calibrate based on average degree
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
    "bluesky2024_backbone": {
        "gamma": 0.6779669762641899,  # density-normalized: 0.35 * (15.496/8.0)
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
}

# Dataset paths
DATASET_PATHS = {
    "reddit2016": {
        "nodes": REPO_ROOT / "data" / "processed" / "reddit2016" / "nodes.csv",
        "edges": REPO_ROOT / "data" / "processed" / "reddit2016" / "edges.csv",
    },
    "reddit2015": {
        "nodes": REPO_ROOT / "data" / "processed" / "reddit2015" / "nodes.csv",
        "edges": REPO_ROOT / "data" / "processed" / "reddit2015" / "edges.csv",
    },
    "covid": {
        "nodes": REPO_ROOT / "data" / "processed" / "covid" / "nodes.csv",
        "edges": REPO_ROOT / "data" / "processed" / "covid" / "edges.csv",
    },
    "bluesky2024_backbone": {
        "nodes": REPO_ROOT / "data" / "processed" / "bluesky2024_backbone" / "nodes.csv",
        "edges": REPO_ROOT / "data" / "processed" / "bluesky2024_backbone" / "edges.csv",
    },
}

MODEL_REGISTRY = {
    "DW": DeffuantModel,
    "HK": HegselmannKrauseModel,
    "HN": HolmeNewmanModel,
    "KB": KozmaBarratModel,
    "VTFF": VTFFModel,
}


# =============================================================================
# Helper Functions
# =============================================================================

def get_output_subdir(
    dataset: str,
    model_name: str,
    split_method: str = "kmeans",
    init_type: str = "default",
) -> Path:
    """Return output folder for one dataset-model combination."""
    suffix = ""
    # Add suffix if using median split for VTFF
    if model_name == "VTFF" and split_method == "median":
        suffix += f"_{split_method}"
    # Add init suffix for synthetic experiments
    if dataset == "synthetic_hk":
        suffix += f"_init{init_type}"
    subdir = OUTPUT_DIR / f"{dataset}_{model_name}{suffix}"
    subdir.mkdir(parents=True, exist_ok=True)
    return subdir

def compute_avg_degree_from_edges(edges_df: pd.DataFrame, nodes_df: pd.DataFrame) -> float:
    """Compute average degree from edge DataFrame."""
    # Build graph to compute degree
    G = nx.Graph()
    node_set = set(nodes_df['node'].tolist())
    G.add_nodes_from(range(len(node_set)))
    
    node_to_idx = {n: i for i, n in enumerate(nodes_df['node'].tolist())}
    
    for _, row in edges_df.iterrows():
        u_name, v_name = row['source'], row['target']
        if u_name in node_to_idx and v_name in node_to_idx:
            u, v = node_to_idx[u_name], node_to_idx[v_name]
            if u != v:
                G.add_edge(u, v)
    
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    avg_degree = 2.0 * n_edges / n_nodes if n_nodes > 0 else 0.0
    return avg_degree


def calibrate_gamma(avg_degree: float) -> float:
    """Calibrate γ based on average degree: γ_real = γ_synth × (⟨k⟩_real / ⟨k⟩_synth)."""
    return BASELINE_GAMMA * (avg_degree / BASELINE_AVG_DEGREE)


def get_vtff_params(dataset: str, nodes_df: pd.DataFrame = None, edges_df: pd.DataFrame = None) -> Dict:
    """Get VTFF parameters for specific dataset, with auto-calibration if needed."""
    params = VTFF_PARAMS_BY_DATASET[dataset].copy()
    
    if params["gamma"] == "auto":
        if nodes_df is None or edges_df is None:
            raise ValueError(f"Auto gamma calibration requires nodes_df and edges_df for {dataset}")
        avg_degree = compute_avg_degree_from_edges(edges_df, nodes_df)
        params["gamma"] = calibrate_gamma(avg_degree)
        print(f"[γ Auto-Calibration] {dataset}: ⟨k⟩={avg_degree:.2f} → γ={params['gamma']:.4f}")
    
    return params


# =============================================================================
# Data Loading Functions
# =============================================================================

def load_real_data(dataset: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load real dataset (reddit2016 or reddit2015)."""
    paths = DATASET_PATHS[dataset]
    nodes_df = pd.read_csv(paths["nodes"])
    edges_df = pd.read_csv(paths["edges"])
    return nodes_df, edges_df


def generate_synthetic_data(
    n: int = 1000,
    m: int = 4,
    p: float = 0.3,
    init_type: str = "default",
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, nx.Graph]:
    """Generate Holme-Kim synthetic network with specified initial opinions."""
    rng = np.random.default_rng(seed)
    
    # Generate Holme-Kim network
    G = nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)
    
    # Generate initial opinions based on init_type
    if init_type == "default":
        x0 = rng.normal(0.5, 0.15, n)
        x0 = np.clip(x0, 0.0, 1.0)
    elif init_type == "uniform":
        x0 = rng.uniform(0, 1, n)
    elif init_type == "bimodal":
        x0 = rng.beta(0.5, 0.5, n)
    else:
        raise ValueError(f"Unknown init type: {init_type}")
    
    # Generate S ~ U[0, 1]
    S = rng.uniform(0, 1, n)
    
    # Generate Omega ~ Beta(2, 2)
    Omega = rng.beta(2, 2, n)
    
    # Build DataFrames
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
    
    return nodes_df, edges_df, G


# =============================================================================
# Model Factory Functions
# =============================================================================

def create_classical_model(
    model_name: str,
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    seed: int,
) -> object:
    """Create classical model (DW/HK/HN/KB) from real data."""
    model_cls = MODEL_REGISTRY[model_name]
    params = CLASSICAL_MODEL_PARAMS[model_name].copy()
    params["seed"] = seed
    
    # Write temporary CSV files for from_real_data
    tmp_nodes = OUTPUT_DIR / f"_tmp_nodes_{seed}.csv"
    tmp_edges = OUTPUT_DIR / f"_tmp_edges_{seed}.csv"
    
    # Ensure required columns exist
    nodes_out = nodes_df[["node", "x0"]].copy()
    edges_out = edges_df[["source", "target"]].copy()
    if "weight" in edges_df.columns:
        edges_out["weight"] = edges_df["weight"]
    
    nodes_out.to_csv(tmp_nodes, index=False)
    edges_out.to_csv(tmp_edges, index=False)
    
    try:
        model = model_cls.from_real_data(
            edges_csv=str(tmp_edges),
            nodes_csv=str(tmp_nodes),
            **params
        )
    finally:
        # Cleanup temp files
        if tmp_nodes.exists():
            os.remove(tmp_nodes)
        if tmp_edges.exists():
            os.remove(tmp_edges)
    
    return model


def create_vtff_model(
    dataset: str,
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    seed: int,
    split_method: str = "kmeans",
) -> VTFFModel:
    """Create VTFF model from real data with dataset-specific γ calibration."""
    # Get VTFF params for this dataset (handles auto-calibration)
    params = get_vtff_params(dataset, nodes_df, edges_df)
    
    # Write temporary CSV files
    tmp_nodes = OUTPUT_DIR / f"_tmp_vtff_nodes_{seed}.csv"
    tmp_edges = OUTPUT_DIR / f"_tmp_vtff_edges_{seed}.csv"
    
    # Ensure all required columns exist for VTFF
    nodes_out = nodes_df[["node", "x0", "S", "Omega"]].copy()
    edges_out = edges_df[["source", "target"]].copy()
    if "weight" in edges_df.columns:
        edges_out["weight"] = edges_df["weight"]
    if "neg_cnt" in edges_df.columns:
        edges_out["neg_cnt"] = edges_df["neg_cnt"]
    
    nodes_out.to_csv(tmp_nodes, index=False)
    edges_out.to_csv(tmp_edges, index=False)
    
    try:
        model = VTFFModel.from_real_data(
            edges_csv=str(tmp_edges),
            nodes_csv=str(tmp_nodes),
            epsilon=0.5,  # Default, not critical for VTFF dynamics
            mu=0.3,
            fission_interval=params["tau_struct"],
            min_cluster_size=15,
            refractory_steps=0,  # Disabled: γ calibration handles cascade prevention
            split_method=split_method,  # Pass split method ("kmeans" or "median")
            auto_correct=False,  # Don't auto-correct, use data as-is
            verbose=False,
            seed=seed,
        )
    finally:
        if tmp_nodes.exists():
            os.remove(tmp_nodes)
        if tmp_edges.exists():
            os.remove(tmp_edges)
    
    # Store calibrated params for later use in step()
    model._vtff_params = params
    return model


def create_synthetic_model(
    model_name: str,
    init_type: str,
    seed: int,
    split_method: str = "kmeans",
    n: int = 1000,
) -> object:
    """Create model with synthetic Holme-Kim network."""
    nodes_df, edges_df, G = generate_synthetic_data(
        n=n, m=4, p=0.3, init_type=init_type, seed=seed
    )
    
    if model_name == "VTFF":
        return create_vtff_model("synthetic_hk", nodes_df, edges_df, seed, split_method)
    else:
        return create_classical_model(model_name, nodes_df, edges_df, seed)


# =============================================================================
# Metrics Calculation
# =============================================================================

def compute_metrics(model, model_name: str) -> Dict:
    """Compute standardized metrics from model state."""
    if model_name == "VTFF":
        metrics = model.get_metrics()
        return {
            "step": metrics["step"],
            "global_variance": metrics["global_variance"],
            "local_variance": metrics["local_variance"],
            "n_communities": metrics["n_communities"],
            "n_edges": metrics["n_edges"],
        }
    else:
        # Classical models
        metrics = model.get_metrics()
        return {
            "step": metrics["step"],
            "global_variance": metrics["global_variance"],
            "local_variance": metrics["local_variance"],
            "n_communities": metrics.get("n_communities", metrics.get("n_clusters", 1)),
            "n_edges": metrics["n_edges"],
        }


def get_opinions(model, model_name: str) -> np.ndarray:
    """Get current opinions array from model."""
    return model.opinions.copy()


# =============================================================================
# Simulation Runner
# =============================================================================

def opinions_to_string(opinions: np.ndarray) -> str:
    """Convert opinions array to semicolon-separated string (avoid CSV comma conflict)."""
    return ";".join(f"{x:.6f}" for x in opinions)


def run_single_experiment(
    dataset: str,
    model_name: str,
    seed: int,
    steps: int,
    init_type: str = "default",
    split_method: str = "kmeans",
    opinion_interval: int = 10,
) -> pd.DataFrame:
    """
    Run single experiment and return metrics DataFrame with embedded opinions.
    
    Returns:
        metrics_df: DataFrame with columns [step, global_variance, local_variance, 
                    n_communities, n_edges, opinions]
                    opinions is recorded every opinion_interval steps as comma-separated string
    """
    # Create model based on dataset
    if dataset == "synthetic_hk":
        model = create_synthetic_model(model_name, init_type, seed, split_method)
    else:
        nodes_df, edges_df = load_real_data(dataset)
        if model_name == "VTFF":
            model = create_vtff_model(dataset, nodes_df, edges_df, seed, split_method)
        else:
            model = create_classical_model(model_name, nodes_df, edges_df, seed)
    
    # Initialize storage
    metrics_list = []
    
    # Record initial state (t=0)
    initial_metrics = compute_metrics(model, model_name)
    initial_metrics["step"] = 0
    initial_metrics["opinions"] = opinions_to_string(get_opinions(model, model_name))
    metrics_list.append(initial_metrics)
    
    # Get VTFF params for stepping (stored in model for VTFF)
    if model_name == "VTFF":
        vtff_params = model._vtff_params
    
    # Run simulation
    for t in range(1, steps + 1):
        # Step model
        if model_name == "VTFF":
            model.step(
                gamma=vtff_params["gamma"],
                p_media=vtff_params["p_media"],
                G_signal=vtff_params["G_signal"],
                sigma_th=vtff_params["sigma_th"],
                lambda_tanh=vtff_params["lambda_tanh"],
            )
        else:
            model.step()
        
        # Record metrics
        metrics = compute_metrics(model, model_name)
        
        # Record opinions every opinion_interval steps
        if t % opinion_interval == 0:
            metrics["opinions"] = opinions_to_string(get_opinions(model, model_name))
        else:
            metrics["opinions"] = ""
        
        metrics_list.append(metrics)
    
    metrics_df = pd.DataFrame(metrics_list)
    return metrics_df


def run_experiment_batch(
    dataset: str,
    model_name: str,
    seeds: int,
    steps: int,
    init_type: str = "default",
    split_method: str = "kmeans",
) -> None:
    """Run batch of experiments for given dataset and model (serial version)."""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset} | Model: {model_name} | Seeds: {seeds} | Steps: {steps}")
    if model_name == "VTFF" and split_method != "kmeans":
        print(f"Split method: {split_method}")
    print(f"{'='*60}")
    
    # Create output subdirectory per dataset-model
    output_subdir = get_output_subdir(dataset, model_name, split_method, init_type)
    
    for seed_idx in tqdm(range(seeds), desc=f"{dataset}_{model_name}"):
        seed = seed_idx + 42  # Start from seed 42 for reproducibility
        
        # Run experiment
        metrics_df = run_single_experiment(
            dataset=dataset,
            model_name=model_name,
            seed=seed,
            steps=steps,
            init_type=init_type,
            split_method=split_method,
            opinion_interval=10,  # Record opinions every 10 steps
        )
        
        # Save metrics CSV with proper quoting to handle long opinions strings
        metrics_path = output_subdir / f"seed{seed_idx}.csv"
        metrics_df.to_csv(metrics_path, index=False, quoting=csv.QUOTE_NONNUMERIC)
    
    print(f"✓ Completed: {dataset}_{model_name}")


# =============================================================================
# Parallel Execution Support
# =============================================================================

def _run_single_task(task: Dict) -> str:
    """Worker function for parallel execution. Returns status message."""
    dataset = task["dataset"]
    model_name = task["model_name"]
    seed_idx = task["seed_idx"]
    seed = task["seed"]
    steps = task["steps"]
    init_type = task["init_type"]
    split_method = task["split_method"]
    output_subdir = task["output_subdir"]
    
    try:
        metrics_df = run_single_experiment(
            dataset=dataset,
            model_name=model_name,
            seed=seed,
            steps=steps,
            init_type=init_type,
            split_method=split_method,
            opinion_interval=10,
        )
        
        metrics_path = Path(output_subdir) / f"seed{seed_idx}.csv"
        metrics_df.to_csv(metrics_path, index=False, quoting=csv.QUOTE_NONNUMERIC)
        return f"✓ {dataset}_{model_name}_seed{seed_idx}"
    except Exception as e:
        return f"✗ {dataset}_{model_name}_seed{seed_idx}: {e}"


def build_task_list(
    datasets: List[str],
    models: List[str],
    seeds: int,
    steps: int,
    init_type: str,
    split_method: str,
 ) -> List[Dict]:
    """Build task list for arbitrary dataset-model selections."""
    # Create root output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    tasks = []
    for dataset in datasets:
        for model_name in models:
            output_subdir = get_output_subdir(dataset, model_name, split_method, init_type)
            for seed_idx in range(seeds):
                tasks.append({
                    "dataset": dataset,
                    "model_name": model_name,
                    "seed_idx": seed_idx,
                    "seed": seed_idx + 42,
                    "steps": steps,
                    "init_type": init_type,
                    "split_method": split_method,
                    "output_subdir": str(output_subdir),
                })

    return tasks


def run_tasks_parallel(tasks: List[Dict], n_workers: int = 12) -> None:
    """Run pre-built tasks in parallel using multiprocessing."""
    total_tasks = len(tasks)
    if total_tasks == 0:
        print("No tasks to run.")
        return
    
    print(f"\n{'='*60}")
    print(f"Parallel Execution: {total_tasks} tasks on {n_workers} workers")
    print(f"{'='*60}")
    
    completed = 0
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_run_single_task, task): task for task in tasks}
        
        with tqdm(total=total_tasks, desc="Total Progress") as pbar:
            for future in as_completed(futures):
                result = future.result()
                completed += 1
                pbar.update(1)
                # Only print errors
                if result.startswith("✗"):
                    tqdm.write(result)
    
    print(f"\n✓ All {total_tasks} tasks completed!")


def run_all_parallel(
    datasets: List[str],
    models: List[str],
    seeds: int,
    steps: int,
    init_type: str,
    split_method: str,
    n_workers: int = 12,
) -> None:
    """Run all experiments in parallel using multiprocessing."""
    tasks = build_task_list(
        datasets=datasets,
        models=models,
        seeds=seeds,
        steps=steps,
        init_type=init_type,
        split_method=split_method,
    )
    run_tasks_parallel(tasks=tasks, n_workers=n_workers)


def run_selection_serial(
    datasets: List[str],
    models: List[str],
    seeds: int,
    steps: int,
    init_type: str,
    split_method: str,
) -> None:
    """Run selected dataset-model combinations serially."""
    for dataset in datasets:
        for model_name in models:
            run_experiment_batch(
                dataset=dataset,
                model_name=model_name,
                seeds=seeds,
                steps=steps,
                init_type=init_type,
                split_method=split_method,
            )


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run experiment matrix for opinion dynamics models"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["reddit2016", "reddit2015", "covid", "synthetic_hk"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["DW", "HK", "HN", "KB", "VTFF"],
        help="Model to run",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=20,
        help="Number of random seeds (default: 20)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Number of simulation steps (default: 500)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["kmeans", "median"],
        default="kmeans",
        help="Split method for VTFF (default: kmeans)",
    )
    parser.add_argument(
        "--init",
        type=str,
        choices=["default", "uniform", "bimodal"],
        default="default",
        help="Initial opinion distribution for synthetic (default: N(0.5, 0.15²))",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 4 datasets × 5 models = 20 combinations",
    )
    parser.add_argument(
        "--all_models",
        action="store_true",
        help="Run all 5 models for the specified dataset",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=0,
        metavar="N",
        help="Number of parallel workers (0=serial, default: 0). Recommended: 12-20 for 32-core CPU",
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.all_models and args.dataset is None:
        parser.error("--all_models requires --dataset")
    if args.all_models and args.model is not None:
        parser.error("Do not provide --model when using --all_models")
    if not args.all and not args.all_models and (args.dataset is None or args.model is None):
        parser.error("Use one mode: --all, or --dataset + --all_models, or --dataset + --model")
    
    print("\n" + "=" * 60)
    print("Opinion Dynamics Experiment Matrix Runner")
    print("=" * 60)
    
    if args.all:
        datasets = ["reddit2016", "reddit2015", "covid", "synthetic_hk"]
        models = ["DW", "HK", "HN", "KB", "VTFF"]
    elif args.all_models:
        datasets = [args.dataset]
        models = ["DW", "HK", "HN", "KB", "VTFF"]
    else:
        datasets = [args.dataset]
        models = [args.model]

    if args.parallel > 0:
        tasks = build_task_list(
            datasets=datasets,
            models=models,
            seeds=args.seeds,
            steps=args.steps,
            init_type=args.init,
            split_method=args.split,
        )
        run_tasks_parallel(tasks=tasks, n_workers=args.parallel)
    else:
        run_selection_serial(
            datasets=datasets,
            models=models,
            seeds=args.seeds,
            steps=args.steps,
            init_type=args.init,
            split_method=args.split,
        )
    
    print("\n" + "=" * 60)
    print("All experiments completed!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
