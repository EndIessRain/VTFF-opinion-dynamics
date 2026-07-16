"""Dataset loaders for the extended-baseline comparison.

Loads the same processed networks and initial conditions used by the VTFF
main-matrix experiments, relabelled to integer node ids 0..N-1.

Real datasets: reddit2016, reddit2015, covid  (fixed x0 -> deterministic
models need only one effective seed).
Synthetic: Holme-Kim, regenerated per seed exactly as
scripts/experiments/run_experiment_matrix.py::generate_synthetic_data
(default init: x0 ~ clip(N(0.5, 0.15^2), 0, 1), S ~ U[0,1]).
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import os
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("VTFF_DATA_ROOT", REPO_ROOT / "data" / "processed"))

REAL_DATASETS = ("reddit2016", "reddit2015", "covid")
ALL_DATASETS = REAL_DATASETS + ("synthetic_hk",)


def load_real(name: str, data_root: Path | None = None):
    root = Path(data_root) if data_root is not None else DATA_ROOT
    nodes = pd.read_csv(root / name / "nodes.csv")
    edges = pd.read_csv(root / name / "edges.csv")
    node_ids = {str(n): i for i, n in enumerate(nodes["node"].astype(str))}
    g = nx.Graph()
    g.add_nodes_from(range(len(node_ids)))
    for s, t in zip(edges["source"].astype(str), edges["target"].astype(str)):
        u, v = node_ids.get(s), node_ids.get(t)
        if u is None or v is None or u == v:
            continue
        g.add_edge(u, v)
    x0 = nodes["x0"].to_numpy(dtype=float)
    stubbornness = nodes["S"].to_numpy(dtype=float)
    return g, x0, stubbornness


def load_synthetic(seed: int, n: int = 1000, m: int = 4, p: float = 0.3):
    rng = np.random.default_rng(seed)
    g = nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)
    x0 = np.clip(rng.normal(0.5, 0.15, n), 0.0, 1.0)
    stubbornness = rng.uniform(0, 1, n)
    return g, x0, stubbornness


def load(name: str, seed: int = 0, data_root: Path | None = None):
    if name == "synthetic_hk":
        return load_synthetic(seed)
    if name in REAL_DATASETS:
        return load_real(name, data_root=data_root)
    raise ValueError(f"unknown dataset {name}")
