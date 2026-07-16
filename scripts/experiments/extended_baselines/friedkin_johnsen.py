"""Canonical synchronous Friedkin--Johnsen baseline."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class FriedkinJohnsenResult:
    opinions: np.ndarray
    steps: int
    converged: bool
    max_delta: float


def _binary_adjacency(graph: nx.Graph, n_nodes: int) -> csr_matrix:
    rows: list[int] = []
    columns: list[int] = []
    for source, target in graph.edges():
        u, v = int(source), int(target)
        rows.extend((u, v))
        columns.extend((v, u))
    return csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n_nodes, n_nodes))


def run_friedkin_johnsen(
    graph: nx.Graph,
    initial_opinions: np.ndarray,
    stubbornness: np.ndarray,
    tol: float = 1e-6,
    max_steps: int = 500,
) -> FriedkinJohnsenResult:
    x0 = np.asarray(initial_opinions, dtype=float)
    anchoring = np.asarray(stubbornness, dtype=float)
    if x0.ndim != 1 or anchoring.shape != x0.shape:
        raise ValueError("initial_opinions and stubbornness must be equal-length vectors")
    if np.any((anchoring < 0) | (anchoring > 1)):
        raise ValueError("stubbornness must lie in [0, 1]")
    adjacency = _binary_adjacency(graph, len(x0))
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1.0, degrees, out=np.zeros_like(degrees), where=degrees > 0)
    transition = adjacency.multiply(inverse[:, None]).tocsr()
    opinions = x0.copy()
    max_delta = 0.0
    for step in range(1, max_steps + 1):
        neighbor_mean = transition.dot(opinions)
        isolated = degrees == 0
        neighbor_mean[isolated] = opinions[isolated]
        updated = anchoring * x0 + (1.0 - anchoring) * neighbor_mean
        max_delta = float(np.max(np.abs(updated - opinions))) if len(opinions) else 0.0
        opinions = updated
        if max_delta < tol:
            return FriedkinJohnsenResult(opinions, step, True, max_delta)
    return FriedkinJohnsenResult(opinions, max_steps, False, max_delta)

