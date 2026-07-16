"""Baumann et al. nonlinear radicalization on a static network."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class BaumannResult:
    opinions: np.ndarray
    steps: int
    records: tuple[dict[str, float], ...]


def _binary_adjacency(graph: nx.Graph, n_nodes: int) -> csr_matrix:
    rows: list[int] = []
    columns: list[int] = []
    for source, target in graph.edges():
        u, v = int(source), int(target)
        rows.extend((u, v))
        columns.extend((v, u))
    return csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n_nodes, n_nodes))


def run_baumann(
    graph: nx.Graph,
    initial_opinions: np.ndarray,
    alpha: float,
    coupling: float,
    dt: float = 0.01,
    total_time: float = 1000.0,
    record_interval: float = 1.0,
) -> BaumannResult:
    if dt <= 0 or total_time < 0 or record_interval <= 0:
        raise ValueError("dt and record_interval must be positive; total_time must be nonnegative")
    opinions = np.asarray(initial_opinions, dtype=float).copy()
    adjacency = _binary_adjacency(graph, len(opinions))
    steps = int(round(total_time / dt))
    record_every = max(1, int(round(record_interval / dt)))
    records: list[dict[str, float]] = [
        {
            "time": 0.0,
            "global_variance": float(np.var(opinions)),
            "mean_abs_opinion": float(np.mean(np.abs(opinions))),
            "max_abs_opinion": float(np.max(np.abs(opinions))),
        }
    ]
    for step in range(1, steps + 1):
        derivative = -opinions + coupling * adjacency.dot(np.tanh(alpha * opinions))
        opinions = opinions + dt * derivative
        if step % record_every == 0 or step == steps:
            records.append(
                {
                    "time": float(step * dt),
                    "global_variance": float(np.var(opinions)),
                    "mean_abs_opinion": float(np.mean(np.abs(opinions))),
                    "max_abs_opinion": float(np.max(np.abs(opinions))),
                }
            )
    return BaumannResult(opinions, steps, tuple(records))

