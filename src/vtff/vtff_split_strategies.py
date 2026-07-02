# -*- coding: utf-8 -*-
"""Split strategies for variance-triggered fission.

The VTFF model engine owns the trigger, edge removal, and rewiring logic.
This module only decides how nodes inside one triggered component are
partitioned.
"""

from typing import Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans


NodeGroups = Optional[Tuple[List[int], List[int]]]


def _validate_groups(group_a: Iterable[int], group_b: Iterable[int]) -> NodeGroups:
    """Return two disjoint nonempty groups, or None if invalid."""
    a = [int(n) for n in group_a]
    b = [int(n) for n in group_b]
    if not a or not b:
        return None
    if set(a).intersection(b):
        return None
    return a, b


def _split_by_labels(nodes: Sequence[int], labels: Sequence[int]) -> NodeGroups:
    group_a = [int(n) for n, label in zip(nodes, labels) if int(label) == 0]
    group_b = [int(n) for n, label in zip(nodes, labels) if int(label) == 1]
    return _validate_groups(group_a, group_b)


def _kmeans_split(nodes: Sequence[int], opinions: np.ndarray) -> NodeGroups:
    if len(nodes) < 2:
        return None
    x_vals = np.asarray(opinions[list(nodes)], dtype=float).reshape(-1, 1)
    try:
        labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(x_vals)
    except Exception:
        return None
    return _split_by_labels(nodes, labels)


def _median_split(nodes: Sequence[int], opinions: np.ndarray) -> NodeGroups:
    if len(nodes) < 2:
        return None
    x_vals = np.asarray(opinions[list(nodes)], dtype=float)
    median_opinion = float(np.median(x_vals))
    labels = (x_vals >= median_opinion).astype(int)
    groups = _split_by_labels(nodes, labels)
    if groups is not None:
        return groups

    ranked = sorted((float(opinions[int(n)]), int(n)) for n in nodes)
    midpoint = len(ranked) // 2
    return _validate_groups([n for _, n in ranked[:midpoint]], [n for _, n in ranked[midpoint:]])


def _random_split(nodes: Sequence[int], rng: np.random.Generator) -> NodeGroups:
    if len(nodes) < 2:
        return None
    shuffled = [int(n) for n in rng.permutation(list(nodes))]
    midpoint = len(shuffled) // 2
    return _validate_groups(shuffled[:midpoint], shuffled[midpoint:])


def _degree_split(G: nx.Graph, nodes: Sequence[int]) -> NodeGroups:
    if len(nodes) < 2:
        return None
    ranked = sorted((int(G.degree[int(n)]), int(n)) for n in nodes)
    midpoint = len(ranked) // 2
    return _validate_groups([n for _, n in ranked[:midpoint]], [n for _, n in ranked[midpoint:]])


def _louvain_split(G: nx.Graph, seed: Optional[int]) -> NodeGroups:
    if G.number_of_nodes() < 2:
        return None
    try:
        communities = nx.community.louvain_communities(G, seed=seed)
    except Exception:
        return None

    communities = [sorted(int(n) for n in comm) for comm in communities if len(comm) > 0]
    if len(communities) < 2:
        return None
    if len(communities) == 2:
        return _validate_groups(communities[0], communities[1])

    # Merge detected communities into two size-balanced supergroups using
    # community sizes only. No opinion values are consulted here.
    bins = [[], []]
    sizes = [0, 0]
    for comm in sorted(communities, key=len, reverse=True):
        target = 0 if sizes[0] <= sizes[1] else 1
        bins[target].extend(comm)
        sizes[target] += len(comm)
    return _validate_groups(bins[0], bins[1])


def apply_split_strategy(
    G: nx.Graph,
    nodes: Sequence[int],
    opinions: np.ndarray,
    method: str,
    rng: np.random.Generator,
    seed: Optional[int] = None,
) -> NodeGroups:
    """Apply one split strategy to a triggered component.

    Parameters
    ----------
    G:
        Subgraph for the triggered component.
    nodes:
        Node IDs in the triggered component.
    opinions:
        Global opinion vector indexed by node ID.
    method:
        One of kmeans, median, random, degree, louvain.
    rng:
        Model RNG, used by the random split.
    seed:
        Reproducibility seed, used by Louvain.
    """
    component_nodes = [int(n) for n in nodes]
    if len(component_nodes) < 2:
        return None

    method_key = method.lower().replace("-", "_")
    if method_key == "kmeans":
        return _kmeans_split(component_nodes, opinions)
    if method_key == "median":
        return _median_split(component_nodes, opinions)
    if method_key == "random":
        return _random_split(component_nodes, rng)
    if method_key in {"degree", "degree_based"}:
        return _degree_split(G, component_nodes)
    if method_key in {"louvain", "community"}:
        return _louvain_split(G, seed)

    raise ValueError(f"Unknown split method: {method}")
