"""Reusable metrics and partition diagnostics for fission robustness."""

from __future__ import annotations

import random
from typing import Sequence

import igraph as ig
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans


def centrist_mass(opinions: np.ndarray, lower: float, upper: float) -> float:
    values = np.asarray(opinions, dtype=float)
    return float(np.mean((values >= lower) & (values <= upper)))


def kmeans_groups(nodes: Sequence[int], opinions: np.ndarray, seed: int = 0) -> list[set[int]]:
    node_ids = [int(node) for node in nodes]
    if len(node_ids) < 2:
        return [set(node_ids)]
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(
        np.asarray(opinions[node_ids], dtype=float).reshape(-1, 1)
    )
    return [{node for node, label in zip(node_ids, labels) if label == target} for target in (0, 1)]


def cross_group_edge_count(graph: nx.Graph, groups: Sequence[set[int]]) -> int:
    group_by_node = {int(node): index for index, group in enumerate(groups) for node in group}
    return sum(
        int(group_by_node.get(int(source)) != group_by_node.get(int(target)))
        for source, target in graph.edges()
        if source in group_by_node and target in group_by_node
    )


def partition_similarity(earlier: Sequence[set[int]], later: Sequence[set[int]]) -> float:
    """Mean best one-to-one Jaccard similarity, invariant to label ordering."""
    if not earlier or not later:
        return np.nan
    candidates = []
    for earlier_index, earlier_group in enumerate(earlier):
        for later_index, later_group in enumerate(later):
            union = earlier_group | later_group
            score = len(earlier_group & later_group) / len(union) if union else 0.0
            candidates.append((score, earlier_index, later_index))
    used_earlier: set[int] = set()
    used_later: set[int] = set()
    matches = []
    for score, earlier_index, later_index in sorted(candidates, key=lambda item: -item[0]):
        if earlier_index not in used_earlier and later_index not in used_later:
            matches.append(score)
            used_earlier.add(earlier_index)
            used_later.add(later_index)
    return float(np.mean(matches)) if matches else np.nan


def leiden_meso_metrics(graph: nx.Graph, opinions: np.ndarray, resolution: float, seed: int) -> dict[str, float | int]:
    """Compute Leiden-community local variance and its G/L ratio."""
    nodes = sorted(int(node) for node in graph.nodes())
    global_variance = float(np.var(opinions[nodes])) if nodes else np.nan
    if not nodes:
        return {
            "global_variance": np.nan,
            "local_variance_meso": np.nan,
            "gl_ratio_meso": np.nan,
            "leiden_modularity": np.nan,
            "n_meso_communities": 0,
        }
    positions = {node: index for index, node in enumerate(nodes)}
    edges = [(positions[int(source)], positions[int(target)]) for source, target in graph.edges()]
    weights = [float(graph[source][target].get("weight", 1.0)) for source, target in graph.edges()]
    if not edges:
        membership = list(range(len(nodes)))
        modularity = 0.0
    else:
        ig.set_random_number_generator(random.Random(seed))
        igraph = ig.Graph(n=len(nodes), edges=edges, directed=False)
        igraph.es["weight"] = weights
        partition = igraph.community_leiden(
            objective_function="modularity", weights="weight", resolution=resolution, n_iterations=-1
        )
        membership = list(partition.membership)
        modularity = float(igraph.modularity(membership, weights="weight"))
    communities: dict[int, list[int]] = {}
    for node, label in zip(nodes, membership):
        communities.setdefault(int(label), []).append(node)
    weighted_sum = sum(len(group) * float(np.var(opinions[group])) for group in communities.values())
    local_variance = float(weighted_sum / len(nodes))
    return {
        "global_variance": global_variance,
        "local_variance_meso": local_variance,
        "gl_ratio_meso": float(global_variance / max(local_variance, 1e-6)),
        "leiden_modularity": modularity,
        "n_meso_communities": int(len(communities)),
    }
