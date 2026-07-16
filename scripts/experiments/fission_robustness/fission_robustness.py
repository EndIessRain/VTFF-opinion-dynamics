"""VTFF variants used by the fission-rule robustness experiments.

The production model is not modified.  This subclass preserves its opinion
dynamics and variance trigger, while replacing only the fission operation.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from vtff.model_v3_realdata import OpinionNetwork


def centrist_mass(opinions: np.ndarray) -> float:
    """Return the prespecified broad-band centrist mass: 0.25 <= x <= 0.75."""
    values = np.asarray(opinions, dtype=float)
    return float(np.mean((values >= 0.25) & (values <= 0.75)))


def _groups_from_labels(nodes: Sequence[int], labels: np.ndarray) -> list[list[int]]:
    groups = []
    for label in sorted(np.unique(labels)):
        group = [int(node) for node, value in zip(nodes, labels) if int(value) == int(label)]
        if group:
            groups.append(group)
    return groups


def choose_adaptive_groups(
    nodes: Sequence[int], opinions: np.ndarray, seed: int
) -> tuple[list[list[int]], int, float]:
    """Select k in {2, ..., 5} with the maximum valid silhouette score.

    Ties are resolved toward the smaller k, avoiding an arbitrary preference
    for extra communities.  If silhouette cannot be evaluated, the required
    binary split is used as a deterministic fallback.
    """
    node_ids = [int(node) for node in nodes]
    if len(node_ids) < 2:
        return [], 0, np.nan
    x_values = np.asarray(opinions[node_ids], dtype=float).reshape(-1, 1)
    best: tuple[float, int, list[list[int]]] | None = None
    for k in range(2, min(5, len(node_ids) - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x_values)
        if len(np.unique(labels)) != k:
            continue
        score = float(silhouette_score(x_values, labels))
        groups = _groups_from_labels(node_ids, labels)
        candidate = (score, k, groups)
        if best is None or score > best[0] + 1e-12:
            best = candidate
    if best is not None:
        return best[2], best[1], best[0]

    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(x_values)
    return _groups_from_labels(node_ids, labels), 2, np.nan


class RobustFissionOpinionNetwork(OpinionNetwork):
    """OpinionNetwork with partial-cut and adaptive-k fission alternatives."""

    def __init__(
        self,
        *args,
        p_cut: float = 1.0,
        adaptive_k: bool = False,
        **kwargs,
    ) -> None:
        if not 0.0 <= p_cut <= 1.0:
            raise ValueError("p_cut must be within [0, 1]")
        self.p_cut = float(p_cut)
        self.adaptive_k = bool(adaptive_k)
        self.fission_event_history: list[dict[str, float | int]] = []
        self._previous_partition_groups: list[set[int]] | None = None
        super().__init__(*args, **kwargs)

    def apply_partial_cut(self, groups: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
        """Independently remove cross-group edges with probability ``p_cut``."""
        node_to_group = {
            int(node): group_index
            for group_index, group in enumerate(groups)
            for node in group
        }
        component_nodes = list(node_to_group)
        edges_to_remove: list[tuple[int, int]] = []
        for u, v in self.G.subgraph(component_nodes).edges():
            if node_to_group[int(u)] == node_to_group[int(v)]:
                continue
            # Preserve the original model's random-number stream at p_cut=1:
            # complete dissociation is deterministic in the baseline engine.
            if self.p_cut >= 1.0 or self.rng.random() < self.p_cut:
                edges_to_remove.append((int(u), int(v)))
        self.G.remove_edges_from(edges_to_remove)
        return edges_to_remove

    def _add_internal_edges(self, group_nodes: Sequence[int], target: int) -> int:
        """Add up to ``target`` missing intra-group edges without self-loops."""
        group = [int(node) for node in group_nodes]
        if len(group) < 2 or target <= 0:
            return 0
        added = 0
        attempts = 0
        while added < target and attempts < target * 20:
            attempts += 1
            u, v = (int(value) for value in self.rng.choice(group, size=2, replace=False))
            if not self.G.has_edge(u, v):
                self.G.add_edge(u, v)
                added += 1
        return added

    @staticmethod
    def _equal_edge_targets(n_removed: int, n_groups: int) -> list[int]:
        """Integer L/k allocation that conserves all removed edges."""
        quotient, remainder = divmod(int(n_removed), int(n_groups))
        return [quotient + int(index < remainder) for index in range(n_groups)]

    @staticmethod
    def _partition_similarity(
        previous: list[set[int]] | None, current: list[set[int]]
    ) -> float:
        """Greedy mean best-match Jaccard between adjacent triggered partitions."""
        if not previous:
            return np.nan
        candidates = []
        for previous_index, previous_group in enumerate(previous):
            for current_index, current_group in enumerate(current):
                union = previous_group | current_group
                score = len(previous_group & current_group) / len(union) if union else 0.0
                candidates.append((score, previous_index, current_index))
        matched = []
        used_previous = set()
        used_current = set()
        for score, previous_index, current_index in sorted(
            candidates, key=lambda item: (-item[0], item[1], item[2])
        ):
            if previous_index not in used_previous and current_index not in used_current:
                matched.append(score)
                used_previous.add(previous_index)
                used_current.add(current_index)
        return float(np.mean(matched)) if matched else 0.0

    def _split_community(self, comp_nodes: list[int]) -> bool:
        if len(comp_nodes) < 2:
            return False
        if self.adaptive_k:
            groups, selected_k, silhouette = choose_adaptive_groups(
                comp_nodes, self.opinions, self.seed if self.seed is not None else 42
            )
        else:
            values = np.asarray(self.opinions[comp_nodes], dtype=float).reshape(-1, 1)
            labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(values)
            groups = _groups_from_labels(comp_nodes, labels)
            selected_k, silhouette = 2, np.nan
        if len(groups) < 2:
            return False

        node_to_group = {
            int(node): group_index
            for group_index, group in enumerate(groups)
            for node in group
        }
        cross_group_edges_before = sum(
            int(node_to_group[int(u)] != node_to_group[int(v)])
            for u, v in self.G.subgraph(comp_nodes).edges()
        )
        partition_jaccard = self._partition_similarity(
            self._previous_partition_groups,
            [set(int(node) for node in group) for group in groups],
        )
        removed_edges = self.apply_partial_cut(groups)
        if not removed_edges:
            return False

        # B1's k=2 anchor uses the same L_removed/2 rule as the original
        # model.  For k>2, integer remainders are distributed deterministically
        # so the number of compensatory edges equals L_removed.
        if self.reconnect:
            if len(groups) == 2:
                targets = [len(removed_edges) // 2, len(removed_edges) // 2]
            else:
                targets = self._equal_edge_targets(len(removed_edges), len(groups))
            for group, target in zip(groups, targets):
                self._add_internal_edges(group, target)

        for group in groups:
            self._reconnect_fragments(list(group))

        self.fission_event_history.append(
            {
                "step": int(self.t),
                "selected_k": int(selected_k),
                "silhouette": float(silhouette),
                "removed_cross_edges": int(len(removed_edges)),
                "cross_group_edges_before": int(cross_group_edges_before),
                "partition_jaccard": float(partition_jaccard),
                "p_cut": float(self.p_cut),
            }
        )
        self._previous_partition_groups = [set(int(node) for node in group) for group in groups]
        return True


def selected_k_values(history: Iterable[dict[str, float | int]]) -> list[int]:
    """Extract selected k values from a run's fission history."""
    return [int(event["selected_k"]) for event in history]
