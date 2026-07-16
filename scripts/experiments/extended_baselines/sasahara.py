"""Individual unfollow and random/recommendation reconnection baseline."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class ActivationEvent:
    node: int
    rewired: bool
    removed_neighbor: int | None = None
    added_neighbor: int | None = None


@dataclass(frozen=True)
class SasaharaResult:
    opinions: np.ndarray
    graph: nx.Graph
    steps: int
    cumulative_rewires: int
    t0_five_percent: int | None
    records: tuple[dict[str, float | int], ...]


class SasaharaModel:
    def __init__(
        self,
        graph: nx.Graph,
        opinions: np.ndarray,
        epsilon: float,
        q: float,
        mode: str,
        mu: float = 0.5,
        seed: int = 0,
        recommendation_candidates: int = 50,
    ) -> None:
        if mode not in {"random", "recommendation", "rec"}:
            raise ValueError("mode must be 'random' or 'recommendation'/'rec'")
        if not 0 <= q <= 1 or not 0 <= mu <= 1 or epsilon < 0:
            raise ValueError("q and mu must lie in [0,1], epsilon must be nonnegative")
        self.graph = nx.Graph()
        self.graph.add_nodes_from(int(node) for node in graph.nodes())
        self.graph.add_edges_from((int(source), int(target)) for source, target in graph.edges())
        self.opinions = np.asarray(opinions, dtype=float).copy()
        self.epsilon = float(epsilon)
        self.q = float(q)
        self.mode = "recommendation" if mode == "rec" else mode
        self.mu = float(mu)
        self.rng = np.random.default_rng(seed)
        self.recommendation_candidates = int(recommendation_candidates)
        self.initial_edges = self.graph.number_of_edges()
        self.cumulative_rewires = 0
        self.t0_five_percent: int | None = None
        self.current_step = 0

    def _valid_candidate(self, node: int, candidate: int) -> bool:
        return candidate != node and not self.graph.has_edge(node, candidate)

    def _random_candidate(self, node: int) -> int | None:
        n_nodes = len(self.opinions)
        for _ in range(max(20, 4 * n_nodes)):
            candidate = int(self.rng.integers(0, n_nodes))
            if self._valid_candidate(node, candidate):
                return candidate
        available = [candidate for candidate in range(n_nodes) if self._valid_candidate(node, candidate)]
        return int(self.rng.choice(available)) if available else None

    def _recommended_candidate(self, node: int) -> int | None:
        n_nodes = len(self.opinions)
        available_count = n_nodes - 1 - self.graph.degree(node)
        if available_count <= 0:
            return None
        target_size = min(self.recommendation_candidates, available_count)
        candidates: set[int] = set()
        attempts = 0
        while len(candidates) < target_size and attempts < max(100, target_size * 30):
            attempts += 1
            candidate = int(self.rng.integers(0, n_nodes))
            if self._valid_candidate(node, candidate):
                candidates.add(candidate)
        if len(candidates) < target_size:
            remaining = [
                candidate for candidate in range(n_nodes)
                if self._valid_candidate(node, candidate) and candidate not in candidates
            ]
            self.rng.shuffle(remaining)
            candidates.update(remaining[: target_size - len(candidates)])
        return min(candidates, key=lambda candidate: (abs(self.opinions[node] - self.opinions[candidate]), candidate))

    def activate(self, node: int) -> ActivationEvent:
        node = int(node)
        neighbors = np.fromiter((int(value) for value in self.graph.neighbors(node)), dtype=int)
        if len(neighbors):
            compatible = neighbors[np.abs(self.opinions[node] - self.opinions[neighbors]) < self.epsilon]
            if len(compatible):
                self.opinions[node] += self.mu * float(
                    np.mean(self.opinions[compatible] - self.opinions[node])
                )
        neighbors = np.fromiter((int(value) for value in self.graph.neighbors(node)), dtype=int)
        discordant = neighbors[np.abs(self.opinions[node] - self.opinions[neighbors]) >= self.epsilon]
        if not len(discordant) or self.rng.random() >= self.q:
            return ActivationEvent(node=node, rewired=False)
        removed = int(self.rng.choice(discordant))
        self.graph.remove_edge(node, removed)
        added = (
            self._random_candidate(node)
            if self.mode == "random"
            else self._recommended_candidate(node)
        )
        if added is None:
            self.graph.add_edge(node, removed)
            return ActivationEvent(node=node, rewired=False)
        self.graph.add_edge(node, added)
        self.cumulative_rewires += 1
        threshold = int(np.ceil(0.05 * self.initial_edges))
        if self.t0_five_percent is None and self.cumulative_rewires >= threshold:
            self.t0_five_percent = self.current_step
        return ActivationEvent(node=node, rewired=True, removed_neighbor=removed, added_neighbor=added)

    def step(self) -> list[ActivationEvent]:
        self.current_step += 1
        events = [self.activate(int(node)) for node in self.rng.permutation(len(self.opinions))]
        return events

    def run(self, steps: int = 500, record_interval: int = 10) -> SasaharaResult:
        records: list[dict[str, float | int]] = []
        for _ in range(steps):
            self.step()
            if self.current_step % record_interval == 0 or self.current_step == steps:
                records.append(
                    {
                        "step": self.current_step,
                        "cumulative_rewires": self.cumulative_rewires,
                        "global_variance": float(np.var(self.opinions)),
                        "n_edges": self.graph.number_of_edges(),
                    }
                )
        return SasaharaResult(
            opinions=self.opinions.copy(),
            graph=self.graph.copy(),
            steps=steps,
            cumulative_rewires=self.cumulative_rewires,
            t0_five_percent=self.t0_five_percent,
            records=tuple(records),
        )

