# -*- coding: utf-8 -*-
"""
model_v3_realdata.py
--------------------
Opinion Dynamics Simulation Engine (Scientific Version 3.0)

Key Features:
1. Supports BOTH synthetic networks AND real-world datasets
2. Data validation and automatic correction for real datasets
3. Full compatibility with existing sweep/app workflows
4. Enhanced diagnostics and dataset quality reporting
Date: 2025-01
"""

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd

# Windows + MKL: avoid repeated sklearn KMeans memory-leak warnings.
# Keep user override if OMP_NUM_THREADS is already provided externally.
if os.name == "nt":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    warnings.filterwarnings(
        "ignore",
        message=r"KMeans is known to have a memory leak on Windows with MKL.*",
        category=UserWarning,
    )

from sklearn.cluster import KMeans
from vtff.vtff_split_strategies import apply_split_strategy


@dataclass
class DatasetDiagnostics:
    """Container for dataset quality diagnostics."""
    n_nodes: int = 0
    n_edges: int = 0
    avg_degree: float = 0.0
    density: float = 0.0
    lcc_ratio: float = 1.0

    x0_mean: float = 0.5
    x0_variance: float = 0.0
    x0_unique_count: int = 0
    x0_degeneracy_ratio: float = 0.0  # % of nodes with most common value

    S_mean: float = 0.5
    S_variance: float = 0.0
    S_range: Tuple[float, float] = (0.0, 1.0)

    Omega_mean: float = 0.5
    Omega_variance: float = 0.0
    Omega_range: Tuple[float, float] = (0.0, 1.0)

    # Compliance flags
    variance_sufficient: bool = True
    distribution_diverse: bool = True
    parameters_valid: bool = True

    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Generate human-readable diagnostic summary."""
        lines = [
            "=" * 60,
            "Dataset Quality Report",
            "=" * 60,
            f"\n[Network Structure]",
            f"  Nodes: {self.n_nodes}",
            f"  Edges: {self.n_edges}",
            f"  Avg Degree: {self.avg_degree:.2f}",
            f"  Density: {self.density:.6f}",
            f"  LCC Ratio: {self.lcc_ratio:.4f}",
            f"\n[Opinion Distribution (x0)]",
            f"  Mean: {self.x0_mean:.4f}",
            f"  Variance: {self.x0_variance:.6f}",
            f"  Unique Values: {self.x0_unique_count}",
            f"  Degeneracy Ratio: {self.x0_degeneracy_ratio:.1%}",
            f"\n[Stubbornness (S)]",
            f"  Mean: {self.S_mean:.4f}",
            f"  Variance: {self.S_variance:.6f}",
            f"  Range: [{self.S_range[0]:.4f}, {self.S_range[1]:.4f}]",
            f"\n[Tolerance (Omega)]",
            f"  Mean: {self.Omega_mean:.4f}",
            f"  Variance: {self.Omega_variance:.6f}",
            f"  Range: [{self.Omega_range[0]:.4f}, {self.Omega_range[1]:.4f}]",
            f"\n[Compliance Status]",
            f"  Variance Sufficient: {'OK' if self.variance_sufficient else 'FAIL'}",
            f"  Distribution Diverse: {'OK' if self.distribution_diverse else 'FAIL'}",
            f"  Parameters Valid: {'OK' if self.parameters_valid else 'FAIL'}",
        ]

        if self.warnings:
            lines.append("\n[Warnings]")
            for w in self.warnings:
                lines.append(f"  - {w}")

        lines.append("=" * 60)
        return "\n".join(lines)


class OpinionNetwork:
    """
    Adaptive Opinion-Structure Co-evolution Network Model

    This class supports two modes:
    1. Synthetic Mode: Generates network and parameters internally (original behavior)
    2. Real Data Mode: Loads network topology and node parameters from external files

    Usage:
        # Synthetic mode (original)
        model = OpinionNetwork(N=1000, M=4, network_type="Barabasi-Albert")

        # Real data mode
        model = OpinionNetwork.from_real_data(
            edges_csv="path/to/edges.csv",
            nodes_csv="path/to/nodes.csv"
        )
    """

    def __init__(
        self,
        N: int = 1000,
        M: int = 4,
        epsilon: float = 0.5,
        mu: float = 0.3,
        p_triad: float = 0.3,
        alpha: float = 1.0,
        stubbornness_range: Tuple[float, float] = (0.0, 1.0),
        tolerance_beta_params: Tuple[float, float] = (2.0, 2.0),
        fission_interval: int = 10,
        min_cluster_size: int = 15,
        refractory_steps: int = 100,
        network_type: str = "Barabasi-Albert",
        record_snapshots: bool = False,
        snapshot_interval: int = 50,
        seed: Optional[int] = None,
        split_method: str = "kmeans",  # "kmeans" or "median"
        reconnect: bool = True,  # Whether to do compensatory rewiring after fission
        # New: for real data mode
        _from_real_data: bool = False,
    ):
        """Initialize in synthetic mode (default)."""
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)

        self.rng = np.random.default_rng(seed)

        self.N = N
        self.M = M
        self.p_triad = p_triad
        self.epsilon = epsilon
        self.mu = mu
        self.alpha = alpha
        self.network_type = network_type

        self.fission_interval = fission_interval
        self.min_cluster_size = min_cluster_size
        self.refractory_steps = refractory_steps
        self.split_method = split_method  # "kmeans" or "median"
        self.reconnect = reconnect  # Whether to do compensatory rewiring after fission
        self._protected_until = {}  # node_id -> step until which fission is blocked

        self.record_snapshots = record_snapshots
        self.snapshot_interval = snapshot_interval
        self.network_snapshots = {}

        self.t = 0
        self.fission_history = []
        self.first_fission_t = None

        self.G = None
        self.opinions = None
        self.stubbornness = None
        self.tolerance = None
        self.initial_component_count = None

        # Diagnostics (populated in real data mode)
        self.diagnostics: Optional[DatasetDiagnostics] = None
        self._is_real_data = _from_real_data

        # Only initialize synthetic network if not loading real data
        if not _from_real_data:
            self._initialize_network()
            self.initial_component_count = nx.number_connected_components(self.G)
            self._initialize_opinions()
            self._initialize_stubbornness(stubbornness_range)
            self._initialize_tolerance(tolerance_beta_params)

    @classmethod
    def from_real_data(
        cls,
        edges_csv: Union[str, Path],
        nodes_csv: Union[str, Path],
        # Model parameters
        epsilon: float = 0.5,
        mu: float = 0.3,
        alpha: float = 1.0,
        fission_interval: int = 10,
        min_cluster_size: int = 15,
        reconnect: bool = True,
        refractory_steps: int = 100,
        split_method: str = "kmeans",  # "kmeans" or "median"
        record_snapshots: bool = False,
        snapshot_interval: int = 50,
        seed: Optional[int] = None,
        # Data correction options
        auto_correct: bool = True,
        target_variance: float = 0.06,
        sigma_th_for_validation: float = 0.06,
        verbose: bool = True,
    ) -> "OpinionNetwork":
        """
        Create model from real-world dataset.

        Args:
            edges_csv: Path to edge list CSV with columns [source, target, weight?, neg_cnt?]
            nodes_csv: Path to node features CSV with columns [node, x0, S, Omega, ...]
            split_method: Method for community splitting ("kmeans" or "median")
            auto_correct: If True, automatically fix distribution issues
            target_variance: Target variance for x0 if auto_correct is True
            sigma_th_for_validation: Fission threshold for validation
            verbose: Print diagnostics

        Returns:
            Configured OpinionNetwork instance
        """
        # Create instance without synthetic initialization
        instance = cls(
            N=1,  # Placeholder, will be overwritten
            epsilon=epsilon,
            mu=mu,
            alpha=alpha,
            fission_interval=fission_interval,
            min_cluster_size=min_cluster_size,
            refractory_steps=refractory_steps,
            split_method=split_method,
            reconnect=reconnect,
            record_snapshots=record_snapshots,
            snapshot_interval=snapshot_interval,
            seed=seed,
            _from_real_data=True,
        )

        # Load data
        edges_df = pd.read_csv(edges_csv)
        nodes_df = pd.read_csv(nodes_csv)

        # Build network
        instance._load_network_from_dataframes(
            edges_df,
            nodes_df,
            auto_correct=auto_correct,
            target_variance=target_variance,
            sigma_th=sigma_th_for_validation,
        )

        # Run diagnostics
        instance._compute_diagnostics(sigma_th_for_validation)

        if verbose:
            print(instance.diagnostics.summary())

        return instance

    def _load_network_from_dataframes(
        self,
        edges_df: pd.DataFrame,
        nodes_df: pd.DataFrame,
        auto_correct: bool = True,
        target_variance: float = 0.06,
        sigma_th: float = 0.06,
    ) -> None:
        """Load network topology and node attributes from DataFrames."""

        # Required columns check
        required_node_cols = {'node', 'x0', 'S', 'Omega'}
        if not required_node_cols.issubset(nodes_df.columns):
            missing = required_node_cols - set(nodes_df.columns)
            raise ValueError(f"Missing required columns in nodes_csv: {missing}")

        required_edge_cols = {'source', 'target'}
        if not required_edge_cols.issubset(edges_df.columns):
            missing = required_edge_cols - set(edges_df.columns)
            raise ValueError(f"Missing required columns in edges_csv: {missing}")

        # Build node index mapping
        nodes = nodes_df['node'].tolist()
        self.node_to_idx = {n: i for i, n in enumerate(nodes)}
        self.idx_to_node = np.array(nodes)
        self.N = len(nodes)

        # Load node attributes
        self.opinions = nodes_df['x0'].to_numpy(dtype=float).copy()
        self.stubbornness = nodes_df['S'].to_numpy(dtype=float).copy()
        self.tolerance = nodes_df['Omega'].to_numpy(dtype=float).copy()

        # Build network graph
        self.G = nx.Graph()
        self.G.add_nodes_from(range(self.N))

        for row in edges_df.itertuples(index=False):
            u_name = row.source
            v_name = row.target

            if u_name not in self.node_to_idx or v_name not in self.node_to_idx:
                continue

            u = self.node_to_idx[u_name]
            v = self.node_to_idx[v_name]

            if u == v:  # Skip self-loops
                continue

            weight = getattr(row, 'weight', 1)
            neg_cnt = getattr(row, 'neg_cnt', 0)

            if self.G.has_edge(u, v):
                self.G[u][v]['weight'] += int(weight)
                self.G[u][v]['neg_cnt'] += int(neg_cnt)
            else:
                self.G.add_edge(u, v, weight=int(weight), neg_cnt=int(neg_cnt))

        self.initial_component_count = nx.number_connected_components(self.G)

        # Auto-correction if enabled
        if auto_correct:
            self._auto_correct_distributions(target_variance, sigma_th)

    def _auto_correct_distributions(
        self,
        target_variance: float,
        sigma_th: float,
    ) -> None:
        """
        Automatically correct distribution issues to ensure VTFF model works.

        Key corrections:
        1. Fix degenerate x0 distribution to match N(0.5, 0.15^2) as per paper
        2. Ensure S covers [0, 1] range (U[0,1] distribution)
        3. Ensure Omega covers adequate range (Beta(2,2) distribution)

        NOTE: Initial variance SHOULD be ~0.0225 (std=0.15), NOT close to sigma_th.
              The system evolves from low variance to high variance through external signals.
        """
        corrections_made = []

        # === Correction 1: Fix degenerate opinion distribution ===
        target_std = 0.15
        target_var_opinion = target_std ** 2  # 0.0225

        unique_values = np.unique(self.opinions)
        current_var = np.var(self.opinions)

        # Check for degeneracy: too few unique values or extreme concentration
        value_counts = pd.Series(self.opinions).value_counts()
        degeneracy_ratio = value_counts.iloc[0] / self.N

        if len(unique_values) < self.N * 0.1 or degeneracy_ratio > 0.3:
            # Distribution is degenerate - need to resample while preserving structure
            # Strategy: Use rank-based transformation + noise injection

            # Step 1: Rank-based spread
            ranks = pd.Series(self.opinions).rank(method='average')
            # Map ranks to [0.1, 0.9] range initially
            normalized_ranks = 0.1 + 0.8 * (ranks - 1) / (self.N - 1)

            # Step 2: Add Gaussian noise to match target distribution
            # Center around 0.5 with target std
            noise = self.rng.normal(0, target_std * 0.5, size=self.N)

            # Combine: use original relative positions but spread out
            x_mean = np.mean(self.opinions)
            spread_factor = target_std / max(np.std(self.opinions), 1e-6)
            spread_factor = min(spread_factor, 3.0)  # Cap to avoid extreme spreading

            self.opinions = x_mean + spread_factor * (self.opinions - x_mean) + noise * 0.5
            self.opinions = np.clip(self.opinions, 0.0, 1.0)

            new_var = np.var(self.opinions)
            new_unique = len(np.unique(self.opinions))
            corrections_made.append(
                f"Fixed degenerate x0: unique {len(unique_values)}->{new_unique}, "
                f"var {current_var:.4f}->{new_var:.4f} (target ~0.0225)"
            )

        # Check if variance is reasonable (should be around 0.0225 for N(0.5, 0.15^2))
        current_var = np.var(self.opinions)
        if current_var < 0.01 or current_var > 0.05:
            # Rescale to target variance
            x_mean = np.mean(self.opinions)
            scale = target_std / max(np.std(self.opinions), 1e-6)
            self.opinions = x_mean + scale * (self.opinions - x_mean)
            self.opinions = np.clip(self.opinions, 0.0, 1.0)

            new_var = np.var(self.opinions)
            corrections_made.append(
                f"Rescaled x0 variance: {current_var:.4f} -> {new_var:.4f}"
            )

        # === Correction 2: Stubbornness to match U[0,1] ===
        # Paper expects S ~ U[0,1] with mean=0.5
        S_min, S_max = self.stubbornness.min(), self.stubbornness.max()
        S_mean = np.mean(self.stubbornness)

        # Check for degenerate distribution (many values at min/max)
        S_at_min = np.sum(np.abs(self.stubbornness - S_min) < 0.01) / self.N
        S_at_max = np.sum(np.abs(self.stubbornness - S_max) < 0.01) / self.N

        if S_at_min > 0.1 or S_at_max > 0.1 or abs(S_mean - 0.5) > 0.1:
            # Use rank-based uniform spreading: map ranks to U[0,1]
            ranks = pd.Series(self.stubbornness).rank(method='average')
            # Map to (0, 1) using (rank - 0.5) / N
            self.stubbornness = (ranks - 0.5) / self.N
            # Add small noise to break ties
            noise = self.rng.uniform(-0.01, 0.01, size=self.N)
            self.stubbornness = np.clip(self.stubbornness + noise, 0.0, 1.0)

            new_mean = np.mean(self.stubbornness)
            corrections_made.append(
                f"Rank-spread S: mean {S_mean:.3f} -> {new_mean:.3f} (U[0,1])"
            )

        # === Correction 3: Tolerance to match Beta(2,2) ===
        # Paper expects Omega ~ Beta(2,2) with mean=0.5
        Omega_min, Omega_max = self.tolerance.min(), self.tolerance.max()
        Omega_mean = np.mean(self.tolerance)

        # Check for degenerate distribution
        Omega_at_min = np.sum(np.abs(self.tolerance - Omega_min) < 0.01) / self.N
        Omega_at_max = np.sum(np.abs(self.tolerance - Omega_max) < 0.01) / self.N

        if Omega_at_min > 0.1 or Omega_at_max > 0.1 or abs(Omega_mean - 0.5) > 0.1:
            # Use rank-based spreading then transform to Beta(2,2)-like
            ranks = pd.Series(self.tolerance).rank(method='average')
            uniform_vals = (ranks - 0.5) / self.N
            # Transform uniform to Beta(2,2) using inverse CDF approximation
            # Beta(2,2) CDF^{-1} can be approximated; use simple transformation
            # that gives similar bell shape centered at 0.5
            self.tolerance = 0.5 + 0.4 * (2 * uniform_vals - 1) * np.sqrt(np.abs(2 * uniform_vals - 1))
            self.tolerance = np.clip(self.tolerance, 0.05, 0.95)

            new_mean = np.mean(self.tolerance)
            corrections_made.append(
                f"Rank-spread Omega: mean {Omega_mean:.3f} -> {new_mean:.3f} (Beta-like)"
            )

        if corrections_made:
            print("\n[Auto-Corrections Applied]")
            for c in corrections_made:
                print(f"  * {c}")
            print()

    def _compute_diagnostics(self, sigma_th: float = 0.06) -> None:
        """Compute comprehensive diagnostics for the loaded dataset."""
        diag = DatasetDiagnostics()

        # Network stats
        diag.n_nodes = self.N
        diag.n_edges = self.G.number_of_edges()
        diag.avg_degree = 2 * diag.n_edges / max(diag.n_nodes, 1)
        diag.density = nx.density(self.G)

        components = list(nx.connected_components(self.G))
        largest_cc = max(components, key=len)
        diag.lcc_ratio = len(largest_cc) / diag.n_nodes

        # Opinion stats
        diag.x0_mean = float(np.mean(self.opinions))
        diag.x0_variance = float(np.var(self.opinions))
        unique_vals = np.unique(self.opinions)
        diag.x0_unique_count = len(unique_vals)

        value_counts = pd.Series(self.opinions).value_counts()
        diag.x0_degeneracy_ratio = value_counts.iloc[0] / self.N

        # S stats
        diag.S_mean = float(np.mean(self.stubbornness))
        diag.S_variance = float(np.var(self.stubbornness))
        diag.S_range = (float(self.stubbornness.min()), float(self.stubbornness.max()))

        # Omega stats
        diag.Omega_mean = float(np.mean(self.tolerance))
        diag.Omega_variance = float(np.var(self.tolerance))
        diag.Omega_range = (float(self.tolerance.min()), float(self.tolerance.max()))

        # Compliance checks
        # Paper expects x0 ~ N(0.5, 0.15^2), so variance should be ~0.0225
        target_var_low, target_var_high = 0.01, 0.04
        diag.variance_sufficient = target_var_low <= diag.x0_variance <= target_var_high
        diag.distribution_diverse = diag.x0_degeneracy_ratio < 0.3
        diag.parameters_valid = (
            diag.S_range[0] < 0.15 and diag.S_range[1] > 0.85 and
            diag.Omega_range[0] < 0.15 and diag.Omega_range[1] > 0.85
        )

        # Warnings
        if diag.x0_variance < target_var_low:
            diag.warnings.append(
                f"Initial variance ({diag.x0_variance:.4f}) too low, expected ~0.0225"
            )
        if diag.x0_variance > target_var_high:
            diag.warnings.append(
                f"Initial variance ({diag.x0_variance:.4f}) too high, expected ~0.0225"
            )
        if diag.x0_degeneracy_ratio > 0.3:
            diag.warnings.append(
                f"High degeneracy: {diag.x0_degeneracy_ratio:.1%} nodes share same x0"
            )
        if diag.lcc_ratio < 0.9:
            diag.warnings.append(
                f"Network fragmented: LCC contains only {diag.lcc_ratio:.1%} of nodes"
            )

        self.diagnostics = diag

    # =========================================================================
    # Original Synthetic Mode Methods (Unchanged)
    # =========================================================================

    def _initialize_network(self) -> None:
        """Network topology initialization (synthetic mode)."""
        if self.network_type == "Holme-Kim":
            self.G = nx.powerlaw_cluster_graph(n=self.N, m=self.M, p=self.p_triad)
        elif self.network_type == "Barabasi-Albert":
            self.G = nx.barabasi_albert_graph(n=self.N, m=self.M)
        elif self.network_type == "Watts-Strogatz":
            k_neighbors = self.M * 2
            rewiring_p = 0.1
            self.G = nx.watts_strogatz_graph(n=self.N, k=k_neighbors, p=rewiring_p)
        elif self.network_type == "Erdos-Renyi":
            avg_k = 2 * self.M
            p_link = avg_k / self.N
            self.G = nx.erdos_renyi_graph(n=self.N, p=p_link)
        else:
            raise ValueError(f"Unknown network type: {self.network_type}")

    def _initialize_opinions(self) -> None:
        """Opinion initialization (synthetic mode)."""
        raw = np.random.normal(loc=0.5, scale=0.15, size=self.N)
        self.opinions = np.clip(raw, 0.0, 1.0)

    def _initialize_stubbornness(self, range_val: Tuple[float, float]) -> None:
        """Stubbornness initialization (synthetic mode)."""
        self.stubbornness = np.random.uniform(range_val[0], range_val[1], self.N)

    def _initialize_tolerance(self, beta_params: Tuple[float, float]) -> None:
        """Tolerance initialization (synthetic mode)."""
        a, b = beta_params
        self.tolerance = np.random.beta(a, b, self.N)

    # =========================================================================
    # Simulation Dynamics (Same for both modes)
    # =========================================================================

    def step(
        self,
        gamma: float = 0.1,
        p_media: float = 0.2,
        G_signal: Union[float, List[float]] = [0.1, 0.9],
        signal_weights: Optional[List[float]] = None,
        sigma_th: float = 0.06,
        lambda_tanh: float = 5.0,
    ) -> None:
        """Execute single time step."""
        self.t += 1

        # 1. Internal dynamics
        self._internal_dynamics()

        # 2. External dynamics
        self._external_dynamics(gamma, p_media, G_signal, signal_weights, lambda_tanh)

        # 3. Structural phase transition (time-scale separation)
        if self.t % self.fission_interval == 0:
            self._fission_mechanism(sigma_th)
            new_components = nx.number_connected_components(self.G)
            initial_components = self.initial_component_count or 1
            if new_components > initial_components and self.first_fission_t is None:
                self.first_fission_t = self.t

        # 4. Snapshot recording
        if self.record_snapshots and (self.t % self.snapshot_interval == 0):
            self.network_snapshots[self.t] = {
                "step": self.t,
                "edges": list(self.G.edges()),
                "opinions": self.opinions.copy(),
            }

        # 5. Boundary constraints
        self.opinions = np.clip(self.opinions, 0.0, 1.0)

    def _internal_dynamics(self) -> None:
        """Internal peer dynamics."""
        nodes = list(self.G.nodes())
        self.rng.shuffle(nodes)

        for i in nodes:
            if not self.G.has_node(i):
                continue
            neighbors = list(self.G.neighbors(i))
            if not neighbors:
                continue

            j = int(self.rng.choice(neighbors))
            x_i, x_j = self.opinions[i], self.opinions[j]

            if abs(x_i - x_j) < self.epsilon:
                k_i = self.G.degree[i]
                k_j = self.G.degree[j]

                w_base = (k_j ** self.alpha) / (k_i ** self.alpha + k_j ** self.alpha + 1e-9)
                w_eff = w_base * (1.0 - self.stubbornness[i])

                self.opinions[i] += self.mu * w_eff * (x_j - x_i)

    def _external_dynamics(
        self,
        gamma: float,
        p_media: float,
        G_signal: Union[float, List[float]],
        signal_weights: Optional[List[float]],
        lambda_tanh: float,
    ) -> None:
        """External media dynamics with backfire effect."""
        if isinstance(G_signal, (list, tuple, np.ndarray)):
            signals = np.array(G_signal)
            if signal_weights is not None:
                weights = np.array(signal_weights)
                weights = weights / weights.sum()
            else:
                weights = None
        else:
            signals = np.array([G_signal])
            weights = None

        for i in range(self.N):
            if self.rng.random() < p_media:
                x_i = self.opinions[i]
                omega_i = self.tolerance[i]

                current_G = self.rng.choice(signals, p=weights) if weights is not None else self.rng.choice(signals)

                dist = abs(x_i - current_G)
                response_trait = np.tanh(lambda_tanh * (omega_i - dist))

                delta = gamma * (current_G - x_i) * (1.0 - self.stubbornness[i]) * response_trait
                self.opinions[i] += delta

    def _fission_mechanism(self, sigma_th: float) -> None:
        """Variance-triggered structural fission with refractory period.
        
        After a community splits, its child nodes are protected from
        further fission for self.refractory_steps time steps.
        """
        components = list(nx.connected_components(self.G))
        initial_count = len(components)
        fission_occurred = False

        for comp in components:
            comp_nodes = list(comp)
            if len(comp_nodes) < self.min_cluster_size:
                continue

            # Check refractory period: if any node in this component
            # is protected, skip the entire component
            sample_node = comp_nodes[0]
            if self._protected_until.get(sample_node, 0) > self.t:
                continue

            variance = np.var(self.opinions[comp_nodes])

            if variance > sigma_th:
                success = self._split_community(comp_nodes)
                if success:
                    fission_occurred = True
                    # Set refractory period for all nodes in the split community
                    protect_until = self.t + self.refractory_steps
                    for n in comp_nodes:
                        self._protected_until[n] = protect_until

        if fission_occurred:
            new_count = nx.number_connected_components(self.G)
            if new_count > initial_count:
                self.fission_history.append((self.t, new_count))

    def _split_community(self, comp_nodes: List[int]) -> bool:
        """Split community using the configured split strategy.
        
        After splitting, ensures each resulting group remains a single
        connected component by reconnecting orphan fragments.
        """
        if len(comp_nodes) < 2:
            return False

        split_nodes = apply_split_strategy(
            G=self.G.subgraph(comp_nodes),
            nodes=comp_nodes,
            opinions=self.opinions,
            method=self.split_method,
            rng=self.rng,
            seed=self.seed,
        )
        if split_nodes is None:
            return False

        group_a, group_b = split_nodes
        node_to_group = {n: 0 for n in group_a}
        node_to_group.update({n: 1 for n in group_b})
        lost_degrees = {n: 0 for n in comp_nodes}

        subgraph = self.G.subgraph(comp_nodes)
        edges_to_remove = []
        for u, v in subgraph.edges():
            if node_to_group[u] != node_to_group[v]:
                edges_to_remove.append((u, v))
                lost_degrees[u] += 1
                lost_degrees[v] += 1

        if not edges_to_remove:
            return False

        self.G.remove_edges_from(edges_to_remove)

        groups = [group_a, group_b]
        for group in groups:
            if self.reconnect:
                self._rewire_group(group, lost_degrees)
            # Ensure group stays as a single connected component
            self._reconnect_fragments(group)

        return True

    def _rewire_group(self, group_nodes: List[int], lost_degrees: Dict[int, int]) -> None:
        """Compensatory rewiring within group."""
        if len(group_nodes) < 2:
            return
        total_lost = sum(lost_degrees[n] for n in group_nodes)
        num_new_edges = int(total_lost / 2)

        added = 0
        attempts = 0
        max_attempts = num_new_edges * 10

        while added < num_new_edges and attempts < max_attempts:
            attempts += 1
            choices = self.rng.choice(group_nodes, 2, replace=False)
            u, v = int(choices[0]), int(choices[1])
            if not self.G.has_edge(u, v):
                self.G.add_edge(u, v)
                added += 1

    def _reconnect_fragments(self, group_nodes: List[int]) -> None:
        """Ensure all nodes in a group form a single connected component.
        
        After edge removal and random rewiring, some nodes may become
        isolated or form small disconnected fragments. This method
        reconnects them to the main component via opinion-proximity edges.
        """
        if len(group_nodes) < 2:
            return

        group_set = set(group_nodes)
        sub = self.G.subgraph(group_nodes)
        components = list(nx.connected_components(sub))

        if len(components) <= 1:
            return  # Already connected

        # Find the largest component (main body)
        components_sorted = sorted(components, key=len, reverse=True)
        main_comp = components_sorted[0]
        main_nodes = list(main_comp)
        main_opinions = self.opinions[main_nodes]

        # Reconnect each orphan fragment to the main component
        for frag in components_sorted[1:]:
            frag_nodes = list(frag)
            # the smallest opinion distance and add an edge
            frag_opinions = self.opinions[frag_nodes]

            # Pick a representative node from the fragment (closest to main mean)
            main_mean = np.mean(main_opinions)
            frag_dists = np.abs(frag_opinions - main_mean)
            frag_representative = frag_nodes[np.argmin(frag_dists)]

            # Find the closest node in the main component by opinion
            rep_opinion = self.opinions[frag_representative]
            main_dists = np.abs(main_opinions - rep_opinion)
            main_target = main_nodes[np.argmin(main_dists)]

            # Add the reconnection edge
            self.G.add_edge(frag_representative, main_target)

            # Update main_nodes to include the newly connected fragment
            main_nodes.extend(frag_nodes)
            main_opinions = self.opinions[main_nodes]

    def get_metrics(self) -> Dict:
        """Get system metrics."""
        components = list(nx.connected_components(self.G))
        global_variance = float(np.var(self.opinions))

        weighted_local_var_sum = 0.0
        total_nodes = 0
        for comp in components:
            nodes = list(comp)
            n_size = len(nodes)
            if n_size > 1:
                var = np.var(self.opinions[nodes])
                weighted_local_var_sum += var * n_size
            total_nodes += n_size
        local_variance = weighted_local_var_sum / total_nodes if total_nodes > 0 else 0.0

        polarization = 0.0
        if len(components) >= 2:
            sorted_comps = sorted(components, key=len, reverse=True)
            c1, c2 = list(sorted_comps[0]), list(sorted_comps[1])
            if len(c2) > self.N * 0.01:
                p1, p2 = len(c1) / self.N, len(c2) / self.N
                m1, m2 = np.mean(self.opinions[c1]), np.mean(self.opinions[c2])
                polarization = abs(m1 - m2) * np.sqrt(p1 * p2)

        return {
            'step': self.t,
            'global_variance': global_variance,
            'local_variance': local_variance,
            'polarization': polarization,
            'n_communities': len(components),
            'n_edges': self.G.number_of_edges(),
            'opinions': self.opinions.copy(),
            'fission_history': self.fission_history,
            'first_fission_t': self.first_fission_t,
        }

    def is_real_data_mode(self) -> bool:
        """Check if model was initialized with real data."""
        return self._is_real_data


# =============================================================================
# Utility Functions
# =============================================================================

def validate_real_dataset(
    edges_csv: Union[str, Path],
    nodes_csv: Union[str, Path],
    sigma_th: float = 0.06,
) -> DatasetDiagnostics:
    """
    Validate a real dataset without running simulation.

    Returns DatasetDiagnostics with compliance status and warnings.
    """
    model = OpinionNetwork.from_real_data(
        edges_csv=edges_csv,
        nodes_csv=nodes_csv,
        auto_correct=False,  # Don't correct, just validate
        verbose=False,
    )
    model._compute_diagnostics(sigma_th)
    return model.diagnostics


def prepare_dataset_for_vtff(
    edges_csv: Union[str, Path],
    nodes_csv: Union[str, Path],
    output_nodes_csv: Union[str, Path],
    target_variance: float = 0.055,
    sigma_th: float = 0.06,
) -> pd.DataFrame:
    """
    Prepare and fix a real dataset for VTFF simulation.

    Applies corrections and saves the fixed node parameters.
    Returns the corrected DataFrame.
    """
    model = OpinionNetwork.from_real_data(
        edges_csv=edges_csv,
        nodes_csv=nodes_csv,
        auto_correct=True,
        target_variance=target_variance,
        verbose=True,
    )

    # Build corrected DataFrame
    original_df = pd.read_csv(nodes_csv)
    corrected_df = original_df.copy()

    # Map indices back to node names
    for i in range(model.N):
        node_name = model.idx_to_node[i]
        mask = corrected_df['node'] == node_name
        corrected_df.loc[mask, 'x0'] = model.opinions[i]
        corrected_df.loc[mask, 'S'] = model.stubbornness[i]
        corrected_df.loc[mask, 'Omega'] = model.tolerance[i]

    # Save corrected file
    corrected_df.to_csv(output_nodes_csv, index=False)
    print(f"\nCorrected dataset saved to: {output_nodes_csv}")

    return corrected_df


if __name__ == "__main__":
    # Demo: Validate existing dataset
    import sys

    print("=" * 60)
    print("VTFF Model v3.0 - Real Data Support Demo")
    print("=" * 60)

    # Check if running with arguments
    if len(sys.argv) > 1:
        edges_path = sys.argv[1]
        nodes_path = sys.argv[2] if len(sys.argv) > 2 else None
    else:
        # Default paths
        base = Path(__file__).parent / "outputs" / "processed"
        edges_path = base / "phase1_lcc_edges.csv"
        nodes_path = base / "phase2_mapped_parameters.csv"

    if Path(edges_path).exists() and nodes_path and Path(nodes_path).exists():
        print(f"\nValidating dataset:")
        print(f"  Edges: {edges_path}")
        print(f"  Nodes: {nodes_path}")

        # Test 1: Validate without correction
        print("\n--- Validation (No Correction) ---")
        diag = validate_real_dataset(edges_path, nodes_path)
        print(diag.summary())

        # Test 2: Load with auto-correction
        print("\n--- Loading with Auto-Correction ---")
        model = OpinionNetwork.from_real_data(
            edges_csv=edges_path,
            nodes_csv=nodes_path,
            auto_correct=True,
            verbose=True,
        )

        # Test 3: Run a few simulation steps
        print("\n--- Running 50 simulation steps (gamma=0.25) ---")
        for _ in range(50):
            model.step(gamma=0.25, sigma_th=0.06)

        metrics = model.get_metrics()
        print(f"Step: {metrics['step']}")
        print(f"Global Variance: {metrics['global_variance']:.6f}")
        print(f"Local Variance: {metrics['local_variance']:.6f}")
        print(f"Communities: {metrics['n_communities']}")
        print(f"First Fission at t={metrics['first_fission_t']}")
    else:
        print("\nDataset files not found. Running synthetic mode demo...")

        # Synthetic mode demo
        model = OpinionNetwork(N=500, M=4, network_type="Barabasi-Albert", seed=42)

        print(f"Network: {model.N} nodes, {model.G.number_of_edges()} edges")
        print(f"Initial variance: {np.var(model.opinions):.6f}")

        for _ in range(100):
            model.step(gamma=0.30, sigma_th=0.06)

        metrics = model.get_metrics()
        print(f"\nAfter 100 steps:")
        print(f"Global Variance: {metrics['global_variance']:.6f}")
        print(f"Communities: {metrics['n_communities']}")
