# -*- coding: utf-8 -*-
"""
classical_models.py
-------------------
经典观点动力学模型实现

包含模型:
1. Deffuant-Weisbuch Model (有界信任模型) - 静态网络
2. Hegselmann-Krause Model (共识模型) - 静态网络
3. Holme-Newman Model (2006) - 动态协同演化模型
4. Kozma-Barrat Model (2008) - 动态协同演化模型
Date: 2026-03

References:
- Deffuant et al. (2000) "Mixing beliefs among interacting agents"
- Hegselmann & Krause (2002) "Opinion dynamics and bounded confidence"
- Holme & Newman (2006) "Nonequilibrium phase transition in the coevolution of networks and opinions"
- Kozma & Barrat (2008) "Consensus formation on adaptive networks"
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
try:
    import community as community_louvain
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False


@dataclass
class ModelMetrics:
    """Standard metrics container for all models"""
    step: int
    global_variance: float
    local_variance: float
    n_clusters: int
    mean_opinion: float
    opinion_range: Tuple[float, float]
    opinions: np.ndarray
    n_edges: int


class BaseOpinionModel(ABC):
    """
    Abstract base class for opinion dynamics models
    """

    def __init__(
        self,
        N: int = 1000,
        network_type: str = "Barabasi-Albert",
        M: int = 4,
        seed: Optional[int] = None
    ):
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
        self.rng = np.random.default_rng(seed)

        self.N = N
        self.M = M
        self.network_type = network_type

        self.t = 0
        self.G = None
        self.opinions = None
        self.history = []

        self._initialize_network()
        self._initialize_opinions()

    def _initialize_network(self) -> None:
        """Initialize network topology"""
        if self.network_type == "Barabasi-Albert":
            self.G = nx.barabasi_albert_graph(n=self.N, m=self.M, seed=self.seed)
        elif self.network_type == "Watts-Strogatz":
            self.G = nx.watts_strogatz_graph(n=self.N, k=self.M*2, p=0.1, seed=self.seed)
        elif self.network_type == "Erdos-Renyi":
            p = 2 * self.M / self.N
            self.G = nx.erdos_renyi_graph(n=self.N, p=p, seed=self.seed)
        elif self.network_type == "Complete":
            self.G = nx.complete_graph(self.N)
        else:
            self.G = nx.barabasi_albert_graph(n=self.N, m=self.M, seed=self.seed)

    def _initialize_opinions(self) -> None:
        """Initialize opinions uniformly in [0, 1]"""
        self.opinions = self.rng.uniform(0, 1, self.N)

    @classmethod
    def from_real_data(
        cls,
        edges_csv: str,
        nodes_csv: str,
        **kwargs
    ) -> "BaseOpinionModel":
        """Load model from real data files"""
        import pandas as pd

        edges_df = pd.read_csv(edges_csv)
        nodes_df = pd.read_csv(nodes_csv)

        # Create instance without initialization
        instance = cls.__new__(cls)

        # Set basic attributes
        instance.seed = kwargs.get('seed')
        instance.rng = np.random.default_rng(instance.seed)
        instance.t = 0
        instance.history = []

        # Build node mapping
        nodes = nodes_df['node'].tolist()
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        instance.N = len(nodes)
        instance.M = 4

        # Load opinions
        instance.opinions = nodes_df['x0'].to_numpy(dtype=float).copy()

        # Build network
        instance.G = nx.Graph()
        instance.G.add_nodes_from(range(instance.N))

        for _, row in edges_df.iterrows():
            u_name, v_name = row['source'], row['target']
            if u_name in node_to_idx and v_name in node_to_idx:
                u, v = node_to_idx[u_name], node_to_idx[v_name]
                if u != v:
                    instance.G.add_edge(u, v)

        instance.network_type = "Real"

        # Call model-specific initialization
        instance._post_init(**kwargs)

        return instance

    def _post_init(self, **kwargs):
        """Override in subclasses for model-specific initialization"""
        pass

    @abstractmethod
    def step(self) -> None:
        """Execute one simulation step"""
        pass

    def get_metrics(self) -> Dict:
        """Get current system metrics with Louvain-based community detection"""
        opinions = self.opinions

        # Global variance
        global_var = float(np.var(opinions))

        # Community detection using Louvain (for coevolution models)
        if HAS_LOUVAIN and self.G.number_of_edges() > 0:
            try:
                partition = community_louvain.best_partition(self.G, random_state=self.seed)
                communities = {}
                for node, comm_id in partition.items():
                    if comm_id not in communities:
                        communities[comm_id] = []
                    communities[comm_id].append(node)

                n_communities = len(communities)

                # Calculate local variance (within-community variance)
                local_vars = []
                total_n = 0
                for comm_nodes in communities.values():
                    if len(comm_nodes) > 1:
                        comm_opinions = opinions[comm_nodes]
                        local_vars.append(np.var(comm_opinions) * len(comm_nodes))
                        total_n += len(comm_nodes)

                local_var = sum(local_vars) / total_n if total_n > 0 else global_var

            except Exception:
                # Fallback to connected components
                n_communities = nx.number_connected_components(self.G)
                local_var = global_var
        else:
            # Fallback: use connected components
            components = list(nx.connected_components(self.G))
            n_communities = len(components)

            if len(components) > 1:
                local_vars = []
                total_n = 0
                for comp in components:
                    nodes = list(comp)
                    if len(nodes) > 1:
                        local_vars.append(np.var(opinions[nodes]) * len(nodes))
                        total_n += len(nodes)
                local_var = sum(local_vars) / total_n if total_n > 0 else global_var
            else:
                local_var = global_var

        # Cluster detection (using opinion binning)
        hist, _ = np.histogram(opinions, bins=20)
        n_clusters = sum(h > self.N * 0.02 for h in hist)

        return {
            'step': self.t,
            'global_variance': global_var,
            'local_variance': local_var,
            'n_clusters': n_clusters,
            'n_communities': n_communities,
            'mean_opinion': float(np.mean(opinions)),
            'opinion_range': (float(np.min(opinions)), float(np.max(opinions))),
            'opinions': opinions.copy(),
            'n_edges': self.G.number_of_edges(),
        }


class DeffuantModel(BaseOpinionModel):
    """
    Deffuant-Weisbuch Bounded Confidence Model (2000)

    静态网络模型：网络拓扑固定不变

    Agents interact pairwise. If their opinion difference is within epsilon
    (confidence bound), they move closer to each other.

    Key parameters:
    - epsilon: confidence bound (typical: 0.2-0.5)
    - mu: convergence parameter (typical: 0.5)

    Expected behavior:
    - Low epsilon: multiple opinion clusters form
    - High epsilon: consensus emerges
    """

    def __init__(
        self,
        N: int = 1000,
        epsilon: float = 0.2,
        mu: float = 0.5,
        network_type: str = "Barabasi-Albert",
        M: int = 4,
        seed: Optional[int] = None
    ):
        self.epsilon = epsilon  # Bounded confidence threshold
        self.mu = mu  # Convergence rate

        super().__init__(N=N, network_type=network_type, M=M, seed=seed)

    def _post_init(self, **kwargs):
        self.epsilon = kwargs.get('epsilon', 0.2)
        self.mu = kwargs.get('mu', 0.5)

    def step(self) -> None:
        """
        One step: randomly select an edge and update if within confidence bound
        """
        self.t += 1

        # Randomly select agents following network structure
        edges = list(self.G.edges())
        if not edges:
            return

        n_interactions = max(1, len(edges) // 10)  # 10% of edges per step

        for _ in range(n_interactions):
            u, v = edges[self.rng.integers(len(edges))]

            x_u, x_v = self.opinions[u], self.opinions[v]
            dist = abs(x_u - x_v)

            if dist < self.epsilon:
                # Both agents move toward each other
                delta = self.mu * (x_v - x_u)
                self.opinions[u] += delta
                self.opinions[v] -= delta

        # Boundary constraints
        self.opinions = np.clip(self.opinions, 0.0, 1.0)


class HegselmannKrauseModel(BaseOpinionModel):
    """
    Hegselmann-Krause Consensus Model (2002)

    静态网络模型：网络拓扑固定不变

    Each agent updates their opinion to the average of all neighbors
    within their confidence bound epsilon.

    Key parameters:
    - epsilon: confidence bound

    Expected behavior:
    - Multiple clusters form based on initial distribution
    - Each cluster converges to consensus
    """

    def __init__(
        self,
        N: int = 1000,
        epsilon: float = 0.2,
        network_type: str = "Barabasi-Albert",
        M: int = 4,
        seed: Optional[int] = None
    ):
        self.epsilon = epsilon
        super().__init__(N=N, network_type=network_type, M=M, seed=seed)

    def _post_init(self, **kwargs):
        self.epsilon = kwargs.get('epsilon', 0.2)

    def step(self) -> None:
        """
        Synchronous update: each agent averages opinions of all
        confident neighbors (including self)
        """
        self.t += 1

        new_opinions = np.zeros(self.N)

        for i in range(self.N):
            x_i = self.opinions[i]

            # Find all neighbors within confidence bound
            neighbors = list(self.G.neighbors(i))
            confident_neighbors = [i]  # Include self

            for j in neighbors:
                if abs(self.opinions[j] - x_i) < self.epsilon:
                    confident_neighbors.append(j)

            # Average opinion of confident neighbors
            new_opinions[i] = np.mean(self.opinions[confident_neighbors])

        self.opinions = np.clip(new_opinions, 0.0, 1.0)


class HolmeNewmanModel(BaseOpinionModel):
    """
    Holme-Newman Coevolution Model (2006)
    PRE 74, 056108

    动态协同演化模型：网络拓扑随观点差异动态变化

    核心机制：
    - 以概率 phi 选择断边并重连到同意见节点
    - 以概率 (1-phi) 进行观点更新（采纳邻居观点）

    Key parameters:
    - phi: 重连概率 (rewiring probability)
           phi高 → 网络快速分裂
           phi低 → 观点快速统一

    Expected behavior:
    - Low phi: consensus (opinions align before network fragments)
    - High phi: fragmentation (network splits into opinion clusters)
    - Critical phi: phase transition between consensus and fragmentation
    
    Performance optimized version:
    - Uses adjacency set cache instead of repeated G.neighbors() calls
    - Maintains opinion-to-nodes index for O(1) lookup
    - Batch edge sampling to reduce Python loop overhead
    """

    def __init__(
        self,
        N: int = 1000,
        phi: float = 0.5,
        network_type: str = "Barabasi-Albert",
        M: int = 4,
        seed: Optional[int] = None
    ):
        self.phi = phi  # Rewiring probability
        super().__init__(N=N, network_type=network_type, M=M, seed=seed)

        self.G_opinions = 10  # 观点状态数
        self._discretize_opinions()
        self._build_caches()

    def _discretize_opinions(self):
        """将连续观点离散化"""
        self.discrete_opinions = np.floor(self.opinions * self.G_opinions).astype(int)
        self.discrete_opinions = np.clip(self.discrete_opinions, 0, self.G_opinions - 1)

    def _build_caches(self):
        """Build adjacency cache and opinion index for fast lookup."""
        # Adjacency set cache: node -> set of neighbors
        self._adj_cache = {i: set(self.G.neighbors(i)) for i in range(self.N)}
        
        # Opinion index: opinion_value -> set of nodes with that opinion
        self._opinion_index = {}
        for i in range(self.N):
            op = self.discrete_opinions[i]
            if op not in self._opinion_index:
                self._opinion_index[op] = set()
            self._opinion_index[op].add(i)
        
        # Edge list cache (will be rebuilt when needed)
        self._edge_list = list(self.G.edges())
        self._edges_dirty = False

    def _continuous_from_discrete(self):
        """从离散观点恢复连续值（用于指标计算）"""
        self.opinions = (self.discrete_opinions + 0.5) / self.G_opinions

    def _post_init(self, **kwargs):
        self.phi = kwargs.get('phi', 0.5)
        self.G_opinions = kwargs.get('G_opinions', 10)
        self._discretize_opinions()
        self._build_caches()

    def _update_opinion(self, node: int, old_op: int, new_op: int):
        """Update opinion index when a node changes opinion."""
        if old_op == new_op:
            return
        self._opinion_index[old_op].discard(node)
        if new_op not in self._opinion_index:
            self._opinion_index[new_op] = set()
        self._opinion_index[new_op].add(node)
        self.discrete_opinions[node] = new_op

    def _add_edge_cached(self, u: int, v: int):
        """Add edge and update caches."""
        if u not in self._adj_cache[v]:
            self.G.add_edge(u, v)
            self._adj_cache[u].add(v)
            self._adj_cache[v].add(u)
            self._edges_dirty = True

    def _remove_edge_cached(self, u: int, v: int):
        """Remove edge and update caches."""
        if v in self._adj_cache[u]:
            self.G.remove_edge(u, v)
            self._adj_cache[u].discard(v)
            self._adj_cache[v].discard(u)
            self._edges_dirty = True

    def step(self) -> None:
        """
        One step of Holme-Newman dynamics (optimized):
        1. Select random edge (i, j)
        2. If opinions differ:
           - With prob phi: i断开与j的连接，重连到一个同观点节点
           - With prob (1-phi): i采纳j的观点
        """
        self.t += 1

        # Rebuild edge list only if dirty
        if self._edges_dirty or not self._edge_list:
            self._edge_list = list(self.G.edges())
            self._edges_dirty = False
        
        if not self._edge_list:
            return

        # Number of interactions per step
        n_interactions = max(1, len(self._edge_list) // 10)
        
        # Batch sample edge indices
        if len(self._edge_list) > 0:
            edge_indices = self.rng.integers(0, len(self._edge_list), size=n_interactions)
        else:
            return

        for idx in edge_indices:
            # Bounds check (edges may have been removed)
            if idx >= len(self._edge_list):
                continue
                
            i, j = self._edge_list[idx]
            
            # Check if edge still exists
            if j not in self._adj_cache[i]:
                continue

            # Check if opinions differ
            op_i = self.discrete_opinions[i]
            op_j = self.discrete_opinions[j]
            
            if op_i != op_j:
                if self.rng.random() < self.phi:
                    # Rewiring: i disconnects from j, reconnects to same-opinion node
                    same_opinion_set = self._opinion_index.get(op_i, set())
                    neighbors_i = self._adj_cache[i]
                    
                    # Find candidates: same opinion, not self, not already neighbor
                    candidates = same_opinion_set - neighbors_i - {i}
                    
                    if candidates:
                        # Remove old edge
                        self._remove_edge_cached(i, j)
                        # Add new edge
                        new_neighbor = self.rng.choice(list(candidates))
                        self._add_edge_cached(i, new_neighbor)
                else:
                    # Opinion adoption: i adopts j's opinion
                    self._update_opinion(i, op_i, op_j)

        # Rebuild edge list for next step if modified
        if self._edges_dirty:
            self._edge_list = list(self.G.edges())
            self._edges_dirty = False

        self._continuous_from_discrete()


class KozmaBarratModel(BaseOpinionModel):
    """
    Kozma-Barrat Adaptive Bounded Confidence Model (2008)
    PRE 77, 016102

    动态协同演化模型：结合有界信任与网络重连

    核心机制：
    - 使用连续观点 (不同于HN的离散观点)
    - 当观点差异超过阈值epsilon时，节点可能断边重连
    - 断边重连概率由phi控制

    Key parameters:
    - epsilon: 有界信任阈值
    - phi: 重连概率
    - mu: 观点更新速率

    Expected behavior:
    - 类似Deffuant但网络可变
    - 同时发生观点聚类和网络分区
    """

    def __init__(
        self,
        N: int = 1000,
        epsilon: float = 0.3,
        phi: float = 0.5,
        mu: float = 0.5,
        network_type: str = "Barabasi-Albert",
        M: int = 4,
        seed: Optional[int] = None
    ):
        self.epsilon = epsilon  # Bounded confidence threshold
        self.phi = phi  # Rewiring probability
        self.mu = mu  # Convergence rate

        super().__init__(N=N, network_type=network_type, M=M, seed=seed)
        self._build_caches()

    def _post_init(self, **kwargs):
        self.epsilon = kwargs.get('epsilon', 0.3)
        self.phi = kwargs.get('phi', 0.5)
        self.mu = kwargs.get('mu', 0.5)
        self._build_caches()

    def _build_caches(self):
        """Build adjacency and edge caches for faster rewiring operations."""
        self._adj_cache = {i: set(self.G.neighbors(i)) for i in range(self.N)}
        self._edge_list = list(self.G.edges())
        self._edges_dirty = False

    def _remove_edge_cached(self, u: int, v: int):
        if v in self._adj_cache[u]:
            self.G.remove_edge(u, v)
            self._adj_cache[u].discard(v)
            self._adj_cache[v].discard(u)
            self._edges_dirty = True

    def _add_edge_cached(self, u: int, v: int):
        if v not in self._adj_cache[u]:
            self.G.add_edge(u, v)
            self._adj_cache[u].add(v)
            self._adj_cache[v].add(u)
            self._edges_dirty = True

    def step(self) -> None:
        """
        One step of Kozma-Barrat dynamics:
        1. Select random edge (i, j)
        2. If |x_i - x_j| < epsilon:
           - Both move toward each other (Deffuant-style)
        3. If |x_i - x_j| >= epsilon:
           - With prob phi: i断开与j的连接，重连到观点相近的节点
           - With prob (1-phi): 无操作
        """
        self.t += 1

        if self._edges_dirty or not self._edge_list:
            self._edge_list = list(self.G.edges())
            self._edges_dirty = False

        if not self._edge_list:
            return

        n_interactions = max(1, len(self._edge_list) // 10)
        edge_indices = self.rng.integers(0, len(self._edge_list), size=n_interactions)

        for edge_idx in edge_indices:
            if edge_idx >= len(self._edge_list):
                break

            i, j = self._edge_list[edge_idx]
            if j not in self._adj_cache[i]:
                continue

            x_i, x_j = self.opinions[i], self.opinions[j]
            dist = abs(x_i - x_j)

            if dist < self.epsilon:
                delta = self.mu * (x_j - x_i)
                self.opinions[i] += delta
                self.opinions[j] -= delta
            else:
                if self.rng.random() < self.phi:
                    # NumPy vectorized candidate search
                    candidate_mask = np.abs(self.opinions - x_i) < self.epsilon
                    candidate_mask[i] = False
                    if self._adj_cache[i]:
                        candidate_mask[list(self._adj_cache[i])] = False
                    candidates = np.flatnonzero(candidate_mask)

                    if candidates.size > 0:
                        self._remove_edge_cached(i, j)
                        new_neighbor = int(self.rng.choice(candidates))
                        self._add_edge_cached(i, new_neighbor)

        if self._edges_dirty:
            self._edge_list = list(self.G.edges())
            self._edges_dirty = False

        # Boundary constraints
        self.opinions = np.clip(self.opinions, 0.0, 1.0)


# Model registry
MODEL_REGISTRY = {
    "Deffuant": DeffuantModel,
    "Hegselmann-Krause": HegselmannKrauseModel,
    "Holme-Newman": HolmeNewmanModel,
    "Kozma-Barrat": KozmaBarratModel,
}


def get_model(model_name: str, **kwargs):
    """Factory function to get model by name"""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](**kwargs)


# Demo / testing
if __name__ == "__main__":
    print("=" * 60)
    print("Classical Opinion Dynamics Models - Demo")
    print("=" * 60)

    models_to_test = ["Deffuant", "Hegselmann-Krause", "Holme-Newman", "Kozma-Barrat"]

    for model_name in models_to_test:
        print(f"\n--- {model_name} Model ---")

        if model_name == "Deffuant":
            model = get_model(model_name, N=500, epsilon=0.2, mu=0.5, seed=42)
        elif model_name == "Hegselmann-Krause":
            model = get_model(model_name, N=500, epsilon=0.2, seed=42)
        elif model_name == "Holme-Newman":
            model = get_model(model_name, N=500, phi=0.5, seed=42)
        elif model_name == "Kozma-Barrat":
            model = get_model(model_name, N=500, epsilon=0.3, phi=0.5, seed=42)
        else:
            model = get_model(model_name, N=500, seed=42)

        initial = model.get_metrics()
        print(f"Initial: Var={initial['global_variance']:.4f}, Communities={initial['n_communities']}, Edges={initial['n_edges']}")

        for _ in range(200):
            model.step()

        final = model.get_metrics()
        print(f"Final:   Var={final['global_variance']:.4f}, Communities={final['n_communities']}, Edges={final['n_edges']}")
        print(f"Opinion range: [{final['opinion_range'][0]:.3f}, {final['opinion_range'][1]:.3f}]")
