# -*- coding: utf-8 -*-
"""Legacy synthetic-network VTFF model used by historical sweep and figure scripts."""

import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple, Union, Optional

class OpinionNetwork:
    """
    自适应观点-结构共演化网络模型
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
        fission_interval: int = 10,       # 裂变检测间隔
        min_cluster_size: int = 10,       # 最小社群保护阈值
        network_type: str = "Barabasi-Albert",  # 网络拓扑类型
        record_snapshots: bool = False,   # [新增] 快照记录开关
        snapshot_interval: int = 50,      # [新增] 快照采样间隔
        seed: int = None
    ):
        if seed is not None:
            np.random.seed(seed)
        
        self.N = N
        self.M = M
        self.p_triad = p_triad
        self.epsilon = epsilon
        self.mu = mu
        self.alpha = alpha
        self.network_type = network_type
        
        self.fission_interval = fission_interval
        self.min_cluster_size = min_cluster_size
        
        self.record_snapshots = record_snapshots
        self.snapshot_interval = snapshot_interval
        self.network_snapshots = {} # 格式: {step: {'edges': [...], 'opinions': [...]}}
        
        self.t = 0
        self.fission_history = [] 
        
        self.G = None
        self.opinions = None
        self.stubbornness = None
        self.tolerance = None
        
        self._initialize_network()
        self._initialize_opinions()
        self._initialize_stubbornness(stubbornness_range)
        self._initialize_tolerance(tolerance_beta_params)
        
    def _initialize_network(self) -> None:
        """网络拓扑初始化"""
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
        raw = np.random.normal(loc=0.5, scale=0.15, size=self.N)
        self.opinions = np.clip(raw, 0.0, 1.0)
        
    def _initialize_stubbornness(self, range_val: Tuple[float, float]) -> None:
        self.stubbornness = np.random.uniform(range_val[0], range_val[1], self.N)

    def _initialize_tolerance(self, beta_params: Tuple[float, float]) -> None:
        a, b = beta_params
        self.tolerance = np.random.beta(a, b, self.N)
        
    def step(
        self,
        gamma: float = 0.1,
        p_media: float = 0.2,
        G_signal: Union[float, List[float]] = [0.1, 0.9],
        signal_weights: Optional[List[float]] = None,
        sigma_th: float = 0.06,
        lambda_tanh: float = 5.0
    ) -> None:
        """执行单个时间步"""
        self.t += 1
        
        self._internal_dynamics()
        
        self._external_dynamics(gamma, p_media, G_signal, signal_weights, lambda_tanh)
        
        if self.t % self.fission_interval == 0:
            self._fission_mechanism(sigma_th)
        
        if self.record_snapshots and (self.t % self.snapshot_interval == 0):
            self.network_snapshots[self.t] = {
                "step": self.t,
                "edges": list(self.G.edges()),      # List of tuples
                "opinions": self.opinions.copy()    # Numpy array copy
            }
        
        self.opinions = np.clip(self.opinions, 0.0, 1.0)
        
    def _internal_dynamics(self) -> None:
        nodes = list(self.G.nodes())
        np.random.shuffle(nodes)
        
        for i in nodes:
            if not self.G.has_node(i): continue 
            neighbors = list(self.G.neighbors(i))
            if not neighbors: continue
            
            j = np.random.choice(neighbors)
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
        lambda_tanh: float
    ) -> None:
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
            if np.random.rand() < p_media:
                x_i = self.opinions[i]
                omega_i = self.tolerance[i]
                
                current_G = np.random.choice(signals, p=weights)
                
                dist = abs(x_i - current_G)
                response_trait = np.tanh(lambda_tanh * (omega_i - dist))
                
                delta = gamma * (current_G - x_i) * (1.0 - self.stubbornness[i]) * response_trait
                self.opinions[i] += delta

    def _fission_mechanism(self, sigma_th: float) -> None:
        components = list(nx.connected_components(self.G))
        initial_count = len(components)
        fission_occurred = False
        
        for comp in components:
            comp_nodes = list(comp)
            if len(comp_nodes) < self.min_cluster_size:
                continue
                
            variance = np.var(self.opinions[comp_nodes])
            
            if variance > sigma_th:
                success = self._split_community(comp_nodes)
                if success:
                    fission_occurred = True

        if fission_occurred:
            new_count = nx.number_connected_components(self.G)
            if new_count > initial_count:
                self.fission_history.append((self.t, new_count))

    def _split_community(self, comp_nodes: List[int]) -> bool:
        comp_opinions = self.opinions[comp_nodes]
        if len(comp_nodes) < 2: return False
        
        try:
            kmeans = KMeans(n_clusters=2, n_init=10)
            labels = kmeans.fit_predict(comp_opinions.reshape(-1, 1))
        except:
            return False
            
        if len(set(labels)) < 2: return False
            
        node_to_group = {n: l for n, l in zip(comp_nodes, labels)}
        lost_degrees = {n: 0 for n in comp_nodes}
        
        subgraph = self.G.subgraph(comp_nodes)
        edges_to_remove = []
        for u, v in subgraph.edges():
            if node_to_group[u] != node_to_group[v]:
                edges_to_remove.append((u, v))
                lost_degrees[u] += 1
                lost_degrees[v] += 1
        
        if not edges_to_remove: return False
            
        self.G.remove_edges_from(edges_to_remove)
        
        groups = [[n for n in comp_nodes if node_to_group[n] == g] for g in [0, 1]]
        for group in groups:
            self._rewire_group(group, lost_degrees)
            
        return True

    def _rewire_group(self, group_nodes: List[int], lost_degrees: Dict[int, int]) -> None:
        if len(group_nodes) < 2: return
        total_lost = sum(lost_degrees[n] for n in group_nodes)
        num_new_edges = int(total_lost / 2)
        
        added = 0
        attempts = 0
        max_attempts = num_new_edges * 10 
        
        while added < num_new_edges and attempts < max_attempts:
            attempts += 1
            u, v = np.random.choice(group_nodes, 2, replace=False)
            if not self.G.has_edge(u, v):
                self.G.add_edge(u, v)
                added += 1

    def get_metrics(self) -> Dict:
        """获取系统指标"""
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
                p1, p2 = len(c1)/self.N, len(c2)/self.N
                m1, m2 = np.mean(self.opinions[c1]), np.mean(self.opinions[c2])
                polarization = abs(m1 - m2) * np.sqrt(p1 * p2)
                
        return {
            'step': self.t,
            'global_variance': global_variance,
            'local_variance': local_variance,
            'polarization': polarization,
            'n_communities': len(components),
            'opinions': self.opinions.copy(),
            'fission_history': self.fission_history
        }