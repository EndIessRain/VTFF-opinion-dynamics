import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


@dataclass
class SimParams:
	epsilon: float = 0.5
	mu: float = 0.3
	alpha: float = 1.0
	p_media: float = 0.3
	g_a: float = 0.1
	g_b: float = 0.9
	lambda_tanh: float = 5.0
	sigma_th: float = 0.06
	fission_interval: int = 10
	min_cluster_size: int = 15
	t_max: int = 300


class RealNetworkVTFF:
	def __init__(self, edges_df: pd.DataFrame, node_df: pd.DataFrame, seed: int = 42, params: SimParams = SimParams()):
		self.rng = np.random.default_rng(seed)
		self.params = params

		nodes = node_df["node"].tolist()
		self.node_to_idx = {n: i for i, n in enumerate(nodes)}
		self.idx_to_node = np.array(nodes)
		self.n = len(nodes)

		self.x = node_df["x0"].to_numpy(dtype=float).copy()
		self.s = node_df["S"].to_numpy(dtype=float).copy()
		self.omega = node_df["Omega"].to_numpy(dtype=float).copy()

		self.G = nx.Graph()
		self.G.add_nodes_from(range(self.n))

		for row in edges_df.itertuples(index=False):
			u_name = row.source
			v_name = row.target
			if u_name not in self.node_to_idx or v_name not in self.node_to_idx:
				continue
			u = self.node_to_idx[u_name]
			v = self.node_to_idx[v_name]
			if u == v:
				continue
			w = getattr(row, "weight", 1)
			neg_cnt = getattr(row, "neg_cnt", 0)
			if self.G.has_edge(u, v):
				self.G[u][v]["weight"] += int(w)
				self.G[u][v]["neg_cnt"] += int(neg_cnt)
			else:
				self.G.add_edge(u, v, weight=int(w), neg_cnt=int(neg_cnt))

		self.t = 0
		self.first_fission_t = None

	def step(self, gamma: float) -> None:
		self.t += 1
		self._internal_dynamics()
		self._external_dynamics(gamma)

		if self.t % self.params.fission_interval == 0:
			old_components = nx.number_connected_components(self.G)
			self._fission_mechanism()
			new_components = nx.number_connected_components(self.G)
			if new_components > old_components and self.first_fission_t is None:
				self.first_fission_t = self.t

		self.x = np.clip(self.x, 0.0, 1.0)

	def _internal_dynamics(self) -> None:
		nodes = np.arange(self.n)
		self.rng.shuffle(nodes)

		for i in nodes:
			if i not in self.G:
				continue
			neigh = list(self.G.neighbors(i))
			if not neigh:
				continue
			j = int(self.rng.choice(neigh))
			xi = self.x[i]
			xj = self.x[j]

			if abs(xi - xj) < self.params.epsilon:
				k_i = self.G.degree[i]
				k_j = self.G.degree[j]
				denom = (k_i ** self.params.alpha) + (k_j ** self.params.alpha) + 1e-12
				w = (k_j ** self.params.alpha) / denom
				self.x[i] += self.params.mu * (1.0 - self.s[i]) * w * (xj - xi)

	def _external_dynamics(self, gamma: float) -> None:
		signals = np.array([self.params.g_a, self.params.g_b], dtype=float)
		for i in range(self.n):
			if self.rng.random() < self.params.p_media:
				g = signals[0] if self.rng.random() < 0.5 else signals[1]
				dist = abs(self.x[i] - g)
				polarity = np.tanh(self.params.lambda_tanh * (self.omega[i] - dist))
				delta = gamma * (g - self.x[i]) * (1.0 - self.s[i]) * polarity
				self.x[i] += delta

	def _fission_mechanism(self) -> None:
		components = list(nx.connected_components(self.G))
		for comp in components:
			comp_nodes = list(comp)
			if len(comp_nodes) < self.params.min_cluster_size:
				continue
			var = float(np.var(self.x[comp_nodes]))
			if var > self.params.sigma_th:
				self._split_community(comp_nodes)

	def _split_community(self, comp_nodes: List[int]) -> None:
		if len(comp_nodes) < 2:
			return
		x_vals = self.x[comp_nodes].reshape(-1, 1)
		try:
			km = KMeans(n_clusters=2, n_init=10, random_state=0)
			labels = km.fit_predict(x_vals)
		except Exception:
			return
		if len(set(labels)) < 2:
			return

		node_to_group = {n: l for n, l in zip(comp_nodes, labels)}
		lost_degrees = {n: 0 for n in comp_nodes}

		subg = self.G.subgraph(comp_nodes)
		remove_edges = []
		for u, v in subg.edges():
			if node_to_group[u] != node_to_group[v]:
				remove_edges.append((u, v))
				lost_degrees[u] += 1
				lost_degrees[v] += 1
		if not remove_edges:
			return

		self.G.remove_edges_from(remove_edges)

		for g_label in [0, 1]:
			group_nodes = [n for n in comp_nodes if node_to_group[n] == g_label]
			self._rewire_group(group_nodes, lost_degrees)

	def _rewire_group(self, group_nodes: List[int], lost_degrees: Dict[int, int]) -> None:
		if len(group_nodes) < 2:
			return
		total_lost = int(sum(lost_degrees[n] for n in group_nodes) / 2)
		if total_lost <= 0:
			return

		added = 0
		attempts = 0
		max_attempts = total_lost * 20
		while added < total_lost and attempts < max_attempts:
			attempts += 1
			u, v = self.rng.choice(group_nodes, size=2, replace=False)
			u = int(u)
			v = int(v)
			if not self.G.has_edge(u, v):
				self.G.add_edge(u, v)
				added += 1

	def metrics(self) -> Dict[str, float]:
		comps = list(nx.connected_components(self.G))
		global_var = float(np.var(self.x))
		weighted_local = 0.0
		total = 0
		for comp in comps:
			nodes = list(comp)
			size = len(nodes)
			if size > 1:
				weighted_local += float(np.var(self.x[nodes])) * size
			total += size
		local_var = weighted_local / total if total > 0 else 0.0
		return {
			"global_variance": global_var,
			"local_variance": local_var,
			"n_communities": len(comps),
			"n_edges": self.G.number_of_edges(),
		}


def run_one_sim(edges_df: pd.DataFrame, nodes_df: pd.DataFrame, gamma: float, seed: int, params: SimParams):
	sim = RealNetworkVTFF(edges_df, nodes_df, seed=seed, params=params)
	history = []
	graph_snapshots = {}

	snapshot_nodes = None
	for t in range(params.t_max + 1):
		if t == 0:
			met = sim.metrics()
			met["t"] = t
			history.append(met)

			deg_sorted = sorted(sim.G.degree, key=lambda x: x[1], reverse=True)
			snapshot_nodes = [n for n, _ in deg_sorted[:320]]
			graph_snapshots["before"] = (sim.G.subgraph(snapshot_nodes).copy(), sim.x[snapshot_nodes].copy())
			continue

		sim.step(gamma)
		met = sim.metrics()
		met["t"] = t
		history.append(met)

	graph_snapshots["after"] = (sim.G.subgraph(snapshot_nodes).copy(), sim.x[snapshot_nodes].copy())

	hist_df = pd.DataFrame(history)
	return hist_df, graph_snapshots, sim.first_fission_t


def choose_gamma(edges_df: pd.DataFrame, nodes_df: pd.DataFrame, params: SimParams) -> Tuple[float, Dict]:
	candidate_gamma = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
	best_gamma = candidate_gamma[0]
	best_score = -1e9
	probe_report = {}

	for g in candidate_gamma:
		runs = []
		fission_count = 0
		for r in range(5):
			hist, _, first_fission_t = run_one_sim(edges_df, nodes_df, gamma=g, seed=1000 + r, params=params)
			runs.append(hist)
			if first_fission_t is not None:
				fission_count += 1

		stacked = np.stack([df[["global_variance", "local_variance", "n_communities"]].to_numpy() for df in runs], axis=0)
		mean_curve = stacked.mean(axis=0)
		g0 = mean_curve[0, 0]
		l0 = mean_curve[0, 1]
		gT = mean_curve[-1, 0]
		lT = mean_curve[-1, 1]
		cT = mean_curve[-1, 2]

		global_up = gT > g0 + 0.01
		local_down = lT < l0 - 0.005
		fragmented = cT >= 2.0
		fission_rate = fission_count / 5.0

		score = (gT - g0) - (lT - l0) + 0.1 * (cT - 1.0) + 0.5 * fission_rate
		probe_report[str(g)] = {
			"global_init": float(g0),
			"global_final": float(gT),
			"local_init": float(l0),
			"local_final": float(lT),
			"communities_final": float(cT),
			"fission_rate": float(fission_rate),
			"global_up": bool(global_up),
			"local_down": bool(local_down),
			"fragmented": bool(fragmented),
			"score": float(score),
		}

		if global_up and local_down and fragmented and score > best_score:
			best_score = score
			best_gamma = g

	return best_gamma, probe_report


def plot_scissors(mean_df: pd.DataFrame, std_df: pd.DataFrame, gamma: float, out_path: Path) -> None:
	t = mean_df["t"].to_numpy()
	gv = mean_df["global_variance"].to_numpy()
	lv = mean_df["local_variance"].to_numpy()
	gv_s = std_df["global_variance"].to_numpy()
	lv_s = std_df["local_variance"].to_numpy()

	plt.figure(figsize=(8.8, 5.2))
	plt.plot(t, gv, color="#2563eb", linewidth=2.2, label="Global Variance")
	plt.fill_between(t, gv - gv_s, gv + gv_s, color="#93c5fd", alpha=0.30)
	plt.plot(t, lv, color="#ea580c", linewidth=2.2, label="Local Variance")
	plt.fill_between(t, lv - lv_s, lv + lv_s, color="#fdba74", alpha=0.30)

	plt.title(f"Real Reddit VTFF Scissors Effect (gamma={gamma:.2f})")
	plt.xlabel("Time Step")
	plt.ylabel("Variance")
	plt.grid(alpha=0.25)
	plt.legend(frameon=False)
	plt.tight_layout()
	plt.savefig(out_path, format="pdf", dpi=300)
	plt.close()


def plot_topology(before_pack, after_pack, out_path: Path) -> None:
	g_before, x_before = before_pack
	g_after, x_after = after_pack

	common_nodes = sorted(set(g_before.nodes()).intersection(set(g_after.nodes())))
	if len(common_nodes) < 30:
		common_nodes = sorted(g_before.nodes())

	gb = g_before.subgraph(common_nodes).copy()
	ga = g_after.subgraph(common_nodes).copy()

	pos = nx.spring_layout(gb, seed=7, k=0.35, iterations=100)
	cmap = plt.cm.coolwarm

	fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
	nx.draw_networkx_edges(gb, pos, ax=axes[0], alpha=0.18, width=0.5, edge_color="#64748b")
	nx.draw_networkx_nodes(gb, pos, ax=axes[0], node_size=28, node_color=x_before[: len(common_nodes)], cmap=cmap, vmin=0, vmax=1)
	axes[0].set_title("Before Fission / Early State")
	axes[0].axis("off")

	nx.draw_networkx_edges(ga, pos, ax=axes[1], alpha=0.18, width=0.5, edge_color="#64748b")
	nx.draw_networkx_nodes(ga, pos, ax=axes[1], node_size=28, node_color=x_after[: len(common_nodes)], cmap=cmap, vmin=0, vmax=1)
	axes[1].set_title("After Evolution / Post Fission")
	axes[1].axis("off")

	fig.tight_layout()
	fig.savefig(out_path, format="pdf", dpi=300)
	plt.close(fig)


def main() -> None:
	base_dir = Path(__file__).resolve().parents[2]
	processed_dir = base_dir / "outputs" / "processed"
	fig_dir = base_dir / "outputs" / "figures"
	processed_dir.mkdir(parents=True, exist_ok=True)
	fig_dir.mkdir(parents=True, exist_ok=True)

	edges_df = pd.read_csv(processed_dir / "phase1_lcc_edges.csv")
	nodes_df = pd.read_csv(processed_dir / "phase2_mapped_parameters.csv")

	params = SimParams()
	gamma_star, probe_report = choose_gamma(edges_df, nodes_df, params)

	all_runs = []
	representative_snapshots = None
	representative_fission_t = None
	for r in range(20):
		hist, snapshots, first_fission_t = run_one_sim(edges_df, nodes_df, gamma=gamma_star, seed=3000 + r, params=params)
		hist["run"] = r
		all_runs.append(hist)
		if representative_snapshots is None:
			representative_snapshots = snapshots
			representative_fission_t = first_fission_t

	all_df = pd.concat(all_runs, ignore_index=True)
	mean_df = all_df.groupby("t", as_index=False)[["global_variance", "local_variance", "n_communities", "n_edges"]].mean()
	std_df = all_df.groupby("t", as_index=False)[["global_variance", "local_variance", "n_communities", "n_edges"]].std().fillna(0.0)

	scissors_ok = (
		float(mean_df["global_variance"].iloc[-1]) > float(mean_df["global_variance"].iloc[0])
		and float(mean_df["local_variance"].iloc[-1]) < float(mean_df["local_variance"].iloc[0])
	)

	out_ts = processed_dir / "phase3_timeseries_all_runs.csv"
	out_mean = processed_dir / "phase3_timeseries_mean.csv"
	out_summary = processed_dir / "phase3_summary.json"
	fig_scissors = fig_dir / "phase3_scissors_real_reddit.pdf"
	fig_topology = fig_dir / "phase3_topology_before_after.pdf"

	all_df.to_csv(out_ts, index=False)
	mean_df.to_csv(out_mean, index=False)
	plot_scissors(mean_df, std_df, gamma_star, fig_scissors)
	if representative_snapshots is not None:
		plot_topology(representative_snapshots["before"], representative_snapshots["after"], fig_topology)

	summary = {
		"selected_gamma": float(gamma_star),
		"probe_report": probe_report,
		"n_runs": 20,
		"t_max": params.t_max,
		"global_var_initial": float(mean_df["global_variance"].iloc[0]),
		"global_var_final": float(mean_df["global_variance"].iloc[-1]),
		"local_var_initial": float(mean_df["local_variance"].iloc[0]),
		"local_var_final": float(mean_df["local_variance"].iloc[-1]),
		"communities_final": float(mean_df["n_communities"].iloc[-1]),
		"edges_final": float(mean_df["n_edges"].iloc[-1]),
		"scissors_effect_detected": bool(scissors_ok),
		"representative_first_fission_t": int(representative_fission_t) if representative_fission_t is not None else None,
	}

	with open(out_summary, "w", encoding="utf-8") as f:
		json.dump(summary, f, ensure_ascii=False, indent=2)

	print("[Phase3 Final]")
	print(f"selected_gamma={gamma_star:.3f}")
	print(f"global_var: {summary['global_var_initial']:.6f} -> {summary['global_var_final']:.6f}")
	print(f"local_var: {summary['local_var_initial']:.6f} -> {summary['local_var_final']:.6f}")
	print(f"communities_final={summary['communities_final']:.3f}")
	print(f"scissors_effect_detected={summary['scissors_effect_detected']}")
	print(f"Saved: {out_ts}")
	print(f"Saved: {out_mean}")
	print(f"Saved: {out_summary}")
	print(f"Saved: {fig_scissors}")
	print(f"Saved: {fig_topology}")


if __name__ == "__main__":
	main()
