import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd


DATA_FILES = [
	"SNAP_Reddit_Hyperlinks/soc-redditHyperlinks-body.tsv",
	"SNAP_Reddit_Hyperlinks/soc-redditHyperlinks-title.tsv",
]


LEFT_SEEDS = {
	"politics",
	"democrats",
	"hillaryclinton",
	"sandersforpresident",
	"liberal",
	"progressive",
	"bluepolitics",
	"politicaldiscussion",
}

RIGHT_SEEDS = {
	"the_donald",
	"republican",
	"conservative",
	"trump",
	"asktrumpsupporters",
	"libertarian",
	"metacanada",
}


def load_high_pressure_window(base_dir: Path) -> pd.DataFrame:
	frames = []
	for rel in DATA_FILES:
		path = base_dir / rel
		df = pd.read_csv(path, sep="\t", usecols=["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "TIMESTAMP", "LINK_SENTIMENT"])
		frames.append(df)

	data = pd.concat(frames, ignore_index=True)
	data["TIMESTAMP"] = pd.to_datetime(data["TIMESTAMP"], errors="coerce", utc=True)
	data = data.dropna(subset=["TIMESTAMP"])

	# 2015 H1 window: 2015-01-01 to 2015-06-01
	start = pd.Timestamp("2015-01-01", tz="UTC")
	end = pd.Timestamp("2015-06-01", tz="UTC")
	data = data[(data["TIMESTAMP"] >= start) & (data["TIMESTAMP"] < end)].copy()

	data["SOURCE_SUBREDDIT"] = data["SOURCE_SUBREDDIT"].astype(str).str.lower()
	data["TARGET_SUBREDDIT"] = data["TARGET_SUBREDDIT"].astype(str).str.lower()
	data["LINK_SENTIMENT"] = pd.to_numeric(data["LINK_SENTIMENT"], errors="coerce").fillna(0).astype(int)

	return data


def political_mask(df: pd.DataFrame) -> pd.Series:
	keywords = [
		"polit",
		"election",
		"trump",
		"donald",
		"hillary",
		"clinton",
		"sanders",
		"bernie",
		"conserv",
		"liber",
		"democrat",
		"republic",
		"debate",
	]
	pattern = "|".join(keywords)
	return (
		df["SOURCE_SUBREDDIT"].str.contains(pattern, regex=True, na=False)
		| df["TARGET_SUBREDDIT"].str.contains(pattern, regex=True, na=False)
		| df["SOURCE_SUBREDDIT"].isin(LEFT_SEEDS | RIGHT_SEEDS)
		| df["TARGET_SUBREDDIT"].isin(LEFT_SEEDS | RIGHT_SEEDS)
	)


def build_node_activity(df: pd.DataFrame) -> pd.Series:
	source_count = df.groupby("SOURCE_SUBREDDIT").size()
	target_count = df.groupby("TARGET_SUBREDDIT").size()
	activity = source_count.add(target_count, fill_value=0)
	return activity.sort_values(ascending=False)


def aggregate_edges(df: pd.DataFrame) -> pd.DataFrame:
	edges = (
		df.groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"], as_index=False)
		.agg(
			weight=("LINK_SENTIMENT", "size"),
			neg_cnt=("LINK_SENTIMENT", lambda x: int((x < 0).sum())),
		)
	)
	return edges


def make_graph(edges: pd.DataFrame) -> nx.Graph:
	g = nx.Graph()
	for row in edges.itertuples(index=False):
		u, v, w, neg = row
		if u == v:
			continue
		if g.has_edge(u, v):
			g[u][v]["weight"] += int(w)
			g[u][v]["neg_cnt"] += int(neg)
		else:
			g.add_edge(u, v, weight=int(w), neg_cnt=int(neg))
	return g


def graph_metrics(g: nx.Graph) -> Dict[str, float]:
	n = g.number_of_nodes()
	m = g.number_of_edges()
	if n == 0:
		return {"n": 0, "m": 0, "avg_degree": 0.0, "density": 0.0, "lcc_ratio": 0.0}

	avg_degree = 2.0 * m / n
	density = nx.density(g)
	if n > 0 and m > 0:
		lcc_size = len(max(nx.connected_components(g), key=len))
	else:
		lcc_size = 0
	return {
		"n": int(n),
		"m": int(m),
		"avg_degree": float(avg_degree),
		"density": float(density),
		"lcc_ratio": float(lcc_size / n if n else 0.0),
	}


def pass_connectivity(metrics: Dict[str, float]) -> bool:
	return (
		metrics["lcc_ratio"] >= 0.80
		and metrics["avg_degree"] >= 2.0
		and metrics["density"] >= 5e-4
		and 3000 <= metrics["n"] <= 5000
	)


def interaction_entropy(node: str, out_df: pd.DataFrame) -> float:
	sub = out_df[out_df["SOURCE_SUBREDDIT"] == node]
	if sub.empty:
		return 0.0
	p = sub["weight"].to_numpy(dtype=float)
	p = p / p.sum()
	return float(-(p * np.log2(np.clip(p, 1e-12, None))).sum())


def leaning_score(node: str, edge_df: pd.DataFrame) -> float:
	src = edge_df[edge_df["SOURCE_SUBREDDIT"] == node]
	tgt = edge_df[edge_df["TARGET_SUBREDDIT"] == node]

	to_left = src[src["TARGET_SUBREDDIT"].isin(LEFT_SEEDS)]["weight"].sum()
	to_right = src[src["TARGET_SUBREDDIT"].isin(RIGHT_SEEDS)]["weight"].sum()
	from_left = tgt[tgt["SOURCE_SUBREDDIT"].isin(LEFT_SEEDS)]["weight"].sum()
	from_right = tgt[tgt["SOURCE_SUBREDDIT"].isin(RIGHT_SEEDS)]["weight"].sum()

	left_total = float(to_left + from_left)
	right_total = float(to_right + from_right)
	denom = left_total + right_total
	if denom <= 0:
		return 0.0
	return (right_total - left_total) / denom


def hostility_ratio(node: str, edge_df: pd.DataFrame) -> float:
	inc = edge_df[(edge_df["SOURCE_SUBREDDIT"] == node) | (edge_df["TARGET_SUBREDDIT"] == node)]
	total = inc["weight"].sum()
	if total <= 0:
		return 0.0
	return float(inc["neg_cnt"].sum() / total)


def compute_features(nodes: Iterable[str], edge_df: pd.DataFrame) -> pd.DataFrame:
	out_df = edge_df[["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "weight"]].copy()
	rows = []
	for node in nodes:
		rows.append(
			{
				"node": node,
				"interaction_entropy": interaction_entropy(node, out_df),
				"lr_skew": leaning_score(node, edge_df),
				"hostility_ratio": hostility_ratio(node, edge_df),
			}
		)
	return pd.DataFrame(rows)


def run_phase1(base_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
	df = load_high_pressure_window(base_dir)
	strict_pol_df = df[political_mask(df)].copy()
	if strict_pol_df.empty:
		raise RuntimeError("No rows found in the 2015-01 to 2015-06 political slice.")

	# Mode A: strict political keyword / seed filter.
	# Mode B: expanded political neighborhood (edges touching strict core).
	strict_nodes = set(strict_pol_df["SOURCE_SUBREDDIT"]).union(set(strict_pol_df["TARGET_SUBREDDIT"]))
	expanded_mask = df["SOURCE_SUBREDDIT"].isin(strict_nodes) | df["TARGET_SUBREDDIT"].isin(strict_nodes)
	expanded_pol_df = df[expanded_mask].copy()

	candidate_modes = [
		("strict", strict_pol_df),
		("expanded", expanded_pol_df),
	]

	attempts = [
		{"top_k": 3000, "min_w": 3},
		{"top_k": 3500, "min_w": 2},
		{"top_k": 4000, "min_w": 2},
		{"top_k": 4500, "min_w": 1},
		{"top_k": 5000, "min_w": 1},
	]

	best = None
	best_metrics = None
	best_edges = None
	best_nodes = None

	for mode_name, mode_df in candidate_modes:
		activity = build_node_activity(mode_df)

		for cfg in attempts:
			selected_nodes = set(activity.head(cfg["top_k"]).index.tolist())
			sub = mode_df[
				mode_df["SOURCE_SUBREDDIT"].isin(selected_nodes)
				& mode_df["TARGET_SUBREDDIT"].isin(selected_nodes)
			].copy()
			edges = aggregate_edges(sub)
			edges = edges[edges["weight"] >= cfg["min_w"]].copy()

			g = make_graph(edges)
			if g.number_of_nodes() == 0:
				continue

			lcc_nodes = max(nx.connected_components(g), key=len)
			g_lcc = g.subgraph(lcc_nodes).copy()

			metrics = graph_metrics(g_lcc)
			metrics["attempt_mode"] = mode_name
			metrics["attempt_top_k"] = cfg["top_k"]
			metrics["attempt_min_w"] = cfg["min_w"]

			print(
				f"[Phase1 Attempt] mode={mode_name} top_k={cfg['top_k']} min_w={cfg['min_w']} "
				f"n={metrics['n']} m={metrics['m']} lcc_ratio={metrics['lcc_ratio']:.4f} "
				f"avg_degree={metrics['avg_degree']:.4f} density={metrics['density']:.6f}"
			)

			best = g_lcc
			best_metrics = metrics
			best_edges = edges[
				edges["SOURCE_SUBREDDIT"].isin(g_lcc.nodes())
				& edges["TARGET_SUBREDDIT"].isin(g_lcc.nodes())
			].copy()
			best_nodes = set(g_lcc.nodes())

			if pass_connectivity(metrics):
				break

		if best_metrics is not None and pass_connectivity(best_metrics):
			break

	if best is None or best_edges is None or best_nodes is None or best_metrics is None:
		raise RuntimeError("Failed to build any valid graph from political slice.")

	feature_df = compute_features(best_nodes, best_edges)

	edge_export = []
	for u, v, d in best.edges(data=True):
		edge_export.append({"source": u, "target": v, "weight": d.get("weight", 1), "neg_cnt": d.get("neg_cnt", 0)})
	edge_df = pd.DataFrame(edge_export)

	return feature_df, edge_df, best_metrics


def main() -> None:
	base_dir = Path(__file__).resolve().parents[2]
	out_dir = base_dir / "outputs" / "processed_2015"
	out_dir.mkdir(parents=True, exist_ok=True)

	features, edges, metrics = run_phase1(base_dir)

	feature_path = out_dir / "phase1_node_features.csv"
	edge_path = out_dir / "phase1_lcc_edges.csv"
	summary_path = out_dir / "phase1_summary.json"

	features.to_csv(feature_path, index=False)
	edges.to_csv(edge_path, index=False)
	with open(summary_path, "w", encoding="utf-8") as f:
		json.dump(metrics, f, ensure_ascii=False, indent=2)

	print("\n[Phase1 Final - 2015 H1]")
	print(f"Nodes={metrics['n']}, Edges={metrics['m']}")
	print(f"Connectivity(LCC ratio)={metrics['lcc_ratio']:.4f}")
	print(f"Average degree={metrics['avg_degree']:.4f}")
	print(f"Density={metrics['density']:.6f}")
	print(f"Saved: {feature_path}")
	print(f"Saved: {edge_path}")
	print(f"Saved: {summary_path}")


if __name__ == "__main__":
	main()
