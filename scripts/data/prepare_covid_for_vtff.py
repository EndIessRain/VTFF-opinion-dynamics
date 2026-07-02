# -*- coding: utf-8 -*-
"""
prepare_covid_for_vtff.py
-------------------------
将 COVID-19 疫苗立场数据转换为 VTFF 可直接加载的输入文件：
- nodes.csv: node, x0, S, Omega
- edges.csv: source, target

核心策略：
1) 观点映射采用三角分布采样，避免标签值塌缩在固定点
2) 在保序前提下做方差匹配校准，使 x0 方差贴近 VTFF 期望区间
2) 网络采用 Watts-Strogatz 小世界图 + 同质性重连
3) 输出基础诊断统计与观点分布图
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "external_data" / "covid-vax-stance" / "dataset"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "covid"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="将 COVID-19 疫苗立场数据集转换为 VTFF 输入文件"
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="数据目录路径（默认：covid-vax-stance/dataset）",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录路径（默认：./covid_vtff_input）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子（默认：42）",
    )
    parser.add_argument(
        "--use_all_data",
        action="store_true",
        help="若指定，则合并三个 CSV；否则仅使用 cotfas_data.csv",
    )
    parser.add_argument(
        "--target_variance",
        type=float,
        default=0.0225,
        help="目标初始观点方差（默认 0.0225，对应 VTFF 常用 N(0.5,0.15^2)）",
    )
    parser.add_argument(
        "--target_center",
        type=float,
        default=0.5,
        help="方差校准的中心点（默认 0.5）",
    )
    return parser.parse_args()


def normalize_label(value: object) -> str | None:
    """将原始标签标准化为 AntiVax/Neutral/ProVax，非法值返回 None。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    lower = text.lower()
    if lower in {"antivax", "anti-vax", "anti_vax"}:
        return "AntiVax"
    if lower in {"provax", "pro-vax", "pro_vax"}:
        return "ProVax"
    if lower in {"neutral", "none"}:
        return "Neutral"
    return None


def read_single_dataset(csv_path: Path, label_col: str) -> pd.DataFrame:
    """读取单个数据文件，仅保留 id/tweet/label 三列并清洗空标签。"""
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到数据文件: {csv_path}")

    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise ValueError(f"{csv_path.name} 缺少标签列 {label_col}")

    out = pd.DataFrame(
        {
            "id": df.get("id"),
            "tweet": df.get("tweet"),
            "label": df[label_col],
        }
    )

    out["label"] = out["label"].map(normalize_label)
    out = out.dropna(subset=["label"]).reset_index(drop=True)
    return out


def load_covid_data(data_dir: Path, use_all_data: bool) -> pd.DataFrame:
    """加载 COVID 立场数据；默认仅 cotfas，可选合并三份标注数据。"""
    cotfas = read_single_dataset(data_dir / "cotfas_data.csv", label_col="label")

    if not use_all_data:
        data = cotfas.copy()
    else:
        labelled = read_single_dataset(
            data_dir / "our_labelled_data.csv", label_col="majority_label"
        )
        labelled_add = read_single_dataset(
            data_dir / "our_labelled_data_additional.csv", label_col="majority_label"
        )
        data = pd.concat([cotfas, labelled, labelled_add], ignore_index=True)

        if "id" in data.columns:
            data = data.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

    if data.empty:
        raise ValueError("清洗后数据为空，请检查标签列和文件内容")

    return data


def sample_opinion_by_label(label: str, rng: np.random.Generator) -> float:
    """按标签进行三角分布采样，返回 [0,1] 范围观点值。"""
    if label == "AntiVax":
        x = rng.triangular(left=0.0, mode=0.0, right=0.25)
    elif label == "ProVax":
        x = rng.triangular(left=0.75, mode=1.0, right=1.0)
    elif label == "Neutral":
        x = rng.triangular(left=0.25, mode=0.5, right=0.75)
    else:
        raise ValueError(f"未知标签: {label}")

    return float(np.clip(x, 0.0, 1.0))


def generate_opinions(labels: List[str], rng: np.random.Generator) -> np.ndarray:
    """根据标签列表批量生成连续观点。"""
    return np.array([sample_opinion_by_label(lb, rng) for lb in labels], dtype=float)


def calibrate_variance_monotonic(
    opinions: np.ndarray,
    target_variance: float,
    center: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    """
    单调方差校准（趋势保持）：
    - 先按标签生成连续意见（保留类别语义）
    - 再围绕 center 做线性收缩/放大，使整体方差贴近目标值

    该变换为 x' = center + scale * (x - center)，当 scale > 0 时严格保序。
    """
    if not 0.0 <= target_variance <= 0.25:
        raise ValueError("target_variance 必须位于 [0, 0.25]")
    if not 0.0 <= center <= 1.0:
        raise ValueError("center 必须位于 [0, 1]")

    current_var = float(np.var(opinions))
    if current_var <= 1e-12:
        return opinions.copy(), 1.0, current_var

    scale = float(np.sqrt(target_variance / current_var))
    adjusted = center + scale * (opinions - center)
    adjusted = np.clip(adjusted, 0.0, 1.0)
    return adjusted, scale, current_var


def homophily_rewire(
    graph: nx.Graph,
    opinions: np.ndarray,
    rewire_fraction: float = 0.3,
    seed: int = 42,
) -> nx.Graph:
    """
    同质性重连：
    - 从现有边中随机挑选一部分候选边
    - 观点差距越大，越可能断边重连
    - 重连时优先连接观点更相近的节点
    """
    rng = np.random.default_rng(seed)
    edges = list(graph.edges())
    rng.shuffle(edges)

    n_to_rewire = int(len(edges) * rewire_fraction)
    rewired = 0
    n_nodes = len(opinions)

    for u, v in edges:
        if rewired >= n_to_rewire:
            break
        if not graph.has_edge(u, v):
            continue

        dist = abs(opinions[u] - opinions[v])
        if rng.random() >= dist:
            continue

        graph.remove_edge(u, v)

        candidates = [
            n for n in range(n_nodes)
            if n != u and not graph.has_edge(u, n)
        ]

        if not candidates:
            graph.add_edge(u, v)
            continue

        dists = [(c, abs(opinions[u] - opinions[c])) for c in candidates]
        dists.sort(key=lambda x: x[1])

        top_k = max(1, len(dists) // 10)
        pick_idx = int(rng.integers(0, top_k))
        new_neighbor = dists[pick_idx][0]

        graph.add_edge(u, new_neighbor)
        rewired += 1

    return graph


def build_network_and_features(
    data: pd.DataFrame,
    seed: int,
    target_variance: float,
    target_center: float,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], Dict[str, int]]:
    """构建 WS+同质性网络，并生成 nodes/edges DataFrame 与诊断指标。"""
    rng = np.random.default_rng(seed)

    n = len(data)
    labels = data["label"].astype(str).tolist()
    raw_opinions = generate_opinions(labels, rng)

    opinions, variance_scale, raw_var = calibrate_variance_monotonic(
        raw_opinions,
        target_variance=target_variance,
        center=target_center,
    )

    k = 6
    p = 0.1
    graph = nx.watts_strogatz_graph(n=n, k=k, p=p, seed=seed)

    graph = homophily_rewire(graph, opinions=opinions, rewire_fraction=0.3, seed=seed)

    stubbornness = rng.uniform(0.0, 1.0, n)
    tolerance = rng.beta(2.0, 2.0, n)

    node_names = [f"n{i}" for i in range(n)]

    nodes_df = pd.DataFrame(
        {
            "node": node_names,
            "x0": opinions,
            "S": stubbornness,
            "Omega": tolerance,
        }
    )

    edges_df = pd.DataFrame(
        {
            "source": [f"n{u}" for u, _ in graph.edges()],
            "target": [f"n{v}" for _, v in graph.edges()],
        }
    )

    edge_count = graph.number_of_edges()
    avg_degree = (2.0 * edge_count / n) if n > 0 else 0.0

    stats = {
        "n_nodes": float(n),
        "n_edges": float(edge_count),
        "avg_degree": float(avg_degree),
        "x_raw_mean": float(np.mean(raw_opinions)),
        "x_raw_std": float(np.std(raw_opinions)),
        "x_raw_var": float(raw_var),
        "x_mean": float(np.mean(opinions)),
        "x_std": float(np.std(opinions)),
        "x_var": float(np.var(opinions)),
        "variance_scale": float(variance_scale),
        "target_variance": float(target_variance),
        "target_center": float(target_center),
    }

    label_counts = data["label"].value_counts().to_dict()

    return nodes_df, edges_df, stats, label_counts


def save_opinion_histogram(opinions: np.ndarray, output_path: Path) -> None:
    """保存观点直方图。"""
    plt.figure(figsize=(8, 5), dpi=150)
    plt.hist(opinions, bins=30, range=(0.0, 1.0), color="#2c7fb8", edgecolor="white", alpha=0.9)
    plt.title("Initial Opinion Distribution (x0)")
    plt.xlabel("x0")
    plt.ylabel("Count")
    plt.xlim(0.0, 1.0)
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    args = parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    seed = args.seed
    target_variance = args.target_variance
    target_center = args.target_center

    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_covid_data(data_dir=data_dir, use_all_data=args.use_all_data)

    nodes_df, edges_df, stats, label_counts = build_network_and_features(
        data=data,
        seed=seed,
        target_variance=target_variance,
        target_center=target_center,
    )

    nodes_path = output_dir / "nodes.csv"
    edges_path = output_dir / "edges.csv"
    nodes_df.to_csv(nodes_path, index=False)
    edges_df.to_csv(edges_path, index=False)

    hist_path = output_dir / "opinion_distribution.png"
    save_opinion_histogram(nodes_df["x0"].to_numpy(), hist_path)

    print("=" * 72)
    print("COVID -> VTFF 输入文件生成完成")
    print("=" * 72)
    print(f"数据目录: {data_dir}")
    print(f"输出目录: {output_dir}")
    print(f"随机种子: {seed}")
    print(f"使用全部数据: {args.use_all_data}")
    print(f"目标方差: {target_variance:.6f}")
    print(f"校准中心: {target_center:.4f}")
    print("-" * 72)

    print("[1] 网络规模统计")
    print(f"  节点数: {int(stats['n_nodes'])}")
    print(f"  边数: {int(stats['n_edges'])}")
    print(f"  平均度: {stats['avg_degree']:.4f}")

    print("[2] 初始观点统计")
    print(f"  raw_mean: {stats['x_raw_mean']:.6f}")
    print(f"  raw_std : {stats['x_raw_std']:.6f}")
    print(f"  raw_var : {stats['x_raw_var']:.6f}")
    print(f"  scale   : {stats['variance_scale']:.6f}")
    print(f"  mean: {stats['x_mean']:.6f}")
    print(f"  std : {stats['x_std']:.6f}")
    print(f"  var : {stats['x_var']:.6f}")

    print("[3] 标签数量分布")
    for label in ["AntiVax", "Neutral", "ProVax"]:
        print(f"  {label:8s}: {int(label_counts.get(label, 0))}")

    print("[4] 文件输出")
    print(f"  nodes.csv: {nodes_path}")
    print(f"  edges.csv: {edges_path}")
    print(f"  histogram: {hist_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
