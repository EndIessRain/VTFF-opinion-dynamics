# -*- coding: utf-8 -*-
"""
phase1b_propagate_leaning.py
----------------------------
使用标签传播算法计算政治倾向分数

问题：原phase1中80%节点的lr_skew=0（因为只计算与种子社区的直接交互）
解决：使用标签传播从种子社区向整个网络扩散政治倾向

方法：
1. 以LEFT_SEEDS的节点标签为-1，RIGHT_SEEDS的节点标签为+1
2. 使用加权标签传播（基于交互强度）扩散到所有节点
3. 最终生成连续的政治倾向分数 [-1, +1]
Date: 2026-03
"""

import json
from pathlib import Path
from typing import Dict, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg
import matplotlib.pyplot as plt


LEFT_SEEDS = {
    "politics", "democrats", "hillaryclinton", "sandersforpresident",
    "liberal", "progressive", "bluepolitics", "politicaldiscussion",
}

RIGHT_SEEDS = {
    "the_donald", "republican", "conservative", "trump",
    "asktrumpsupporters", "libertarian", "metacanada",
}


def load_phase1_data(base_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """加载phase1输出的边和节点特征"""
    edge_path = base_dir / "outputs" / "processed" / "phase1_lcc_edges.csv"
    feat_path = base_dir / "outputs" / "processed" / "phase1_node_features.csv"

    edges = pd.read_csv(edge_path)
    features = pd.read_csv(feat_path)

    return edges, features


def build_weighted_graph(edges: pd.DataFrame) -> nx.Graph:
    """构建加权无向图"""
    G = nx.Graph()
    for _, row in edges.iterrows():
        u, v = row['source'], row['target']
        w = row.get('weight', 1)
        if G.has_edge(u, v):
            G[u][v]['weight'] += w
        else:
            G.add_edge(u, v, weight=w)
    return G


def label_propagation_leaning(
    G: nx.Graph,
    left_seeds: Set[str],
    right_seeds: Set[str],
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6
) -> Dict[str, float]:
    """
    使用加权标签传播计算政治倾向分数

    Parameters:
    -----------
    G : nx.Graph
        网络图（加权）
    left_seeds : Set[str]
        左派种子节点集合，标签=-1
    right_seeds : Set[str]
        右派种子节点集合，标签=+1
    alpha : float
        传播衰减因子（类似PageRank的阻尼系数）
    max_iter : int
        最大迭代次数
    tol : float
        收敛阈值

    Returns:
    --------
    Dict[str, float]
        节点 -> 政治倾向分数 [-1, +1]
    """
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)

    labels = np.zeros(n)
    is_seed = np.zeros(n, dtype=bool)

    for node in left_seeds:
        if node in node_to_idx:
            idx = node_to_idx[node]
            labels[idx] = -1.0
            is_seed[idx] = True

    for node in right_seeds:
        if node in node_to_idx:
            idx = node_to_idx[node]
            labels[idx] = +1.0
            is_seed[idx] = True

    n_left = sum(1 for n in left_seeds if n in node_to_idx)
    n_right = sum(1 for n in right_seeds if n in node_to_idx)
    print(f"[LabelProp] Left seeds found: {n_left}, Right seeds found: {n_right}")

    if n_left == 0 and n_right == 0:
        print("[Warning] No seed nodes found in graph!")
        return {node: 0.0 for node in nodes}

    # W_ij = weight(i,j) / sum_k(weight(i,k))
    row_indices = []
    col_indices = []
    data = []

    for i, node in enumerate(nodes):
        neighbors = list(G.neighbors(node))
        if not neighbors:
            continue
        total_weight = sum(G[node][nbr].get('weight', 1) for nbr in neighbors)
        for nbr in neighbors:
            j = node_to_idx[nbr]
            w = G[node][nbr].get('weight', 1) / total_weight
            row_indices.append(i)
            col_indices.append(j)
            data.append(w)

    W = csr_matrix((data, (row_indices, col_indices)), shape=(n, n))


    y = labels.copy()
    seed_labels = labels.copy()

    for iteration in range(max_iter):
        y_new = alpha * W.dot(y)

        y_new[is_seed] = seed_labels[is_seed]

        diff = np.abs(y_new - y).max()
        y = y_new

        if diff < tol:
            print(f"[LabelProp] Converged at iteration {iteration+1}, max_diff={diff:.2e}")
            break
    else:
        print(f"[LabelProp] Max iterations reached, max_diff={diff:.2e}")

    y_min, y_max = y.min(), y.max()
    if y_max > y_min:
        y_normalized = 2 * (y - y_min) / (y_max - y_min) - 1
    else:
        y_normalized = np.zeros_like(y)

    return {nodes[i]: float(y_normalized[i]) for i in range(n)}


def compute_hostility_based_leaning(
    edges: pd.DataFrame,
    left_seeds: Set[str],
    right_seeds: Set[str]
) -> Dict[str, float]:
    """
    基于敌意模式计算政治倾向

    逻辑：
    - 如果一个社区主要攻击右派种子 → 左派
    - 如果一个社区主要攻击左派种子 → 右派
    - 被左派攻击多 → 可能是右派
    - 被右派攻击多 → 可能是左派
    """
    all_nodes = set(edges['source']).union(set(edges['target']))

    node_scores = {}

    for node in all_nodes:
        outgoing = edges[edges['source'] == node]
        incoming = edges[edges['target'] == node]

        attack_left = outgoing[outgoing['target'].isin(left_seeds)]['neg_cnt'].sum()
        attack_right = outgoing[outgoing['target'].isin(right_seeds)]['neg_cnt'].sum()
        attacked_by_left = incoming[incoming['source'].isin(left_seeds)]['neg_cnt'].sum()
        attacked_by_right = incoming[incoming['source'].isin(right_seeds)]['neg_cnt'].sum()

        left_signal = attack_right + attacked_by_right
        right_signal = attack_left + attacked_by_left

        total = left_signal + right_signal
        if total > 0:
            score = (right_signal - left_signal) / total
        else:
            score = 0.0

        node_scores[node] = score

    return node_scores


def combine_leaning_scores(
    propagated: Dict[str, float],
    hostility: Dict[str, float],
    weight_prop: float = 0.7
) -> Dict[str, float]:
    """
    组合两种评分方法
    """
    combined = {}
    all_nodes = set(propagated.keys()).union(set(hostility.keys()))

    for node in all_nodes:
        p_score = propagated.get(node, 0.0)
        h_score = hostility.get(node, 0.0)
        combined[node] = weight_prop * p_score + (1 - weight_prop) * h_score

    return combined


def plot_distribution_comparison(
    old_skew: pd.Series,
    new_skew: Dict[str, float],
    out_path: Path
) -> None:
    """绘制新旧分布对比"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(old_skew, bins=50, color='gray', alpha=0.7, edgecolor='white')
    axes[0].set_title('Original lr_skew (80% at 0)')
    axes[0].set_xlabel('lr_skew')
    axes[0].set_ylabel('Count')

    new_values = list(new_skew.values())
    axes[1].hist(new_values, bins=50, color='#3b82f6', alpha=0.7, edgecolor='white')
    axes[1].set_title('New lr_skew (Label Propagation)')
    axes[1].set_xlabel('lr_skew')

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[Phase1b] Saved comparison plot: {out_path}")


def main():
    base_dir = Path(__file__).resolve().parents[2]
    out_dir = base_dir / "outputs" / "processed"
    fig_dir = base_dir / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    edges, features = load_phase1_data(base_dir)
    print(f"[Phase1b] Loaded {len(features)} nodes, {len(edges)} edges")

    G = build_weighted_graph(edges)
    print(f"[Phase1b] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("\n[Phase1b] Running Label Propagation...")
    propagated_scores = label_propagation_leaning(
        G, LEFT_SEEDS, RIGHT_SEEDS, alpha=0.85
    )

    print("\n[Phase1b] Computing hostility-based leaning...")
    hostility_scores = compute_hostility_based_leaning(edges, LEFT_SEEDS, RIGHT_SEEDS)

    print("\n[Phase1b] Combining scores...")
    combined_scores = combine_leaning_scores(propagated_scores, hostility_scores, weight_prop=0.7)

    features['lr_skew_old'] = features['lr_skew']
    features['lr_skew'] = features['node'].map(combined_scores).fillna(0.0)

    old_zero_pct = (features['lr_skew_old'] == 0).mean() * 100
    new_zero_pct = (features['lr_skew'] == 0).mean() * 100

    print(f"\n[Phase1b] Results:")
    print(f"  Old lr_skew=0: {old_zero_pct:.1f}%")
    print(f"  New lr_skew=0: {new_zero_pct:.1f}%")
    print(f"  New lr_skew range: [{features['lr_skew'].min():.4f}, {features['lr_skew'].max():.4f}]")
    print(f"  New lr_skew std: {features['lr_skew'].std():.4f}")

    out_path = out_dir / "phase1b_node_features_improved.csv"
    features.to_csv(out_path, index=False)
    print(f"\n[Phase1b] Saved: {out_path}")

    plot_path = fig_dir / "phase1b_leaning_comparison.png"
    plot_distribution_comparison(features['lr_skew_old'], combined_scores, plot_path)

    # Summary
    summary = {
        "n_nodes": len(features),
        "old_zero_percentage": old_zero_pct,
        "new_zero_percentage": new_zero_pct,
        "new_lr_skew_mean": float(features['lr_skew'].mean()),
        "new_lr_skew_std": float(features['lr_skew'].std()),
        "new_lr_skew_min": float(features['lr_skew'].min()),
        "new_lr_skew_max": float(features['lr_skew'].max()),
    }

    summary_path = out_dir / "phase1b_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[Phase1b] Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
