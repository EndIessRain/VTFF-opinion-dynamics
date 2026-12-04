# -*- coding: utf-8 -*-
"""
图：网络快照（Fig2_Top，fig:micro_dynamics 上半）
==============================================
γ = 0.35 的一条运行，在 t = 25、50、75、500 四个时间点各保存一次网络，
用带重启的随机游走（RWR）从每个时间点抽 100 个代表节点画出来。
节点颜色 = 意见（0 蓝 → 1 红，RdBu_r）；边 = 细浅灰线；节点统一大小。

与旧图的差别（参考 Su, McAvoy & Plotkin 2023 的网络画法）：
  - 节点不再按度数变大小，去掉"hub"图例；
  - 图宽从 50 cm 压到 183 mm，四个面板一行；
  - 裂变后的两个群体并排紧挨着放，不再相距很远；
  - 标题去掉，面板字母小写，色条放在右侧；
  - RWR 抽样固定随机种子（旧脚本没固定，每次画出来的节点不一样）。

数据来源：
  results/legacy/network_snapshots_gamma035/Snapshots_Gamma0.35_Lambda5.0.pkl
  results/legacy/network_snapshots_gamma035/Result_Gamma0.35_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv
"""
import os
import pickle
import sys

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Network_Snapshots")
SNAP_DIR = pdt.P("results", "legacy", "network_snapshots_gamma035")
PKL = os.path.join(SNAP_DIR, "Snapshots_Gamma0.35_Lambda5.0.pkl")
CSV = os.path.join(SNAP_DIR, "Result_Gamma0.35_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv")
N_SAMPLE = 100
RWR_ALPHA = 0.15
SEED = 42


def random_walk_with_restart(G, seed_node, n_target, alpha, rng, max_steps=50000):
    visit = {}
    cur = seed_node
    for _ in range(max_steps):
        visit[cur] = visit.get(cur, 0) + 1
        if rng.random() < alpha:
            cur = seed_node
        else:
            nb = list(G.neighbors(cur))
            cur = nb[rng.integers(len(nb))] if nb else seed_node
    return sorted(visit, key=visit.get, reverse=True)[:n_target]


def sample_subgraph(G, n_sample, rng):
    """单连通：从最大度节点出发 RWR；多连通：按各群体大小按比例抽（与旧脚本一致）。"""
    comps = list(nx.connected_components(G))
    if len(comps) == 1:
        hub = max(G.nodes(), key=G.degree)
        return random_walk_with_restart(G, hub, n_sample, RWR_ALPHA, rng)
    total = sum(len(c) for c in comps)
    out = []
    for c in comps:
        n_c = max(3, int(n_sample * len(c) / total))
        sub = G.subgraph(c)
        hub = max(c, key=G.degree)
        out.extend(random_walk_with_restart(sub, hub, n_c, RWR_ALPHA, rng))
    return out[:n_sample]


def layout_by_component(subG):
    """每个连通块单独做弹簧布局，归一化后横向并排，块间留一点空隙。"""
    comps = sorted(nx.connected_components(subG), key=len, reverse=True)
    pos = {}
    x_off = 0.0
    for c in comps:
        sub = subG.subgraph(c)
        p = nx.spring_layout(sub, k=1.6 / np.sqrt(max(len(c), 1)), iterations=200, seed=SEED)
        xy = np.array(list(p.values()))
        xy -= xy.mean(axis=0)
        span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-9)
        xy /= span
        w = np.sqrt(len(c) / len(subG))          # 块的宽度随人数缩放
        xy = xy * w
        xy[:, 0] += x_off + w / 2
        for n, (x, y) in zip(p.keys(), xy):
            pos[n] = (x, y)
        x_off += w + 0.15
    # 整体缩放到单位正方形里（保持长宽比），四个面板就能用同一套坐标范围，标题高度一致
    xy = np.array(list(pos.values()))
    xy -= xy.min(axis=0)
    xy /= max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-9)
    xy += (1 - xy.max(axis=0)) / 2
    pos = {n: tuple(v) for n, v in zip(pos.keys(), xy)}
    return pos, len(comps)


def main():
    with open(PKL, "rb") as f:
        snaps = pickle.load(f)
    steps = sorted(snaps.keys())
    df = pd.read_csv(CSV, usecols=["step", "n_communities"])
    t0 = int(df[df.n_communities > 1].step.iloc[0])
    selected = [steps[0], max(s for s in steps if s <= t0), min(s for s in steps if s > t0), steps[-1]]
    tags = ["early", "before fission", "after fission", "steady state"]

    rng = np.random.default_rng(SEED)
    cmap, norm = plt.get_cmap(DIV_CMAP), mcolors.Normalize(0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 52 * MM),
                             gridspec_kw=dict(wspace=0.05, left=0.01, right=0.93, top=0.85, bottom=0.02))
    for ax, step, tag, letter in zip(axes, selected, tags, "abcd"):
        snap = snaps[step]
        opinions = np.asarray(snap["opinions"])
        G = nx.Graph()
        G.add_nodes_from(range(len(opinions)))
        G.add_edges_from(snap["edges"])
        G.remove_nodes_from(list(nx.isolates(G)))
        nodes = sample_subgraph(G, min(N_SAMPLE, G.number_of_nodes()), rng)
        subG = G.subgraph(nodes).copy()
        pos, n_comp = layout_by_component(subG)
        nx.draw_networkx_edges(subG, pos, ax=ax, edge_color=LIGHT_GRAY, width=0.35, alpha=0.8)
        nx.draw_networkx_nodes(subG, pos, ax=ax, node_size=11,
                               node_color=[cmap(norm(opinions[n])) for n in subG.nodes()],
                               edgecolors="white", linewidths=0.25)
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"$t$ = {step} ({tag})\n{n_comp} {'community' if n_comp == 1 else 'communities'}",
                     fontsize=7, pad=2, loc="left")

    panel_labels(fig, axes, dx_mm=1.0, dy_mm=6.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cax = fig.add_axes([0.945, 0.15, 0.012, 0.6])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Opinion, $x_i$")
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(width=0.6, length=2.5)
    save(fig, OUT, sources=[PKL, CSV])
    print("t0 =", t0, "steps:", selected)
    print("saved", OUT)


if __name__ == "__main__":
    main()
