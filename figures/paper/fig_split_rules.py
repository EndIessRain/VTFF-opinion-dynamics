# -*- coding: utf-8 -*-
"""
图：五种裂变规则（Fig_Split_Rules，正文 3.5）
=============================================
保留方差触发，只换"触发后怎么把社群分成两组"的规则。
a  终态 G/L（连通分量口径，对数轴）；点线 = 5（特征 C 的门槛）。
b  终态连通分量数（对数轴）。
版式与配色照 Fig_GL_Variance (b)：横轴为规则，每组 3 根柱 = 3 个数据集，用 DATASET_COLOR；
按观点的两种规则（K-means、中位数）用浅红背景带标出（K-means 即 VTFF 的默认规则）。
柱高 = 20 次运行的均值，误差棒 = 1 SD。数字与附表 tab_split_rules 相同。

数据来源：results/summary/split_negative_controls.csv（scripts/experiments/run_split_negative_controls.py）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Split_Rules")
DATA = pdt.P("results", "summary", "split_negative_controls.csv")
DATASETS = ["reddit2016", "covid", "synthetic_hk"]          # 与 DATASET_ORDER 的相对顺序一致
RULES = [("kmeans", "K-means"), ("median", "Median"),
         ("random", "Random"), ("degree", "Degree"), ("louvain", "Louvain")]
BAR_BASE = 0.5


def bars(ax, data, column, legend=False):
    n = len(DATASETS)
    width = 0.22
    offsets = (np.arange(n) - (n - 1) / 2) * width
    band(ax, -0.5, 1.5, COLOR["vtff"], alpha=0.08)            # 按观点的两种规则
    ax.text(0.5, 1.0, "Opinion-based", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=FS_NOTE, color=INK2)
    ax.text(3.0, 1.0, "Opinion-blind", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=FS_NOTE, color=INK2)
    for j, ds in enumerate(DATASETS):
        ys, es = [], []
        for code, _ in RULES:
            v = data.loc[(data.dataset == ds) & (data.split_method == code), column].astype(float)
            ys.append(v.mean())
            es.append(v.std())
        ys, es = np.array(ys), np.array(es)
        xs = np.arange(len(RULES)) + offsets[j]
        lower = np.minimum(es, ys - BAR_BASE * 1.05)           # 误差棒下端不低于柱底
        ax.bar(xs, ys - BAR_BASE, width=width, bottom=BAR_BASE, color=DATASET_COLOR[ds],
               edgecolor="white", linewidth=0.3, label=DATASET_LABEL[ds], zorder=3)
        ax.errorbar(xs, ys, yerr=[lower, es], fmt="none", ecolor=INK2,
                    elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(BAR_BASE, None)
    ax.set_xlim(-0.5, len(RULES) - 0.5)
    ax.set_xticks(range(len(RULES)))
    ax.set_xticklabels([label for _, label in RULES])


def main():
    data = pd.read_csv(DATA)
    data = data[data.status == "ok"] if "status" in data else data
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=DOUBLE, gridspec_kw=dict(wspace=0.3))
    bars(ax1, data, "terminal_gl")
    ax1.axhline(5, color=INK2, lw=LW_REF, ls=":", zorder=2)
    ax1.set_ylabel("Terminal $G/L$ ratio")
    bars(ax2, data, "n_communities")
    ax2.set_ylabel("Terminal number of components")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.subplots_adjust(top=0.84)
    panel_labels(fig, [ax1, ax2], dy_mm=4.0)
    save(fig, OUT, sources=[DATA])
    summary = data.groupby(["dataset", "split_method"])[["terminal_gl", "n_communities"]].mean().round(1)
    print(summary.unstack())
    print("saved", OUT)


if __name__ == "__main__":
    main()
