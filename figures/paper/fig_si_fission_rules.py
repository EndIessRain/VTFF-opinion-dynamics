# -*- coding: utf-8 -*-
"""
附录图：裂变规则的稳健性（两张，替换旧的 fig_partial_cut、fig_adaptive_k）
======================================================================
Fig_SI_Partial_Cut
  a  跨群边以概率 p_cut 删除时，终态中观 G/L（对数轴），均值 ± 1 SD，20 个种子
  b  终态中间带占比（x ∈ [0.4, 0.6]），均值 ± 1 SD
Fig_SI_Adaptive_K
  a  自适应 k 分支中，每次裂变由轮廓系数选出的 k 的分布（按数据集）
  b  终态中观 G/L：固定 k = 2（实心）与自适应 k（空心斜线），均值 ± 1 SD

颜色 = 数据集（Reddit 2016 蓝，合成 HK 天蓝，与全文一致）；标记形状也按数据集区分。
与旧图相比：只换样式（Arial、Okabe–Ito、去标题、统一线宽），数据不变。

数据来源：
  results/validation/fission_robustness/b1_extended_seed_results.csv   （部分切边，逐种子）
  results/validation/fission_robustness/b2_meso_table.csv              （固定 k 与自适应 k 汇总）
  results/validation/fission_robustness/adaptive_k_events.csv          （自适应 k 的逐次裂变事件）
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

FR = pdt.P("results", "validation", "fission_robustness")
B1 = os.path.join(FR, "b1_extended_seed_results.csv")
B2 = os.path.join(FR, "b2_meso_table.csv")
EVENTS = os.path.join(FR, "adaptive_k_events.csv")
DATASETS = ["reddit2016", "synthetic_hk"]


def partial_cut():
    d = pd.read_csv(B1)
    d = d[(d.experiment == "b1_partial_cut") & (d.status == "ok")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), gridspec_kw=dict(wspace=0.32))
    for ds in DATASETS:
        g = d[d.dataset == ds].groupby("p_cut")
        for ax, col in [(a, "gl_ratio_meso"), (b, "centrist_mass_040_060")]:
            m, s = g[col].mean(), g[col].std()
            ax.errorbar(m.index, m, yerr=s, color=DATASET_COLOR[ds], elinewidth=0.8, capsize=2,
                        capthick=0.8, lw=LW_MAIN, marker=DATASET_MARKER[ds], ms=4,
                        markeredgecolor="white", label=DATASET_LABEL[ds], zorder=3)
    for ax in (a, b):
        ax.set_xticks([0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0.25", "0.50", "0.75", "1.00"])
        ax.set_xlim(0.18, 1.07)
        ax.set_xlabel(r"Cross-group edge removal probability, $p_{\mathrm{cut}}$")
    a.set_yscale("log")
    a.set_ylabel(r"Terminal mesoscopic $G/L$")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    b.set_ylim(0, None)
    b.set_ylabel(r"Centrist mass, $x \in [0.4, 0.6]$")
    panel_labels(fig, [a, b])
    save(fig, os.path.join(HERE, "output", "Fig_SI_Partial_Cut"), sources=[B1])
    print(d.groupby(["dataset", "p_cut"])[["gl_ratio_meso", "centrist_mass_040_060"]].mean().round(3).to_string())


def adaptive_k():
    ev = pd.read_csv(EVENTS)
    ev = ev[ev.adaptive_k.astype(str).str.lower() == "true"]
    t = pd.read_csv(B2).set_index(["dataset", "condition"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), gridspec_kw=dict(wspace=0.32))
    ks = np.arange(2, int(ev.selected_k.max()) + 1)
    w = 0.36
    for j, ds in enumerate(DATASETS):
        e = ev[ev.dataset == ds]
        frac = e.selected_k.value_counts(normalize=True).reindex(ks, fill_value=0)
        a.bar(ks + (j - 0.5) * w, frac.to_numpy(), width=w, color=DATASET_COLOR[ds], edgecolor="white",
              linewidth=0.3, label=f"{DATASET_LABEL[ds]} ($n$ = {len(e)} events)", zorder=3)
    a.set_xticks(ks)
    a.set_xlabel(r"Silhouette-selected cluster number, $k$")
    a.set_ylabel("Fraction of fission events")
    a.set_ylim(0, 1.32)   # 上方留白放图例，不压住 k = 3 的柱子
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.legend(loc="upper right")

    x = np.arange(len(DATASETS))
    for i, (cond, label) in enumerate([("fixed_k2_pcut1", "Fixed $k$ = 2"), ("adaptive_k", "Adaptive $k$")]):
        ys = [t.loc[(ds, cond), "gl_ratio_meso_mean"] for ds in DATASETS]
        es = [t.loc[(ds, cond), "gl_ratio_meso_sd"] for ds in DATASETS]
        cols = [DATASET_COLOR[ds] for ds in DATASETS]
        xs = x + (i - 0.5) * w
        if cond == "adaptive_k":
            b.bar(xs, ys, width=w, facecolor="white", edgecolor=cols, hatch="////", linewidth=0.8, zorder=3)
        else:
            b.bar(xs, ys, width=w, color=cols, edgecolor="white", linewidth=0.3, zorder=3)
        b.errorbar(xs, ys, yerr=es, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
    # 图例只说明"实心 / 空心斜线"的含义，颜色已经在横轴上标明数据集
    b.bar([np.nan], [1], color=GRAY, label="Fixed $k$ = 2")
    b.bar([np.nan], [1], facecolor="white", edgecolor=GRAY, hatch="////", label="Adaptive $k$")
    b.set_xticks(x)
    b.set_xticklabels([DATASET_LABEL[ds] for ds in DATASETS])
    b.set_xlim(-0.6, len(DATASETS) - 0.4)
    b.set_ylim(0, None)
    b.set_ylabel(r"Terminal mesoscopic $G/L$")
    b.legend(loc="upper left")
    panel_labels(fig, [a, b])
    save(fig, os.path.join(HERE, "output", "Fig_SI_Adaptive_K"), sources=[EVENTS, B2])
    print(ev.groupby("dataset").selected_k.value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    partial_cut()
    adaptive_k()
