# -*- coding: utf-8 -*-
"""
图：解耦对实现方式、初始条件与规模的稳健性（Fig_Robustness，正文"实现方式与规模"一节）
=====================================================================================
六个面板都画终态 G/L（对数轴），点线 = 5（特征 C 的门槛）；均值 ± 1 SD，每个条件 20 次运行。
a  部分断边：p_cut = 0.25 / 0.5 / 0.75 / 1（1 = 默认，全部切断），Reddit 2016 与合成网络；Leiden 社群口径
b  子社群数：固定二分（默认）与按轮廓系数自选；Leiden 社群口径
c  补边：开（默认）/ 关；连通分量口径
d  初始观点分布：正态（默认）/ 均匀 / 双峰 Beta(0.5, 0.5)；连通分量口径
e  信号不对称：p_A = 0.5（默认）/ 0.4 / 0.3 / 0.2；连通分量口径
f  系统规模：N = 100 – 10,000（N = 1000 即 c 的"开"）；连通分量口径
配色按 vtff_style：数据集用 DATASET_COLOR（Reddit 2016 深蓝、合成网络天蓝）；默认设置的柱/点用深色描边标出。

数据来源（与附录 Note 7.2–7.4、8.2–8.4 相同）：
  results/validation/fission_robustness/b1_extended_seed_results.csv、b2_meso_table.csv
  results/summary/reconnect_ablation_results.csv、asymmetric_signal_results.csv、size_scaling_results.csv
  results/matrix/synthetic_hk_VTFF_init{default,uniform,bimodal}/seed*.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Robustness")
B1 = pdt.P("results", "validation", "fission_robustness", "b1_extended_seed_results.csv")
B2 = pdt.P("results", "validation", "fission_robustness", "b2_meso_table.csv")
REWIRE = pdt.P("results", "summary", "reconnect_ablation_results.csv")
ASYM = pdt.P("results", "summary", "asymmetric_signal_results.csv")
SIZE = pdt.P("results", "summary", "size_scaling_results.csv")
C_SYN, C_RED = DATASET_COLOR["synthetic_hk"], DATASET_COLOR["reddit2016"]
YLIM = (1.0, 300.0)
BAR_BASE = YLIM[0]


def finish(ax, title, xlabel=None):
    ax.axhline(5, color=INK2, lw=LW_REF, ls=":", zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.set_title(title, fontsize=8)
    if xlabel:
        ax.set_xlabel(xlabel)


def bar_group(ax, labels, means, sds, color, default_index):
    x = np.arange(len(labels))
    lower = np.minimum(sds, np.asarray(means) - BAR_BASE * 1.02)
    edges = [INK if i == default_index else "white" for i in range(len(labels))]
    ax.bar(x, np.asarray(means) - BAR_BASE, bottom=BAR_BASE, width=0.6, color=color,
           edgecolor=edges, linewidth=0.8, zorder=3)
    ax.errorbar(x, means, yerr=[lower, sds], fmt="none", ecolor=INK2, elinewidth=0.6,
                capsize=1.2, capthick=0.6, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


def matrix_terminal_gl(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(pdt.MATRIX_DIR, folder, "seed*.csv"))):
        last = pd.read_csv(f, usecols=["global_variance", "local_variance"]).iloc[-1]
        out.append(float(last.global_variance) / max(float(last.local_variance), 1e-12))
    return np.array(out), folder


def main():
    sources = [B1, B2, REWIRE, ASYM, SIZE]
    fig, axes = plt.subplots(2, 3, figsize=DOUBLE_TALL, gridspec_kw=dict(wspace=0.32, hspace=0.55))
    ax = axes.ravel()

    # a 部分断边
    b1 = pd.read_csv(B1)
    b1 = b1[(b1.experiment == "b1_partial_cut") & (b1.status == "ok")]
    for ds, color, marker in [("reddit2016", C_RED, "o"), ("synthetic_hk", C_SYN, "s")]:
        g = b1[b1.dataset == ds].groupby("p_cut").gl_ratio_meso
        ax[0].errorbar(g.mean().index, g.mean().values, yerr=g.std().values, color=color, marker=marker,
                       ms=3.5, lw=LW_MAIN, elinewidth=0.6, capsize=1.2, label=DATASET_LABEL[ds], zorder=3)
    ax[0].set_xticks([0.25, 0.5, 0.75, 1.0])
    ax[0].set_xticklabels(["0.25", "0.5", "0.75", "1\n(default)"])
    ax[0].legend(loc="lower left", handlelength=1.5)
    finish(ax[0], "Partial cutting", r"Edge-cutting probability, $p_{\mathrm{cut}}$")
    ax[0].set_ylabel("Final $G/L$")

    # b 子社群数
    b2 = pd.read_csv(B2).set_index(["dataset", "condition"])
    width = 0.36
    for j, (ds, color) in enumerate([("reddit2016", C_RED), ("synthetic_hk", C_SYN)]):
        means = [b2.loc[(ds, c), "gl_ratio_meso_mean"] for c in ("fixed_k2_pcut1", "adaptive_k")]
        sds = [b2.loc[(ds, c), "gl_ratio_meso_sd"] for c in ("fixed_k2_pcut1", "adaptive_k")]
        x = np.arange(2) + (j - 0.5) * width
        lower = np.minimum(sds, np.asarray(means) - BAR_BASE * 1.02)
        ax[1].bar(x, np.asarray(means) - BAR_BASE, bottom=BAR_BASE, width=width, color=color,
                  edgecolor=[INK, "white"], linewidth=0.8, label=DATASET_LABEL[ds], zorder=3)
        ax[1].errorbar(x, means, yerr=[lower, sds], fmt="none", ecolor=INK2, elinewidth=0.6,
                       capsize=1.2, capthick=0.6, zorder=4)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["Two groups\n(default)", "Chosen by\nsilhouette"])
    finish(ax[1], "Number of subcommunities")

    # c 补边
    rw = pd.read_csv(REWIRE)
    on, off = rw[rw.reconnect == True].gl_ratio, rw[rw.reconnect == False].gl_ratio  # noqa: E712
    bar_group(ax[2], ["On\n(default)", "Off"], [on.mean(), off.mean()], [on.std(), off.std()], C_SYN, 0)
    finish(ax[2], "Compensatory rewiring")

    # d 初始分布
    vals = []
    for kind in ("default", "uniform", "bimodal"):
        v, folder = matrix_terminal_gl(f"synthetic_hk_VTFF_init{kind}")
        vals.append(v)
        sources.append(os.path.join(pdt.MATRIX_DIR, folder))
    ax[3].set_ylabel("Final $G/L$")
    bar_group(ax[3], ["Normal\n(default)", "Uniform", "Bimodal"], [v.mean() for v in vals],
              [v.std(ddof=1) for v in vals], C_SYN, 0)
    finish(ax[3], "Initial opinion distribution")

    # e 信号不对称
    asym = pd.read_csv(ASYM)
    g = asym.groupby("p_signal_A").gl_ratio
    ax[4].errorbar(g.mean().index, g.mean().values, yerr=g.std().values, color=C_SYN, marker="s",
                   ms=3.5, lw=LW_MAIN, elinewidth=0.6, capsize=1.2, zorder=3)
    ax[4].set_xticks([0.2, 0.3, 0.4, 0.5])
    ax[4].set_xticklabels(["0.2", "0.3", "0.4", "0.5\n(default)"])
    ax[4].invert_xaxis()
    finish(ax[4], "Asymmetric signals", r"Probability of the low signal, $p_A$")

    # f 系统规模（N = 1000 用补边"开"那一组，与附录相同）
    size = pd.read_csv(SIZE)
    on_rows = rw[rw.reconnect == True].assign(N=1000)  # noqa: E712
    size = pd.concat([size, on_rows[["N", "seed", "gl_ratio"]]], ignore_index=True)
    g = size.groupby("N").gl_ratio
    m, s = g.mean(), g.std()
    lower = np.minimum(s.values, m.values - YLIM[0] * 1.02)
    ax[5].errorbar(m.index, m.values, yerr=[lower, s.values], color=C_SYN, marker="s", ms=3.5,
                   lw=LW_MAIN, elinewidth=0.6, capsize=1.2, zorder=3)
    ax[5].set_xscale("log")
    ax[5].set_xticks([100, 1000, 10000])
    ax[5].set_xticklabels(["100", "1,000\n(default)", "10,000"])
    ax[5].minorticks_off()
    finish(ax[5], "System size", "Number of nodes, $N$")

    panel_labels(fig, ax)
    save(fig, OUT, sources=sources)
    print("a", b1.groupby(["dataset", "p_cut"]).gl_ratio_meso.mean().round(2).to_dict())
    print("c", round(on.mean(), 1), round(off.mean(), 1), "d", [round(v.mean(), 1) for v in vals])
    print("e", g.mean().round(1).to_dict() if False else asym.groupby("p_signal_A").gl_ratio.mean().round(1).to_dict())
    print("f", m.round(1).to_dict())
    print("saved", OUT)


if __name__ == "__main__":
    main()
