# -*- coding: utf-8 -*-
"""
图：相图（Fig1_Combined_Phase_Diagrams）
=======================================
2×2 热力图。上排：外场强度 γ × 裂变阈值 σ_th；下排：外场强度 γ × 认知刚性 λ。
左列：终态群体数（20 次运行的平均）；右列：终态全局方差（20 次平均）。

与旧图的差别：群体数原来用彩虹色 jet，现在四块统一用 viridis；面板 a 的色标上限截到 3（见代码注释）；字体 Arial；面板字母小写；
热力图面板关掉网格线、保留四边框（样式里的热力图例外）。

数据来源（旧版模型 legacy phase sweep）：
  results/legacy/phase_sweep/sweep_data_sigma.csv          40 γ × 60 σ_th × 20 runs
  results/legacy/phase_sweep/sweep_data_HighRes_Eps0.5.csv  40 γ × 50 λ × 20 runs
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

OUT = os.path.join(HERE, "output", "Fig_Phase_Diagrams")
FILE_SIGMA = pdt.P("results", "legacy", "phase_sweep", "sweep_data_sigma.csv")
FILE_LAMBDA = pdt.P("results", "legacy", "phase_sweep", "sweep_data_HighRes_Eps0.5.csv")


def pivot(df, x, y, val):
    return df.groupby([y, x])[val].mean().reset_index().pivot(index=y, columns=x, values=val)


def draw(ax, mat, cbar_label, vmax=None):
    extent = [mat.columns.min(), mat.columns.max(), mat.index.min(), mat.index.max()]
    im = ax.imshow(mat.to_numpy(), origin="lower", aspect="auto", extent=extent,
                   cmap=SEQ_CMAP, interpolation="nearest", vmax=vmax)
    heatmap_axes(ax)
    extend = "max" if (vmax is not None and mat.to_numpy().max() > vmax) else "neither"
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02, fraction=0.05, extend=extend)
    cb.set_label(cbar_label)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(width=0.6, length=2.5)
    return im


def main():
    sig = pd.read_csv(FILE_SIGMA)
    lam = pd.read_csv(FILE_LAMBDA)
    fig, axes = plt.subplots(2, 2, figsize=DOUBLE_SQUARE, gridspec_kw=dict(wspace=0.5, hspace=0.35))
    panels = [
        (axes[0, 0], pivot(sig, "sigma_th", "gamma", "n_communities"), "Number of communities",
         r"Variance threshold, $\sigma^2_{\mathrm{th}}$"),
        (axes[0, 1], pivot(sig, "sigma_th", "gamma", "global_variance"), r"Global variance, $\sigma^2_{\mathrm{global}}$",
         r"Variance threshold, $\sigma^2_{\mathrm{th}}$"),
        (axes[1, 0], pivot(lam, "lambda_tanh", "gamma", "n_communities"), "Number of communities",
         r"Cognitive rigidity, $\lambda$"),
        (axes[1, 1], pivot(lam, "lambda_tanh", "gamma", "global_variance"), r"Global variance, $\sigma^2_{\mathrm{global}}$",
         r"Cognitive rigidity, $\lambda$"),
    ]
    # 面板 a 的群体数只有左上角极少数格子超过 3（最大 9.2，99% 分位 2.65）。
    # 若按 9 定色标，整张图都是深色看不出结构，所以色标上限截到 3，色条末端用箭头表示"≥3"。
    for (ax, mat, cbl, xl), letter in zip(panels, "abcd"):
        draw(ax, mat, cbl, vmax=3.0 if letter == "a" else None)
        ax.set_xlabel(xl)
        ax.set_ylabel(r"Field strength, $\gamma$")
    panel_labels(fig, axes.ravel())
    save(fig, OUT, sources=[FILE_SIGMA, FILE_LAMBDA])
    print("grid sizes:", panels[0][1].shape, panels[2][1].shape)
    print("saved", OUT)


if __name__ == "__main__":
    main()
