# -*- coding: utf-8 -*-
"""
图：意见密度热图（Fig2_Under，fig:micro_dynamics 下半）
====================================================
三块热图：γ = 0.05（收敛到共识）、0.20（裂变与极化）、0.35（快速强极化）。
横轴时间步，纵轴意见 0–1，颜色 = 该时刻意见的密度（每个时间步做一次直方图，50 个 bin，按密度归一化）。
白色虚线 = 该运行的首次裂变时刻 t0（γ = 0.05 没有裂变，不画）。

与旧图的差别：plasma 改 viridis，三块共用一个色条；横轴刻度改成 0/100/…/500；
标题去掉；γ = 0.05 的轨迹是补跑的（原来没有保存），另外两条用论文原始轨迹文件。

数据来源：
  γ=0.05  results/validation/legacy_reruns/opinions_gamma0.05.csv（补跑，种子 3005）
  γ=0.20  results/legacy/fig4_scaling/Result_Gamma0.20_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv
  γ=0.35  results/legacy/network_snapshots_gamma035/Result_Gamma0.35_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Opinion_Heatmaps")
FILES = {
    0.05: pdt.P("results", "validation", "legacy_reruns", "opinions_gamma0.05.csv"),
    0.20: pdt.P("results", "legacy", "fig4_scaling", "Result_Gamma0.20_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv"),
    0.35: pdt.P("results", "legacy", "network_snapshots_gamma035", "Result_Gamma0.35_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv"),
}
TAGS = {0.05: "consensus", 0.20: "fission and polarization", 0.35: "rapid polarization"}
N_BINS = 50


def parse_opinions(s):
    """两种存法都认：'[0.25 0.43 ...]'（numpy 打印）或 '0.25;0.43;...'"""
    s = str(s).strip()
    if s.startswith("["):
        return np.array([float(v) for v in re.split(r"[\s,]+", s.strip("[]").strip()) if v])
    return np.array([float(v) for v in s.split(";") if v])


def density_matrix(path):
    d = pd.read_csv(path, usecols=["step", "n_communities", "opinions"])
    edges = np.linspace(0, 1, N_BINS + 1)
    mat = np.zeros((N_BINS, len(d)))
    for j, s in enumerate(d.opinions):
        x = parse_opinions(s)
        mat[:, j] = np.histogram(x, bins=edges, density=True)[0]
    fiss = d[d.n_communities > 1].step
    t0 = int(fiss.iloc[0]) if len(fiss) else None
    return mat, d.step.to_numpy(), t0


def main():
    mats = {g: density_matrix(p) for g, p in FILES.items()}
    # 极化后意见贴在 0 和 1 两端，最边上的两个 bin 密度极高（约 20），若按最大值定色标，
    # 裂变前的中间结构会看不见。色标上限取所有格子的 98% 分位，色条末端箭头表示"≥"。
    vmax = float(np.percentile(np.concatenate([m[0].ravel() for m in mats.values()]), 98))
    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 58 * MM), sharey=True,
                             gridspec_kw=dict(wspace=0.12, left=0.07, right=0.90, top=0.86, bottom=0.2))
    for ax, (g, (mat, steps, t0)), letter in zip(axes, mats.items(), "abc"):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=vmax,
                       extent=[steps.min(), steps.max(), 0, 1], interpolation="nearest")
        heatmap_axes(ax)
        if t0 is not None:
            ax.axvline(t0, color="white", lw=LW_REF, ls="--")
            ax.text(t0 + 8, 0.97, rf"$t_0$ = {t0}", color="white", fontsize=FS_NOTE, ha="left", va="top")
        ax.set_title(rf"$\gamma$ = {g:.2f} ({TAGS[g]})", fontsize=7, loc="left", pad=3)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlabel("Time step, $t$")
    axes[0].set_ylabel("Opinion, $x$")
    panel_labels(fig, axes, dy_mm=4.5)
    cax = fig.add_axes([0.915, 0.2, 0.012, 0.66])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("Opinion density")
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(width=0.6, length=2.5)
    save(fig, OUT, sources=list(FILES.values()))
    print({g: t0 for g, (_, _, t0) in mats.items()})
    print("saved", OUT)


if __name__ == "__main__":
    main()
