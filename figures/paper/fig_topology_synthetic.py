# -*- coding: utf-8 -*-
"""
图：四种合成网络上的剪刀效应（Fig_Topology_Synthetic，正文 3.4）
==================================================================
a–d  Holme–Kim、Barabási–Albert、Erdős–Rényi、Watts–Strogatz（N = 1000，平均度约 8，每次运行重新生成网络）。
     VTFF 的全局方差（蓝实线）与局部方差（橙虚线），20 次运行的均值 ± 1 SD；
     灰色竖带 = 首次裂变时刻的均值 ± 1 SD。样式与 Fig_GL_Variance (a) 一致。

数据来源：
  results/validation/topology_synthetic/vtff_trajectories_summary.csv   每步均值、SD（20 次）
  results/validation/topology_synthetic/runs_synthetic_topology.csv     每次运行的首次裂变时刻
实验脚本：scripts/experiments/topology_generalization/run_synthetic_topology_matrix.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Topology_Synthetic")
RES = pdt.P("results", "validation", "topology_synthetic")
SUMMARY = os.path.join(RES, "vtff_trajectories_summary.csv")
RUNS = os.path.join(RES, "runs_synthetic_topology.csv")
NETWORKS = [("hk", "Holme–Kim"), ("ba", "Barabási–Albert"), ("er", "Erdős–Rényi"), ("ws", "Watts–Strogatz")]


def main():
    summary = pd.read_csv(SUMMARY)
    runs = pd.read_csv(RUNS)
    runs = runs[(runs.model == "VTFF") & (runs.status == "ok")]
    fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 115 * MM), sharey=True,
                             gridspec_kw=dict(wspace=0.12, hspace=0.42))
    for ax, (key, name) in zip(axes.ravel(), NETWORKS):
        s = summary[summary.generator == key].sort_values("step")
        for col, ckey, ls, label in [("global_variance", "global", "-", r"$\sigma^2_{\mathrm{global}}$"),
                                     ("local_variance", "local", "--", r"$\sigma^2_{\mathrm{local}}$")]:
            mean, sd = s[f"{col}_mean"].to_numpy(), s[f"{col}_sd"].to_numpy()
            ax.fill_between(s.step, mean - sd, mean + sd, color=COLOR[ckey], alpha=FILL_ALPHA, lw=0)
            ax.plot(s.step, mean, color=COLOR[ckey], ls=ls, lw=LW_MAIN, label=label, zorder=3)
        t0 = runs.loc[runs.generator == key, "first_fission_t"].astype(float)
        ax.axvspan(t0.mean() - t0.std(), t0.mean() + t0.std(), color=GRAY, alpha=0.12, lw=0, zorder=0)
        ax.text(t0.mean(), 0.995, r"$t_0$", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=FS_NOTE, color=INK2)
        ax.set_title(name, fontsize=8)
        ax.set_xlim(0, 500)
        ax.set_ylim(0, None)
        ax.set_xlabel("Time step, $t$")
        if ax in axes[:, 0]:
            ax.set_ylabel("Opinion variance")
        print(f"{name}: runs {int(s.n_runs.iloc[0])}, t0 {t0.mean():.1f} ± {t0.std():.1f}, "
              f"final global {s.global_variance_mean.iloc[-1]:.3f}, local {s.local_variance_mean.iloc[-1]:.4f}")
    axes[0, 0].legend(loc="center right")
    panel_labels(fig, axes.ravel())
    save(fig, OUT, sources=[SUMMARY, RUNS])
    print("saved", OUT)


if __name__ == "__main__":
    main()
