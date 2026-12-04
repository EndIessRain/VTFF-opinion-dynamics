# -*- coding: utf-8 -*-
"""
附录图：参数敏感性（Fig_SI_Sensitivity，替换 SIFig2）
===================================================
上排：有界信任阈值 ε ∈ {0.3, 0.5, 0.7}（σ²_th = 0.06）
下排：裂变方差阈值 σ²_th ∈ {0.03, 0.06, 0.10}（ε = 0.5）
三列：全局方差、局部方差、群体数随时间变化。线 = 20 次运行的均值，阴影 = ±1 SD（方差两列）。
γ = 0.25，Holme–Kim N = 1000，p_media = 0.2，500 步（旧版模型，参数与原图完全相同）。

三个取值是有序的参数水平，用 viridis 取三档颜色（深 → 浅 = 小 → 大），同时用实线 / 虚线 / 点线区分，
不只靠颜色。

数据来源：results/validation/legacy_reruns/sensitivity_trajectories.csv
  （scripts/experiments/legacy_reruns/run_sensitivity_trajectories.py 补跑，逐次可重复）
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

DATA = pdt.P("results", "validation", "legacy_reruns", "sensitivity_trajectories.csv")
LEVEL_COLORS = [plt.get_cmap(SEQ_CMAP)(v) for v in (0.0, 0.42, 0.72)]
LEVEL_LS = ["-", "--", ":"]
ROWS = [("epsilon", r"$\varepsilon$"), ("sigma_th", r"$\sigma^2_{\mathrm{th}}$")]
COLS = [("global_variance", r"Global variance, $\sigma^2_{\mathrm{global}}$", True),
        ("local_variance", r"Local variance, $\sigma^2_{\mathrm{local}}$", True),
        ("n_communities", r"Number of communities, $M$", False)]


def main():
    if not os.path.exists(DATA):
        print("skip: missing", DATA)
        print("run first: python scripts/experiments/legacy_reruns/run_sensitivity_trajectories.py --workers 20")
        return
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(2, 3, figsize=(183 * MM, 110 * MM), gridspec_kw=dict(wspace=0.36, hspace=0.42))
    for i, (param, sym) in enumerate(ROWS):
        d = df[df.param_name == param]
        for k, (val, g) in enumerate(sorted(d.groupby("param_value"), key=lambda t: t[0])):
            by = g.groupby("step")
            for j, (col, ylab, band_on) in enumerate(COLS):
                ax = axes[i, j]
                m, s = by[col].mean(), by[col].std()
                if band_on:
                    ax.fill_between(m.index, np.maximum(0, m - s), m + s, color=LEVEL_COLORS[k],
                                    alpha=FILL_ALPHA, lw=0, zorder=1)
                ax.plot(m.index, m, color=LEVEL_COLORS[k], ls=LEVEL_LS[k], lw=LW_MAIN, zorder=3,
                        label=rf"{sym} = {val:.1f}" if param == "epsilon" else rf"{sym} = {val:.2f}")
        for j, (col, ylab, _) in enumerate(COLS):
            ax = axes[i, j]
            ax.set_xlim(0, 500)
            ax.set_ylim(0 if col != "n_communities" else 0.95, None)
            ax.set_ylabel(ylab)
            ax.set_xlabel("Time step, $t$")
        axes[i, 0].legend(loc="upper left")
    panel_labels(fig, axes.ravel())
    save(fig, os.path.join(HERE, "output", "Fig_SI_Sensitivity"), sources=[DATA])
    fin = df[df.step == df.step.max()].groupby(["param_name", "param_value"])[
        ["global_variance", "local_variance", "n_communities"]].mean()
    print(fin.round(4).to_string())


if __name__ == "__main__":
    main()
