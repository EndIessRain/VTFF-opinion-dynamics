# -*- coding: utf-8 -*-
"""
图：减压阀机制（fig:pressure_valve），Holme-Kim 补跑版
=====================================================
本文件由 fig_pressure_valve.py（旧版 BA 图）复制而来，样式不变，只换数据：
  results/validation/hk_rerun_3_6/valve_trajectories.csv
  （scripts/experiments/hk_rerun_3_6/run_hk_rerun.py valve；现行模型，Holme-Kim，N_min = 15；
   两种条件都用种子 2000–2019）
用法：python figures/paper/fig_pressure_valve_hk.py [--out 输出路径（不含扩展名）]
以下为原脚本说明。

γ = 0.25。允许裂变（VTFF，20 次）与禁止裂变（No-Fission，20 次）的全局方差、局部方差随时间变化，
均值 ± 1 SD。允许裂变后局部方差下降、全局方差继续上升；禁止裂变时两者相等且持续偏高。

颜色 = 方差类型（全局蓝、局部橙，与 G/L 图一致）；线型 = 条件（VTFF 实线、No-Fission 虚线）。
No-Fission 的全局与局部方差完全相同，只画一条灰色虚线，图注说明。

与旧图的差别：原实验没有保存逐种子轨迹，本图改从
  results/validation/legacy_reruns/pressure_valve_trajectories.csv 读（补跑，逐种子可重复）。
  标题去掉；字体 Arial；阈值线用样式里的 threshold_line。
2026-09-28：删去面板内"γ = 0.25; 20 + 20 runs"的小字（写进图注）；纵轴上方留白，图例不再压住曲线。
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

OUT = os.path.join(HERE, "output", "Fig_Pressure_Valve")
TRAJ = pdt.P("results", "validation", "hk_rerun_3_6", "valve_trajectories.csv")
SIGMA_TH = 0.06


def mean_sd(df, col):
    g = df.groupby("step")[col]
    return g.mean(), g.std()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    out = ap.parse_args().out
    df = pd.read_csv(TRAJ)
    vt = df[df.condition == "VTFF"]
    nf = df[df.condition == "No-Fission"]
    n_vt, n_nf = vt.seed.nunique(), nf.seed.nunique()

    fig, ax = plt.subplots(figsize=SINGLE)
    for col, key, label in [("global_variance", "global", r"$\sigma^2_{\mathrm{global}}$, fission allowed"),
                            ("local_variance", "local", r"$\sigma^2_{\mathrm{local}}$, fission allowed")]:
        m, s = mean_sd(vt, col)
        ax.fill_between(m.index, np.maximum(0, m - s), m + s, color=COLOR[key], alpha=FILL_ALPHA, lw=0)
        ax.plot(m.index, m, color=COLOR[key], lw=LW_MAIN, label=label, zorder=3)
    m, s = mean_sd(nf, "global_variance")
    ax.fill_between(m.index, m - s, m + s, color=COLOR["no_fission"], alpha=FILL_ALPHA, lw=0)
    ax.plot(m.index, m, color=COLOR["no_fission"], lw=LW_MAIN, ls="--",
            label=r"$\sigma^2_{\mathrm{global}} = \sigma^2_{\mathrm{local}}$, fission blocked", zorder=2)
    threshold_line(ax, SIGMA_TH, r"$\sigma^2_{\mathrm{th}}$")

    ax.set_xlim(0, 500)
    # 上方留白给图例，避免图例压在曲线和阴影带上；γ 与运行次数写进图注，不在面板里标
    top = max((vt.groupby("step").global_variance.mean() + vt.groupby("step").global_variance.std()).max(),
              (nf.groupby("step").global_variance.mean() + nf.groupby("step").global_variance.std()).max())
    ax.set_ylim(0, top * 1.38)
    ax.set_xlabel("Time step, $t$")
    ax.set_ylabel("Opinion variance")
    ax.legend(loc="upper left", handlelength=1.8, bbox_to_anchor=(0.0, 1.02))
    save(fig, out, sources=[TRAJ])
    fin = df[df.step == df.step.max()].groupby("condition")[["global_variance", "local_variance", "n_communities"]].mean()
    print(fin.to_string())
    print("saved", out)


if __name__ == "__main__":
    main()
