# -*- coding: utf-8 -*-
"""
图：全局 / 局部方差（Fig_GL_Variance）
=====================================
a  Reddit 2016 上方差随时间变化：VTFF 的全局方差（蓝）与局部方差（橙），20 个种子的均值 ± 1 SD；
   四个经典模型的全局方差画成灰线（它们的局部方差与全局方差几乎重合，不再画）。
   灰色竖带 = VTFF 首次裂变时刻的均值 ± 1 SD。
b  五个数据集 × 九个模型的终态 G/L（对数轴，分组柱状图）。颜色 = 数据集；误差棒 = 1 SD；
   VTFF 一组用浅红背景带标出。不满足有效性条件的比值画成浅灰斜线柱（规则见
   paper_data.gl_ratio_is_valid，与正文 Methods 的方差增长条件一致）；算不出比值的格子留空。
   Reddit 2015 用统一映射的正式重跑结果（paper_data.load_master_table）。
   G/L 口径与表 1、稿件表注一致（paper_data.gl_definition）：VTFF 与 DW/HK/HN/KB 用连通分量，
   FJ/Baumann/Sasahara/Sasahara + field 用 Louvain 介观社群。
   图例在坐标框上方。

数据来源：paper_data.py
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

OUT = os.path.join(HERE, "output", "Fig_GL_Variance")
DATASET = "reddit2016"
BASELINES = ["DW", "HK", "HN", "KB"]
BAR_BASE = 0.5   # 对数轴柱子的起点
VTFF_TRAJ_DIR = pdt.P("results", "validation", "fission_robustness", "trajectories_pcut1_seeds0-19")


def load_vtff_trajectories():
    """VTFF 的逐步轨迹：取正文数字所用的那组运行（完全切边条件，种子 0–19）。

    轨迹由
    scripts/experiments/fission_robustness/record_trajectories_seeds0_19.py 重跑得到，
    终态值与 partial_cut_sweep.csv 逐位一致（40/40）。
    """
    files = [os.path.join(VTFF_TRAJ_DIR, f"{DATASET}_seed{s}.csv") for s in range(20)]
    frames = []
    for s, f in enumerate(files):
        d = pd.read_csv(f, usecols=["step", "global_variance", "local_variance", "n_communities"])
        d.insert(0, "seed", s)
        frames.append(d)
    return pd.concat(frames, ignore_index=True), files


def panel_a(ax):
    sources = []
    # VTFF：全局、局部，均值 ± SD
    traj, files = load_vtff_trajectories()
    sources += files
    g = traj.groupby("step")
    steps = np.array(sorted(traj.step.unique()))
    for col, key, ls, label in [("global_variance", "global", "-", r"VTFF, $\sigma^2_{\mathrm{global}}$"),
                                ("local_variance", "local", "--", r"VTFF, $\sigma^2_{\mathrm{local}}$")]:
        mean = g[col].mean().reindex(steps).to_numpy()
        sd = g[col].std().reindex(steps).to_numpy()
        ax.fill_between(steps, mean - sd, mean + sd, color=COLOR[key], alpha=FILL_ALPHA, lw=0)
        ax.plot(steps, mean, color=COLOR[key], ls=ls, lw=LW_MAIN, label=label, zorder=3)

    # 首次裂变时刻：每个种子第一次 n_communities > 1 的步数
    t0 = traj[traj.n_communities > 1].groupby("seed").step.min()
    ax.axvspan(t0.mean() - t0.std(), t0.mean() + t0.std(), color=GRAY, alpha=0.12, lw=0, zorder=0)
    ax.text(t0.mean(), 0.995, r"$t_0$", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=FS_NOTE, color=INK2)

    # 经典模型：全局方差均值，灰色，靠线型区分
    for m in BASELINES:
        tr, fs = pdt.load_trajectories(DATASET, m, cols=("step", "global_variance"))
        sources += fs
        mean = tr.groupby("step").global_variance.mean()
        ax.plot(mean.index, mean.to_numpy(), color=COLOR["baseline"], ls=MODEL_LINESTYLE[m],
                lw=LW_SECONDARY, label=MODEL_LABEL[m], zorder=2)

    ax.set_xlim(0, 500)
    ax.set_ylim(0, None)
    ax.set_xlabel("Time step, $t$")
    ax.set_ylabel("Opinion variance")
    # 图例放在坐标框上方（与 b 图一致），不压住曲线和阴影带
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, handlelength=1.8,
              columnspacing=0.9, borderaxespad=0.0)
    return sources, t0


def panel_b(ax):
    """分组柱状图：每个模型一组，组内 5 根柱子 = 5 个数据集。对数轴，柱子从 BAR_BASE 起画，
    G/L = 1（没有解耦）的柱子是一小截，看得见但不突出。
    不满足有效性条件的比值（全局方差没有按正文要求增长，比值只是分母变小造成的）
    画成浅灰斜线柱，不画误差棒，图例里说明；不用 † 之类的符号。算不出比值（NaN）的格子留空。"""
    m, sources = pdt.load_master_table()
    m["valid"] = m.apply(pdt.gl_ratio_is_valid, axis=1)
    n_ds = len(DATASET_ORDER)
    width = 0.15
    offsets = (np.arange(n_ds) - (n_ds - 1) / 2) * width
    band(ax, -0.5, 0.5, COLOR["vtff"], alpha=0.08)
    invalid, missing = [], []
    ymax = 1.0
    for j, ds in enumerate(DATASET_ORDER):
        xs, ys, es = [], [], []
        for i, model in enumerate(MODEL_ORDER):
            r = m[(m.model == model) & (m.dataset == ds)]
            # 算不出比值：没有这一格、比值为 NaN，或全体意见塌缩成一点（全局方差≈0，比值无定义）
            if (len(r) == 0 or not np.isfinite(pdt.gl_values(r.iloc[0])[0])
                    or r.iloc[0]["global_variance_mean"] < pdt.LOCAL_VAR_FLOOR):
                missing.append((model, ds))
                continue
            r = r.iloc[0]
            gl, gl_sd, _ = pdt.gl_values(r)
            if not r["valid"]:
                invalid.append((model, ds, gl))
                ax.bar(i + offsets[j], gl - BAR_BASE, width=width, bottom=BAR_BASE, facecolor="white",
                       edgecolor=GRAY, hatch="//////", linewidth=0.4, zorder=3)
                continue
            xs.append(i + offsets[j])
            ys.append(gl)
            es.append(gl_sd if r["n_seeds"] > 1 else 0.0)
        ys, es = np.array(ys), np.array(es)
        if len(ys):
            ymax = max(ymax, (ys + es).max())
        lower = np.minimum(es, ys - BAR_BASE * 1.05)      # 误差棒下端不低于柱底
        ax.bar(xs, ys - BAR_BASE, width=width, bottom=BAR_BASE, color=DATASET_COLOR[ds],
               edgecolor="white", linewidth=0.3, label=DATASET_LABEL[ds], zorder=3)
        ax.errorbar(xs, ys, yerr=[lower, es], fmt="none", ecolor=INK2,
                    elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=4)
    # 图例里的"无效比值"条目
    ax.bar([np.nan], [1], facecolor="white", edgecolor=GRAY, hatch="//////", linewidth=0.4,
           label="Not valid (no variance growth)")
    ax.axhline(1.0, color=INK2, lw=LW_REF, ls=":", zorder=2)
    ax.set_yscale("log")
    # 纵轴上限按有效柱（含误差棒）定；个别无效比值更大，斜线柱会顶到上边框，图注说明
    ax.set_ylim(BAR_BASE, 10 ** np.ceil(np.log10(ymax * 1.5)))
    ax.set_xlim(-0.5, len(MODEL_ORDER) - 0.5)
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([MODEL_LABEL[k] for k in MODEL_ORDER], rotation=35, ha="right")
    ax.set_ylabel("Terminal $G/L$ ratio")
    # 图例放在坐标框上方，不压住任何柱子
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, columnspacing=0.9,
              handlelength=1.2, borderaxespad=0.0)
    return sources, invalid, missing


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=DOUBLE, gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.28))
    s1, t0 = panel_a(ax1)
    s2, invalid, missing = panel_b(ax2)
    panel_labels(fig, [ax1, ax2], dy_mm=10.5)   # 字母放到图例上方，位于面板左上角
    save(fig, OUT, sources=sorted(set(s1 + s2)))
    print("t0 mean ± SD:", round(t0.mean(), 1), round(t0.std(), 1), "min/max", t0.min(), t0.max())
    print("not-valid ratios (hatched):", [(a, b, round(c, 2)) for a, b, c in invalid])
    print("no ratio (left empty):", missing)
    print("saved", OUT)


if __name__ == "__main__":
    main()
