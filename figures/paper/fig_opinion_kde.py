# -*- coding: utf-8 -*-
"""
图：九种模型的终态意见分布（Fig_Opinion_KDE，fig:opinion_kde）
=============================================================
顶部一条：Reddit 2016 的初始意见分布（所有模型共用）。
下面 3×3：九个模型在第 500 步的意见分布（核密度，多个种子的意见合并后估计）。
每格底部的细线（rug）是其中一个种子的全部节点意见。

颜色：VTFF 红，其余八个基线深灰，初始分布浅灰（样式规则：只让重点对象带颜色）。
特殊处理：
  - 意见完全塌缩成一个点（合并后标准差 < 1e-3）的模型（DW、HK、KB），核密度会变成一根无穷高的
    尖峰，改画一条竖线并标出位置，不再画密度曲线；
  - Baumann 模型的意见不在 0–1 内（native scale），横轴按它自己的范围画，并注明。

数据来源：
  初始意见           data/processed/reddit2016/nodes.csv（x0）
  VTFF               results/validation/fission_robustness/trajectories_pcut1_seeds0-19/reddit2016_seed*.csv
                     第 500 步（种子 0–19；2026-11-21 起，与正文数字同一组运行；此前读 results/matrix 种子 42–61）
  DW、HK、HN、KB      results/matrix/reddit2016_<model>/seed*.csv 第 500 步（20 个种子）
  FJ、Baumann、Sasahara  results/validation/extended_baselines/terminal_opinions_seed0.npz（seed 0）
  Sasahara+field     results/validation/extended_baselines/terminal_opinions_field_augmented.npz（5 个种子，补存）
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Opinion_KDE")
DATASET = "reddit2016"
NPZ_SEED0 = pdt.P("results", "validation", "extended_baselines", "terminal_opinions_seed0.npz")
NPZ_FIELD = pdt.P("results", "validation", "extended_baselines", "terminal_opinions_field_augmented.npz")
COLLAPSE_SD = 1e-3
VTFF_TRAJ_DIR = pdt.P("results", "validation", "fission_robustness", "trajectories_pcut1_seeds0-19")


def load_all():
    """返回 {model: {seed: opinions}} 和数据来源列表"""
    data, sources = {}, []
    # VTFF：正文数字所用的那组运行（完全切边，种子 0–19），见 record_trajectories_seeds0_19.py
    vtff_files = [os.path.join(VTFF_TRAJ_DIR, f"{DATASET}_seed{s}.csv") for s in range(20)]
    data["VTFF"] = {}
    for s, f in enumerate(vtff_files):
        last = pd.read_csv(f, usecols=["step", "opinions"]).iloc[-1]
        data["VTFF"][s] = np.array([float(v) for v in str(last["opinions"]).split(";") if v != ""])
    sources += vtff_files
    for m in ["DW", "HK", "HN", "KB"]:
        data[m] = pdt.load_terminal_opinions(DATASET, m)
        sources += pdt.matrix_seed_files(DATASET, m)
    z0 = np.load(NPZ_SEED0)
    for m in ["FJ", "Baumann", "Sasahara"]:
        data[m] = {0: np.asarray(z0[f"{DATASET}__{m}"], float)}
    zf = np.load(NPZ_FIELD)
    data["Sasahara+field"] = {int(k.split("seed")[-1]): np.asarray(zf[k], float)
                              for k in zf.files if k.startswith(f"{DATASET}__Sasahara+field")}
    sources += [NPZ_SEED0, NPZ_FIELD]
    return data, sources


def draw_density(ax, per_seed, color, native=False):
    pooled = np.concatenate(list(per_seed.values()))
    rug = per_seed[min(per_seed)]
    lo, hi = (pooled.min(), pooled.max()) if native else (0.0, 1.0)
    if pooled.std() < COLLAPSE_SD:
        x = pooled.mean()
        ax.axvline(x, color=color, lw=LW_MAIN)
        ax.text(x + 0.03, 0.55, f"all agents at\n$x$ = {x:.3f}", fontsize=FS_NOTE, color=INK2,
                transform=ax.get_xaxis_transform(), ha="left", va="center")
        ax.set_yticks([])
        ax.set_xlim(lo, hi)
        return
    xs = np.linspace(lo, hi, 400)
    dens = gaussian_kde(pooled)(xs)
    ax.fill_between(xs, 0, dens, color=color, alpha=FILL_ALPHA, lw=0)
    ax.plot(xs, dens, color=color, lw=LW_MAIN if color == COLOR["vtff"] else LW_SECONDARY)
    ax.plot(rug, np.full_like(rug, -0.03 * dens.max()), "|", color=color, ms=2.5,
            markeredgewidth=0.4, alpha=0.5, clip_on=False)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, dens.max() * 1.15)


def main():
    data, sources = load_all()
    x0, f0 = pdt.load_initial_opinions(DATASET)
    sources.append(f0)

    fig = plt.figure(figsize=DOUBLE_GRID3)
    gs = fig.add_gridspec(4, 3, height_ratios=[0.9, 1, 1, 1], hspace=0.75, wspace=0.35,
                          left=0.07, right=0.98, top=0.95, bottom=0.06)
    ax0 = fig.add_subplot(gs[0, :])
    draw_density(ax0, {0: x0}, GRAY)
    ax0.set_title("Initial condition, $t$ = 0 (shared by all models)", loc="left", fontsize=7, pad=3)
    ax0.set_xlabel("Opinion, $x$")
    ax0.set_ylabel("Density")
    axes_all = [ax0]

    letters = "bcdefghij"
    for k, model in enumerate(MODEL_ORDER):
        ax = fig.add_subplot(gs[1 + k // 3, k % 3])
        per_seed = data[model]
        native = model == "Baumann"
        draw_density(ax, per_seed, MODEL_COLOR[model], native=native)
        n = len(per_seed)
        seeds_txt = "deterministic" if model in ("FJ", "Baumann") else f"{n} seed{'s' if n > 1 else ''}"
        ax.set_title(MODEL_LABEL[model], loc="left", fontsize=7,
                     fontweight="bold" if model == "VTFF" else "normal", pad=3)
        note(ax, seeds_txt + ("; native scale" if native else ""), loc="upper right")
        axes_all.append(ax)
        if k % 3 == 0:
            ax.set_ylabel("Density")
        if k // 3 == 2:
            ax.set_xlabel("Opinion, $x$")
    panel_labels(fig, axes_all, dy_mm=4.0)
    save(fig, OUT, sources=sorted(set(sources)))
    print({m: len(v) for m, v in data.items()})
    print("saved", OUT)


if __name__ == "__main__":
    main()
