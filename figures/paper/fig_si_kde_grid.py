# -*- coding: utf-8 -*-
"""
附录图：九个模型在四个校准数据集上的终态观点分布（替换 Fig_SI_KDE_grid，分成两张）
==================================================================================
Fig_SI_KDE_Grid_1：初始分布 + VTFF、DW、HK、HN
Fig_SI_KDE_Grid_2：KB、FJ、Baumann、Sasahara、Sasahara + field
列 = Reddit 2016、Reddit 2015（对照，统一映射）、COVID-19、Synthetic HK。
每格是一次代表性运行（种子 0）的终态观点核密度。VTFF 红色，其他模型深灰，初始分布浅灰。
全体意见塌缩到一点时（标准差 < 1e-3）画一条竖线并注明 "collapsed"。
Baumann 的观点没有上下界，按它自己的尺度画，并注明 "native scale"。

与旧图的差别：
  - 样式统一为 vtff_style；一张大图拆成两张，附录里不再需要裁切；
  - Reddit 2015 一列换成统一映射后的数据（results/validation/reddit_remap/terminal_opinions_seed0.npz，
    由 scripts/experiments/reddit_remap/save_terminal_opinions_2015.py 生成）；
  - VTFF 的 Reddit 2016 格用主矩阵的种子 0（旧图用的是一次重算的参考种子）。

数据来源：
  初始分布   data/processed/<dataset>/nodes.csv；Reddit 2015 与 Synthetic 取对应 npz 里的 initial
  VTFF、DW、HK、HN、KB   results/matrix/<dataset>_<model>/seed0.csv 最后一行
  VTFF（Reddit 2016、Synthetic，2026-11-21 起）
                          results/validation/fission_robustness/trajectories_pcut1_seeds0-19/<dataset>_seed0.csv
                          最后一行（与正文数字同一组运行，种子 0；合成网络的初始观点与第一行 initial 是同一次抽样）
  FJ、Baumann、Sasahara   results/validation/extended_baselines/terminal_opinions_seed0.npz
  Sasahara + field        Reddit 2016：terminal_opinions_field_augmented.npz（seed0）
                          COVID-19、Synthetic：terminal_opinions_field_seed0_extra.npz
                          （scripts/experiments/extended_baselines/save_field_opinions_seed0.py）
  Reddit 2015 全部模型    results/validation/reddit_remap/terminal_opinions_seed0.npz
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

EB = pdt.P("results", "validation", "extended_baselines")
NPZ_SEED0 = os.path.join(EB, "terminal_opinions_seed0.npz")
NPZ_FIELD16 = os.path.join(EB, "terminal_opinions_field_augmented.npz")
NPZ_FIELD_EXTRA = os.path.join(EB, "terminal_opinions_field_seed0_extra.npz")
NPZ_2015 = pdt.P("results", "validation", "reddit_remap", "terminal_opinions_seed0.npz")
COLS = ["reddit2016", "reddit2015", "covid", "synthetic_hk"]
COL_TITLE = {"reddit2016": "Reddit 2016", "reddit2015": "Reddit 2015 (control)",
             "covid": "COVID-19", "synthetic_hk": "Synthetic HK"}
MATRIX_MODELS = ["VTFF", "DW", "HK", "HN", "KB"]
# VTFF 在这两个数据集上改用正文数字所用的那组运行（完全切边，种子 0–19），见 record_trajectories_seeds0_19.py
VTFF_TRAJ_DIR = pdt.P("results", "validation", "fission_robustness", "trajectories_pcut1_seeds0-19")
VTFF_TRAJ_DATASETS = ("reddit2016", "synthetic_hk")
COLLAPSE_SD = 1e-3
SOURCES = set()


def _npz(path):
    if not os.path.exists(path):
        return None
    SOURCES.add(path)
    return np.load(path)


def get(ds, model):
    """返回一格的观点向量；拿不到数据时返回 None"""
    if ds == "reddit2015":
        z = _npz(NPZ_2015)
        if z is None:
            return None
        key = "initial" if model == "initial" else model
        return np.asarray(z[key], float) if key in z.files else None
    if model == "initial":
        if ds == "synthetic_hk":
            z = _npz(NPZ_SEED0)
            return np.asarray(z["synthetic_hk__initial"], float)
        x, f = pdt.load_initial_opinions(ds)
        SOURCES.add(f)
        return x
    if model == "VTFF" and ds in VTFF_TRAJ_DATASETS:
        f = os.path.join(VTFF_TRAJ_DIR, f"{ds}_seed0.csv")
        SOURCES.add(f)
        d = pd.read_csv(f, usecols=["opinions"])
        return np.array([float(v) for v in str(d.opinions.iloc[-1]).split(";") if v != ""])
    if model in MATRIX_MODELS:
        files = pdt.matrix_seed_files(ds, model)
        f = [p for p in files if os.path.basename(p) == "seed0.csv"]
        if not f:
            return None
        SOURCES.add(f[0])
        d = pd.read_csv(f[0], usecols=["opinions"])
        return np.array([float(v) for v in str(d.opinions.iloc[-1]).split(";") if v != ""])
    if model in ("FJ", "Baumann", "Sasahara"):
        z = _npz(NPZ_SEED0)
        return np.asarray(z[f"{ds}__{model}"], float)
    if model == "Sasahara+field":
        z = _npz(NPZ_FIELD16 if ds == "reddit2016" else NPZ_FIELD_EXTRA)
        key = f"{ds}__Sasahara+field__seed0"
        return np.asarray(z[key], float) if z is not None and key in z.files else None
    raise KeyError(model)


def draw(ax, x, color, native=False, fill=True):
    if x is None:
        ax.text(0.5, 0.5, "data pending", transform=ax.transAxes, ha="center", va="center",
                fontsize=FS_NOTE, color="red")
        ax.set_yticks([])
        return
    lo, hi = (x.min(), x.max()) if native else (0.0, 1.0)
    if x.std() < COLLAPSE_SD:
        ax.axvline(x.mean(), color=color, lw=LW_MAIN)
        # 两条说明合成一条，放右上角（与旧图一致），避免与曲线或另一条说明挤在一起
        note(ax, "collapsed" + ("\nnative scale" if native else ""), loc="upper right")
        ax.set_yticks([])
        if native:
            ax.set_xlim(x.mean() - 1, x.mean() + 1)
        return
    if native:
        pad = 0.02 * (hi - lo)
        lo, hi = lo - pad, hi + pad
    xs = np.linspace(lo, hi, 400)
    dens = gaussian_kde(x)(xs)
    if fill:
        ax.fill_between(xs, 0, dens, color=color, alpha=FILL_ALPHA, lw=0)
    ax.plot(xs, dens, color=color, lw=LW_MAIN if color == COLOR["vtff"] else LW_SECONDARY)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, dens.max() * 1.15)
    if native:   # 说明文字放在峰的另一侧，避免压住曲线
        peak_right = xs[np.argmax(dens)] > (lo + hi) / 2
        note(ax, "native scale", loc="upper left" if peak_right else "upper right")


def grid(rows, out, letter_offset=0):
    fig, axes = plt.subplots(len(rows), 4, figsize=(183 * MM, 38 * MM * len(rows)),
                             gridspec_kw=dict(hspace=0.55, wspace=0.28))
    for i, model in enumerate(rows):
        for j, ds in enumerate(COLS):
            ax = axes[i, j]
            native = model == "Baumann"
            if model == "initial":
                color = GRAY
            else:
                color = MODEL_COLOR[model]
            draw(ax, get(ds, model), color, native=native)
            ax.grid(False)
            ax.tick_params(labelsize=6)
            if not native:
                ax.set_xticks([0, 0.5, 1])
                ax.set_xticklabels(["0", "0.5", "1"] if i == len(rows) - 1 else [])
            if i == 0:
                ax.set_title(COL_TITLE[ds], fontsize=7, fontweight="bold", pad=4)
            if j == 0:
                label = "Initial ($t$ = 0)" if model == "initial" else MODEL_LABEL[model]
                ax.set_ylabel(label, fontsize=7, fontweight="bold" if model == "VTFF" else "normal")
            if i == len(rows) - 1:
                ax.set_xlabel("Opinion, $x$", fontsize=7)
    save(fig, os.path.join(HERE, "output", out), sources=sorted(SOURCES))
    plt.close(fig)


def main():
    grid(["initial", "VTFF", "DW", "HK", "HN"], "Fig_SI_KDE_Grid_1")
    grid(["KB", "FJ", "Baumann", "Sasahara", "Sasahara+field"], "Fig_SI_KDE_Grid_2")
    missing = [(ds, m) for m in ["initial"] + MODEL_ORDER for ds in COLS if get(ds, m) is None]
    if missing:
        print("WARNING: cells without data (drawn as 'data pending'):", missing)
        print("run: scripts/experiments/reddit_remap/save_terminal_opinions_2015.py and "
              "scripts/experiments/extended_baselines/save_field_opinions_seed0.py")
    else:
        print("all cells have data")


if __name__ == "__main__":
    main()
