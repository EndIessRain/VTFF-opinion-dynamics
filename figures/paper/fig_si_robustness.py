# -*- coding: utf-8 -*-
"""
附录图：初始分布与分裂方式的稳健性（Fig_SI_Robustness，替换 Fig_E_Robustness）
==========================================================================
a  合成 HK 网络上三种初始观点分布（正态〔默认〕、均匀、双峰 Beta）下 VTFF 的终态 G/L
b  两种分裂方式（k-means 实心、中位数切分空心斜线）在 Reddit 2016 与合成 HK 上的终态 G/L
柱高 = 20 个种子的均值，误差棒 = 1 SD（旧图用的是 s.e.m.，这里与全文其他柱状图统一为 SD）。
G/L = 终态全局方差 / 终态局部方差（连通分支定义），取每个种子 CSV 的最后一行，与旧脚本
scripts/figures/plot_appendix_figures.py 的计算方式相同。

数据来源：results/matrix/ 下
  synthetic_hk_VTFF_initdefault / _inituniform / _initbimodal
  reddit2016_VTFF、synthetic_hk_VTFF（k-means）
  reddit2016_VTFF_median、synthetic_hk_VTFF_median（中位数切分）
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


def terminal_gl(folder):
    """每个种子最后一行的 global_variance / local_variance（局部方差下限 1e-12，与旧脚本一致）"""
    files = sorted(glob.glob(os.path.join(pdt.MATRIX_DIR, folder, "seed*.csv")))
    out = []
    for f in files:
        last = pd.read_csv(f, usecols=["global_variance", "local_variance"]).iloc[-1]
        out.append(float(last.global_variance) / max(float(last.local_variance), 1e-12))
    return np.array(out), files


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM),
                               gridspec_kw=dict(wspace=0.30, width_ratios=[1, 1.15]))
    sources = []
    # ---------------- a
    inits = [("synthetic_hk_VTFF_initdefault", "Gaussian\n(default)"),
             ("synthetic_hk_VTFF_inituniform", "Uniform"),
             ("synthetic_hk_VTFF_initbimodal", "Bimodal\n(Beta)")]
    vals = []
    for folder, _ in inits:
        v, fs = terminal_gl(folder)
        sources += fs
        vals.append(v)
    x = np.arange(len(inits))
    a.bar(x, [v.mean() for v in vals], width=0.55, color=DATASET_COLOR["synthetic_hk"],
          edgecolor="white", linewidth=0.3, zorder=3)
    a.errorbar(x, [v.mean() for v in vals], yerr=[v.std(ddof=1) for v in vals], fmt="none",
               ecolor=INK2, elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
    a.set_xticks(x)
    a.set_xticklabels([lab for _, lab in inits])
    a.set_xlim(-0.6, len(inits) - 0.4)
    a.set_ylim(0, None)
    a.set_ylabel(r"Terminal $G/L$")
    note(a, "Synthetic HK, VTFF", loc="upper left")
    print("a:", [(lab.replace("\n", " "), round(v.mean(), 1), round(v.std(ddof=1), 1), len(v))
                 for (_, lab), v in zip(inits, vals)])

    # ---------------- b
    ds_list = ["reddit2016", "synthetic_hk"]
    w = 0.36
    res = {}
    for i, (suffix, label) in enumerate([("", "$k$-means"), ("_median", "Median")]):
        ms, es = [], []
        for ds in ds_list:
            v, fs = terminal_gl(f"{ds}_VTFF{suffix}")
            sources += fs
            ms.append(v.mean())
            es.append(v.std(ddof=1))
            res[(ds, label)] = (round(v.mean(), 1), round(v.std(ddof=1), 1), len(v))
        xs = np.arange(len(ds_list)) + (i - 0.5) * w
        cols = [DATASET_COLOR[ds] for ds in ds_list]
        if suffix:
            b.bar(xs, ms, width=w, facecolor="white", edgecolor=cols, hatch="////", linewidth=0.8, zorder=3)
        else:
            b.bar(xs, ms, width=w, color=cols, edgecolor="white", linewidth=0.3, zorder=3)
        b.errorbar(xs, ms, yerr=es, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
    b.bar([np.nan], [1], color=GRAY, label="$k$-means split")
    b.bar([np.nan], [1], facecolor="white", edgecolor=GRAY, hatch="////", label="Median split")
    b.set_xticks(np.arange(len(ds_list)))
    b.set_xticklabels([DATASET_LABEL[ds] for ds in ds_list])
    b.set_xlim(-0.6, len(ds_list) - 0.4)
    b.set_ylim(0, None)
    b.set_ylabel(r"Terminal $G/L$")
    b.legend(loc="upper left")
    print("b:", res)
    panel_labels(fig, [a, b])
    save(fig, os.path.join(HERE, "output", "Fig_SI_Robustness"), sources=sources)


if __name__ == "__main__":
    main()
