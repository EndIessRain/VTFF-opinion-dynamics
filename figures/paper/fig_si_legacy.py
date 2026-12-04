# -*- coding: utf-8 -*-
"""
附录图（旧版模型的两张图，按新样式重画；数据不变）
================================================
Fig_SI_Variance_Fits（替换 SIFig1）
  γ = 0.20–0.30 六条全局方差轨迹（灰点）与"指数衰减 + S 形增长"描述性拟合（蓝线）；
  灰色点线 = 拟合的 S 形中点 τ。面板内小字给出 R² 与 τ。
  拟合式、初值和边界与旧脚本 scripts/figures/legacy/generate_SI_fitting_curves.py 相同。
Fig_SI_Topology（替换 SIFig3）
  γ = 0.25 时四种网络（Holme–Kim、Barabási–Albert、Erdős–Rényi、Watts–Strogatz）上的
  全局方差（蓝实线）与局部方差（橙虚线）；灰色点线 = 首次裂变时刻 t0。

数据来源：
  results/legacy/fig4_scaling/Result_Gamma0.{20..30}_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv
  results/legacy/topology_gamma025/{HK,BA,ER,WS}/Result_Gamma0.25_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv
"""
import glob
import os
import sys
from ast import literal_eval

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

FIT_DIR = pdt.P("results", "legacy", "fig4_scaling")
TOPO_DIR = pdt.P("results", "legacy", "topology_gamma025")
TOPOS = [("HK", "Holme–Kim"), ("BA", "Barabási–Albert"), ("ER", "Erdős–Rényi"), ("WS", "Watts–Strogatz")]


def variance_model(t, A, lam, K, r, tau, C):
    return A * np.exp(-lam * t) + K / (1.0 + np.exp(-r * (t - tau))) + C


def variance_fits():
    files = sorted(glob.glob(os.path.join(FIT_DIR, "Result_Gamma*.csv")))
    fig, axes = plt.subplots(2, 3, figsize=(183 * MM, 105 * MM), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.12, hspace=0.30))
    rows = []
    for ax, f in zip(axes.ravel(), files):
        g = float(os.path.basename(f).split("Gamma")[1].split("_")[0])
        d = pd.read_csv(f, usecols=["step", "global_variance"])
        t, v = d.step.to_numpy(float), d.global_variance.to_numpy(float)
        p0 = [v.min(), 0.02, v.max() - v.min(), 0.05, t[np.argmax(np.gradient(v))], 0.0]
        bounds = ([0, 0, 0, 0.001, 0, -0.1], [1, 1, 1, 1.0, 500, 0.5])
        p, _ = curve_fit(variance_model, t, v, p0=p0, bounds=bounds, maxfev=10000)
        fit = variance_model(t, *p)
        r2 = 1 - np.sum((v - fit) ** 2) / np.sum((v - v.mean()) ** 2)
        ax.plot(t[::2], v[::2], "o", color=LIGHT_GRAY, ms=1.8, markeredgewidth=0, ls="none", zorder=2)
        tt = np.linspace(0, 500, 500)
        ax.plot(tt, variance_model(tt, *p), color=COLOR["fit"], lw=LW_MAIN, zorder=3)
        ax.axvline(p[4], color=INK2, lw=LW_REF, ls=":", zorder=1)
        ax.set_title(rf"$\gamma$ = {g:.2f}", fontsize=8)
        note(ax, rf"$R^2$ = {r2:.3f}" "\n" rf"$\tau$ = {p[4]:.0f}", loc="lower right")
        rows.append((g, p[4], r2))
    for ax in axes[1]:
        ax.set_xlabel("Time step, $t$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Global variance, $\sigma^2_{\mathrm{global}}$")
    axes[0, 0].set_xlim(0, 500)
    # 图例只放一次：数据点、拟合线、中点
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color=LIGHT_GRAY, ls="none", ms=3, label="Simulation"),
               Line2D([0], [0], color=COLOR["fit"], lw=LW_MAIN, label="Descriptive fit"),
               Line2D([0], [0], color=INK2, lw=LW_REF, ls=":", label=r"Fit midpoint $\tau$")]
    axes[1, 0].legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.45))   # γ = 0.26 面板右侧中部是空的
    panel_labels(fig, axes.ravel(), dx_mm=5.0, dy_mm=1.0)
    save(fig, os.path.join(HERE, "output", "Fig_SI_Variance_Fits"), sources=files)
    print("variance fits (gamma, tau, R2):", [(g, round(a, 1), round(b, 4)) for g, a, b in rows])


def topology():
    fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 115 * MM), gridspec_kw=dict(wspace=0.25, hspace=0.42))
    srcs = []
    for ax, (key, name) in zip(axes.ravel(), TOPOS):
        f = glob.glob(os.path.join(TOPO_DIR, key, "Result_*.csv"))[0]
        srcs.append(f)
        d = pd.read_csv(f, usecols=["step", "global_variance", "local_variance", "fission_history"])
        hist = literal_eval(d.fission_history.iloc[-1])
        t0 = hist[0][0] if hist else np.nan
        ax.plot(d.step, d.global_variance, color=COLOR["global"], lw=LW_MAIN,
                label=r"$\sigma^2_{\mathrm{global}}$", zorder=3)
        ax.plot(d.step, d.local_variance, color=COLOR["local"], lw=LW_MAIN, ls="--",
                label=r"$\sigma^2_{\mathrm{local}}$", zorder=3)
        ax.axvline(t0, color=INK2, lw=LW_REF, ls=":", zorder=1)
        ax.text(t0 + 6, 0.97, rf"$t_0$ = {t0}", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=FS_NOTE, color=INK2)
        ax.set_title(name, fontsize=8)
        ax.set_xlim(0, 500)
        ax.set_ylim(0, None)
        ax.set_xlabel("Time step, $t$")
        ax.set_ylabel("Opinion variance")
        ax.legend(loc="center right")
        print(f"{name}: t0 = {t0}, terminal global {d.global_variance.iloc[-1]:.3f}, local {d.local_variance.iloc[-1]:.4f}")
    panel_labels(fig, axes.ravel())
    save(fig, os.path.join(HERE, "output", "Fig_SI_Topology"), sources=srcs)


if __name__ == "__main__":
    variance_fits()
    topology()
