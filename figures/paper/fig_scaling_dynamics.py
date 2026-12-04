# -*- coding: utf-8 -*-
"""
图：有限窗口标度与方差轨迹（Fig4，fig:scaling_dynamics）
=====================================================
a  首次裂变时刻 t0 随外场强度 γ 的变化（等间距坐标；2026-11-21 前为双对数轴）。点 = 每个 γ 下已裂变运行的均值，
   误差棒 = ±1 s.d.（2026-11-17 前为 s.e.m.）；蓝线 = 幂函数拟合 t0 = a·γ^(-b)。公式里不再给 t0 加平均号（横线），
   "均值"这层意思由图例说明。只统计 500 步内确实裂变的运行。
b  γ = 0.22 的一条全局方差轨迹（灰点）与"指数衰减 + S 形增长"拟合（蓝线）；
   红色虚线 = 该运行的首次裂变时刻；灰色点线 = 拟合的 S 形中点 τ。

与旧图的差别：字体 Arial、线宽/字号按样式；拟合线蓝、数据点深灰；t0 线红、τ 线灰。
数值（2026-09-28 按本脚本重新拟合为准）：幂律 a≈3.554, b≈2.4243, R²≈0.9987；事件数 395/420；
τ≈193.5, R²≈0.9968（与附录 Fig_SI_Variance_Fits 用同一拟合设置）。图上只保留到 t0 = 3.56 γ^−2.42、R² 三位小数，不写过细的位数。

数据来源：
  results/legacy/phase_sweep/raw_t0_data.csv
  results/legacy/fig4_scaling/Result_Gamma0.22_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv
"""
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

OUT = os.path.join(HERE, "output", "Fig_Scaling_Dynamics")
PHASE = pdt.P("results", "legacy", "phase_sweep")
T0_FILE = os.path.join(PHASE, "raw_t0_data.csv")
TRAJ_FILE = os.path.join(pdt.P("results", "legacy", "fig4_scaling"), "Result_Gamma0.22_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv")
N_DESIGNED = 21 * 20   # 21 个 γ × 20 次


def power_law(x, a, b):
    return a * x ** (-b)


def variance_model(t, A, lam, K, r, tau, C):
    """指数衰减 + S 形增长 + 常数"""
    return A * np.exp(-lam * t) + K / (1.0 + np.exp(-r * (t - tau))) + C


def r2(obs, pred):
    return 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)


def panel_a(ax):
    t0 = pd.read_csv(T0_FILE)
    agg = t0.groupby("gamma")["t0"].agg(["mean", "std", "count"]).reset_index()
    g, m = agg["gamma"].to_numpy(float), agg["mean"].to_numpy(float)
    sd = agg["std"].to_numpy(float)   # 2026-11-17：误差棒由 s.e.m. 改为 ±1 s.d.，与全文统一；拟合不受影响
    pars, _ = curve_fit(power_law, g, m, p0=(3.56, 2.424))
    fit_r2 = r2(m, power_law(g, *pars))

    gg = np.linspace(g.min(), g.max(), 200)
    ax.plot(gg, power_law(gg, *pars), color=COLOR["fit"], lw=LW_MAIN, zorder=2, label="Power-law fit")
    errorbar_I(ax, g, m, sd, INK2, label="Mean ± s.d. over fissioned runs")
    # 等间距坐标（双对数坐标会把幂律画成直线，易被误读）；
    # 横轴名与正文统一为 field strength
    ax.set_xlabel(r"Field strength, $\gamma$")
    ax.set_ylabel(r"First-fission time, $t_0$")
    ax.set_xlim(0.19, 0.41)
    ax.set_xticks([0.2, 0.25, 0.3, 0.35, 0.4])
    ax.set_xticklabels(["0.20", "0.25", "0.30", "0.35", "0.40"])
    ax.set_ylim(0, 250)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.legend(loc="upper right")
    note(ax, rf"$t_0 = {pars[0]:.2f}\,\gamma^{{-{pars[1]:.2f}}}$" "\n"
             rf"$R^2 = {fit_r2:.3f}$; events {len(t0)}/{N_DESIGNED}", loc="lower left")
    return pars, fit_r2, len(t0)


def panel_b(ax):
    df = pd.read_csv(TRAJ_FILE, usecols=["step", "global_variance", "fission_history"])
    t = df["step"].to_numpy(float)
    v = df["global_variance"].to_numpy(float)
    hist = literal_eval(df["fission_history"].iloc[-1])
    t_fission = hist[0][0] if hist else np.nan
    # 初值与边界和附录图 Fig_SI_Variance_Fits（旧 SIFig1）完全相同，保证同一条轨迹的 τ 在正文和附录里一致
    p0 = [v.min(), 0.02, v.max() - v.min(), 0.05, t[np.argmax(np.gradient(v))], 0.0]
    bounds = ([0, 0, 0, 0.001, 0, -0.1], [1, 1, 1, 1.0, 500, 0.5])
    pars, _ = curve_fit(variance_model, t, v, p0=p0, bounds=bounds, maxfev=10000)
    fit = variance_model(t, *pars)
    fit_r2 = r2(v, fit)
    tau = pars[4]

    ax.plot(t, v, "o", color=LIGHT_GRAY, ms=2, markeredgewidth=0, ls="none", label="Simulation", zorder=2)
    ax.plot(t, fit, color=COLOR["fit"], lw=LW_MAIN, label="Descriptive fit", zorder=3)
    ax.axvline(t_fission, color=COLOR["threshold"], lw=LW_REF, ls="--", zorder=1,
               label=rf"First fission, $t_0$ = {t_fission:.0f}")
    ax.axvline(tau, color=INK2, lw=LW_REF, ls=":", zorder=1, label=rf"Fit midpoint, $\tau$ = {tau:.0f}")
    ax.set_xlim(0, 500)
    ax.set_xlabel("Time step, $t$")
    ax.set_ylabel(r"Global variance, $\sigma^2_{\mathrm{global}}$")
    ax.legend(loc="lower right")
    note(ax, rf"$\gamma = 0.22$" "\n" rf"$R^2 = {fit_r2:.3f}$", loc="upper left")
    return tau, fit_r2, t_fission


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=DOUBLE, gridspec_kw=dict(wspace=0.32))
    pa, r2a, n_ev = panel_a(ax1)
    tau, r2b, tf = panel_b(ax2)
    panel_labels(fig, [ax1, ax2])
    save(fig, OUT, sources=[T0_FILE, TRAJ_FILE])
    print(f"power law a={pa[0]:.4f} b={pa[1]:.4f} R2={r2a:.5f} events={n_ev}")
    print(f"gamma=0.22: tau={tau:.2f} R2={r2b:.5f} first fission={tf}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
