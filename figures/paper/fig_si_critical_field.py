# -*- coding: utf-8 -*-
"""
附录图：临界外场强度 γ50（替换旧的 SIFig_PhaseDiagram）
====================================================
γ50 = 裂变概率为 50% 时的外场强度（500 步内是否发生第一次裂变；对每个条件做逻辑斯蒂拟合）。

a  Reddit 2016 与 Reddit 2015（统一映射）的裂变概率随 γ 变化。点 = 每个 γ 的实测比例，
   曲线 = 逻辑斯蒂拟合；竖虚线 = 主实验所用 γ = 0.55。
b  公式 A 的数据塌缩：γ50 = γ0(网络) × (1 − s·V0)。7 个网络 × 7 个 V0（观点对称、随机放置）。
   纵轴是 γ50 / γ0，γ0 是各网络单独的截距；蓝线 = 共同的 1 − s·V0。
c  密度效应：有效临界外场 p_media × γ50 随平均度 ⟨k⟩ 变化（Holme-Kim 网络，观点对称、随机放置）。
   蓝点 = 本次扫描（p_media = 0.4，σ²_th = 0.07，V0 = 0.0225，误差棒 = 95% bootstrap 区间）；
   灰方块 = 早先的相图扫描（p_media = 0.3，σ²_th = 0.07）。两者换算到同一把尺子上后基本重合。
d  公式 B 的数据塌缩：γ50 = c · (σ²_th)^b · (1 − s·V0)。HK ⟨k⟩ = 8，σ²_th = 0.05–0.11。
   纵轴是 γ50 / (σ²_th)^b；灰色点，形状区分阈值；蓝线 = c · (1 − s·V0)。

所有拟合都在本脚本里重新计算，数值打印到终端。

数据来源：
  results/validation/gamma_critical/analysis/gamma_c_table.csv   （各条件的 γ50 与 95% 区间）
  results/validation/gamma_critical/runs.csv                      （a 图的逐次结果）
  results/summary/phase_diagram_results.csv            （c 图的早先相图扫描，逐次结果）
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

sys.path.insert(0, pdt.P("scripts", "experiments", "gamma_critical"))
from analyze_gamma_critical import fit_logistic  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_SI_Critical_Field")
GC = pdt.P("results", "validation", "gamma_critical")
TABLE = os.path.join(GC, "analysis", "gamma_c_table.csv")
RUNS = os.path.join(GC, "runs.csv")
OLD_PHASE = pdt.P("results", "summary", "phase_diagram_results.csv")
GAMMA_USED = 0.55
HORIZON = 500
NET_ORDER = ["hk_k4", "hk_k8", "hk_k16", "hk_k32", "er_k8", "ws_k8", "polblogs"]


def logistic(g, g50, w):
    return 1.0 / (1.0 + np.exp(-(g - g50) / w))


# ------------------------------------------------------------------ a
def panel_a(ax):
    runs = pd.read_csv(RUNS)
    runs = runs[(runs.status == "ok") & (runs.block == "E")]
    runs["fis"] = ((runs.fission == 1) & (runs.t0 <= HORIZON)).astype(int)
    out = {}
    for net, ds, marker in [("reddit2016", "reddit2016", "o"), ("reddit2015R", "reddit2015", "s")]:
        d = runs[runs.net == net]
        agg = d.groupby("gamma").fis.agg(["sum", "count"]).reset_index()
        g50, w = fit_logistic(agg.gamma.to_numpy(), agg["sum"].to_numpy(), agg["count"].to_numpy())
        out[ds] = g50
        gg = np.linspace(0.40, 0.70, 400)
        ax.plot(gg, logistic(gg, g50, w), color=DATASET_COLOR[ds], lw=LW_MAIN, zorder=2)
        sel = agg[(agg.gamma >= 0.40) & (agg.gamma <= 0.70)]
        ax.plot(sel.gamma, sel["sum"] / sel["count"], marker, color=DATASET_COLOR[ds], ls="none",
                label=DATASET_LABEL[ds], zorder=3)
    ax.axvline(GAMMA_USED, color=INK2, lw=LW_REF, ls="--", zorder=1)
    ax.text(GAMMA_USED + 0.003, 0.45, r"$\gamma$ = 0.55 (main runs)", fontsize=FS_NOTE, color=INK2,
            va="center", ha="left", rotation=90)
    note(ax, rf"$\gamma_{{50}}$: {out['reddit2016']:.3f} (2016)" "\n"
             rf"$\gamma_{{50}}$: {out['reddit2015']:.3f} (2015)", loc="lower right")
    ax.set_xlim(0.40, 0.70)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel(r"Field strength, $\gamma$")
    ax.set_ylabel("Fission probability within 500 steps")
    ax.legend(loc="center left")
    return out


# ------------------------------------------------------------------ b
def panel_b(ax, tab):
    T = tab[(tab.block == "T") & tab.net.isin(NET_ORDER)].copy()
    nets = [n for n in NET_ORDER if n in set(T.net)]
    idx = T.net.map({n: i for i, n in enumerate(nets)}).to_numpy()

    def model(X, *p):
        i, v = X
        return np.asarray(p[:-1])[i.astype(int)] * (1 - p[-1] * v)

    p, cov = curve_fit(model, (idx, T.V0.to_numpy()), T.gamma50.to_numpy(),
                       p0=[0.15] * len(nets) + [6.0], maxfev=20000)
    s, s_se = p[-1], np.sqrt(cov[-1, -1])
    g0 = dict(zip(nets, p[:-1]))
    T["ratio"] = T.gamma50 / T.net.map(g0)
    pred = model((idx, T.V0.to_numpy()), *p)
    r2 = 1 - np.sum((T.gamma50 - pred) ** 2) / np.sum((T.gamma50 - T.gamma50.mean()) ** 2)

    ax.plot(T.V0, T.ratio, "o", color=INK2, ms=3.2, ls="none", alpha=0.85, zorder=3,
            label=f"{len(nets)} networks, {len(T)} conditions")
    vv = np.linspace(0, T.V0.max() * 1.05, 100)
    ax.plot(vv, 1 - s * vv, color=COLOR["fit"], lw=LW_MAIN, zorder=2, label=r"$1 - s\,V_0$")
    ax.set_xlim(0, T.V0.max() * 1.05)
    ax.set_xlabel(r"Initial opinion variance, $V_0$")
    ax.set_ylabel(r"$\gamma_{50}\,/\,\gamma_0$")
    ax.legend(loc="lower left")
    note(ax, rf"$\gamma_{{50}} = \gamma_0\,(1 - s\,V_0)$" "\n" rf"$s$ = {s:.1f}; $R^2$ = {r2:.3f}",
         loc="upper right")
    return s, s_se, r2, g0


# ------------------------------------------------------------------ c
def panel_c(ax, tab):
    new = tab[(tab.block == "T") & tab.net.str.startswith("hk_k") & np.isclose(tab.V0_target, 0.0225)].copy()
    new = new.sort_values("mean_degree")
    P_NEW, P_OLD = 0.4, 0.3
    yerr = [P_NEW * (new.gamma50 - new.ci_lo), P_NEW * (new.ci_hi - new.gamma50)]
    old = pd.read_csv(OLD_PHASE)
    rows = []
    for m, g in old.groupby("m"):
        a = g.groupby("gamma").fission_occurred.agg(["sum", "count"]).reset_index()
        g50, _ = fit_logistic(a.gamma.to_numpy(), a["sum"].to_numpy(), a["count"].to_numpy())
        rows.append((g.avg_degree.mean(), g50))
    old = pd.DataFrame(rows, columns=["k", "g50"]).sort_values("k")

    ax.plot(old.k, P_OLD * old.g50, "s-", color=GRAY, lw=LW_SECONDARY, ms=3.5, zorder=2,
            label=r"Earlier sweep ($p_{\mathrm{media}}$ = 0.3)")
    ax.errorbar(new.mean_degree, P_NEW * new.gamma50, yerr=yerr, fmt="none", ecolor=COLOR["fit"],
                elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
    ax.plot(new.mean_degree, P_NEW * new.gamma50, "o-", color=COLOR["fit"], lw=LW_MAIN, zorder=4,
            label=r"This sweep ($p_{\mathrm{media}}$ = 0.4)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32])
    ax.set_xticklabels(["4", "8", "16", "32"])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Mean degree, $\langle k\rangle$ (Holme–Kim)")
    ax.set_ylabel(r"Effective critical field, $p_{\mathrm{media}}\,\gamma_{50}$")
    ax.legend(loc="lower right")
    note(ax, r"$\sigma^2_{\mathrm{th}}$ = 0.07; this sweep: $V_0$ = 0.0225", loc="upper left")
    return new[["mean_degree", "gamma50"]], old


# ------------------------------------------------------------------ d
def panel_d(ax, tab):
    B = tab[(tab.net == "hk_k8") & (tab.homophily == 0) & tab.block.isin(["S", "T"])].copy()

    def model(X, c, b, s):
        v, th = X
        return c * th ** b * (1 - s * v)

    p, cov = curve_fit(model, (B.V0.to_numpy(), B.sigma_th.to_numpy()), B.gamma50.to_numpy(),
                       p0=[0.3, 0.25, 6.0], maxfev=20000)
    c, b, s = p
    se = np.sqrt(np.diag(cov))
    pred = model((B.V0.to_numpy(), B.sigma_th.to_numpy()), *p)
    r2 = 1 - np.sum((B.gamma50 - pred) ** 2) / np.sum((B.gamma50 - B.gamma50.mean()) ** 2)
    B["scaled"] = B.gamma50 / B.sigma_th ** b
    for k, (th, d) in enumerate(B.groupby("sigma_th")):
        ax.plot(d.V0, d.scaled, MARKERS[k], color=INK2, ms=3.5, ls="none", zorder=3,
                markerfacecolor=INK2 if k % 2 == 0 else "white", markeredgecolor=INK2,
                label=rf"$\sigma^2_{{\mathrm{{th}}}}$ = {th:.2f}")
    vv = np.linspace(0, B.V0.max() * 1.05, 100)
    ax.plot(vv, c * (1 - s * vv), color=COLOR["fit"], lw=LW_MAIN, zorder=2)
    ax.set_xlim(0, B.V0.max() * 1.05)
    ax.set_xlabel(r"Initial opinion variance, $V_0$")
    ax.set_ylabel(r"$\gamma_{50}\,/\,(\sigma^2_{\mathrm{th}})^{b}$")
    ax.legend(loc="lower left", ncol=2, columnspacing=0.8)
    note(ax, rf"$\gamma_{{50}} = c\,(\sigma^2_{{\mathrm{{th}}}})^{{b}}\,(1 - s\,V_0)$" "\n"
             rf"$b$ = {b:.2f}; $s$ = {s:.1f}; $R^2$ = {r2:.3f}", loc="upper right")
    return p, se, r2


def main():
    tab = pd.read_csv(TABLE)
    fig, axes = plt.subplots(2, 2, figsize=DOUBLE_TALL, gridspec_kw=dict(wspace=0.32, hspace=0.42))
    a_out = panel_a(axes[0, 0])
    sA, sA_se, r2A, g0 = panel_b(axes[0, 1], tab)
    new, old = panel_c(axes[1, 0], tab)
    pB, seB, r2B = panel_d(axes[1, 1], tab)
    panel_labels(fig, axes.ravel())
    save(fig, OUT, sources=[TABLE, RUNS, OLD_PHASE])
    print("a  gamma50:", {k: round(v, 3) for k, v in a_out.items()})
    print(f"b  formula A: s = {sA:.2f} (se {sA_se:.2f}), R2 = {r2A:.4f}; gamma0 =",
          {k: round(v, 3) for k, v in g0.items()})
    print("c  new sweep (k, gamma50):", [(round(a, 1), round(b, 3)) for a, b in new.to_numpy()])
    print("   old sweep (k, gamma50):", [(round(a, 1), round(b, 3)) for a, b in old.to_numpy()])
    print(f"d  formula B: c = {pB[0]:.3f}, b = {pB[1]:.3f} (se {seB[1]:.3f}), s = {pB[2]:.2f} (se {seB[2]:.2f}), R2 = {r2B:.4f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
