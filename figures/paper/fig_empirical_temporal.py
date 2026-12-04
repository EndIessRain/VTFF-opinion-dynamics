# -*- coding: utf-8 -*-
"""
图：Reddit 时间面板的两项检验（fig:empirical）
=============================================
原来是两个独立 PDF（fig_edge_dissolution_by_disagreement.pdf、fig_panel_threshold.pdf），
现在合成一张双栏图，两个面板 a、b。

a  边级面板：两端意见差距（十分位中点）与"下个月边消失"的关系。
   纵轴是控制了边权、两端度数、两端活跃度和月份之后的残差，乘 100 换成百分点。
   点 = 十分位均值，误差棒 = 95% CI。计算方式与
   scripts/experiments/temporal_validation/plot_temporal_results.py 完全一致。
b  社区级面板：本月社区意见方差（分位数尺度）与下月边消失率。
   点 = 十分位均值 ± 95% CI；红色竖线 = 阈值估计 c_hat；红色浅带 = bootstrap 95% CI。

数据来源：
  results/validation/temporal/edge_panel.csv.gz
  results/validation/temporal/binned_edge_dissolution_quantile.csv
  results/validation/temporal/nonlinear_quantile.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

sys.path.insert(0, pdt.P("scripts", "experiments", "temporal_validation"))
import quantile_inference as L  # noqa: E402

OUT = os.path.join(HERE, "output", "Fig_Empirical_Temporal")
TEMPORAL = pdt.P("results", "validation", "temporal")
EDGE_PANEL = os.path.join(TEMPORAL, "edge_panel.csv.gz")
BINNED = os.path.join(TEMPORAL, "binned_edge_dissolution_quantile.csv")
NONLINEAR = os.path.join(TEMPORAL, "nonlinear_quantile.json")
CTRL = ["log_w", "log_deg_u", "log_deg_v", "log_act_u", "log_act_v"]


def panel_a(ax):
    df = pd.read_csv(EDGE_PANEL)
    y = df["dissolved"].to_numpy(float)
    X, _ = L.design(df, CTRL, periods_col="month")
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    x = df["abs_dq"].to_numpy(float)
    qs = np.quantile(x, np.linspace(0, 1, 11))
    mids, means, ses = [], [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (x >= lo) & (x <= hi)
        r = resid[m]
        mids.append((lo + hi) / 2)
        means.append(r.mean())
        ses.append(r.std() / np.sqrt(m.sum()))
    mids, means, ses = np.array(mids), np.array(means) * 100, np.array(ses) * 100
    ax.axhline(0, color=INK2, lw=LW_REF, ls=":", zorder=1)
    ax.plot(mids, means, color=COLOR["fit"], lw=LW_SECONDARY, zorder=2)
    errorbar_I(ax, mids, means, 1.96 * ses, COLOR["fit"])
    ax.set_xlabel("Opinion difference, $|q_i - q_j|$")
    ax.set_ylabel("Adjusted edge-removal rate (pp)")
    ax.set_xlim(0, 1)
    note(ax, f"edge-months, $n$ = {len(df):,}", loc="lower right")
    return len(df)


def panel_b(ax):
    b = pd.read_csv(BINNED)
    nl = json.load(open(NONLINEAR, encoding="utf-8"))["edge_dissolution"]
    c, ci = nl["c_hat"], nl["c_ci"]
    ax.axvspan(ci[0], ci[1], color=COLOR["threshold"], alpha=FILL_ALPHA, lw=0, zorder=0)
    ax.axvline(c, color=COLOR["threshold"], lw=LW_REF, zorder=1)
    ax.text(c + 0.004, 0.03, rf"$\hat{{c}}$ = {c:.3f}", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=FS_NOTE, color=INK2)
    mids = (b.bin_lo + b.bin_hi) / 2
    errorbar_I(ax, mids, b.rate, [b.rate - b.ci_lo, b.ci_hi - b.rate], COLOR["fit"])
    ax.set_xlabel(r"Community opinion variance, $\sigma^2_{\mathrm{local}}$ (month $t$)")
    ax.set_ylabel("Edge-removal rate (month $t$+1)")
    ax.set_xlim(0, 0.15)
    note(ax, f"community-months, $n$ = {int(b.n.sum()):,}", loc="lower right")
    return c, ci


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=DOUBLE, gridspec_kw=dict(wspace=0.3))
    n_edges = panel_a(ax1)
    c, ci = panel_b(ax2)
    panel_labels(fig, [ax1, ax2])
    save(fig, OUT, sources=[EDGE_PANEL, BINNED, NONLINEAR])
    print(f"edge rows {n_edges}; threshold {c:.5f} CI {ci}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
