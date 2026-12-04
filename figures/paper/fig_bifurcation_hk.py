# -*- coding: utf-8 -*-
"""
图：临界点分岔（Fig5，fig:bifurcation），Holme-Kim 补跑版
=========================================================
数据：results/validation/hk_rerun_3_6/bifurcation_summary.csv、bifurcation_trajectories.csv
  （scripts/experiments/hk_rerun_3_6/run_hk_rerun.py bifurcation --gamma 0.185 --n-runs 1000；
   现行模型，Holme-Kim，N_min = 15，种子 1000–1999）
γ = 0.185 为同一设置下实测的 γ50。

画哪 20 条：按 1000 次的总体裂变比例（53.5%）分层抽取，四舍五入为 11 次裂变 + 9 次共识；
各取种子顺序中最靠前的 11 次裂变和 9 次共识（规则固定，不看轨迹形状）。
结局按 500 步后的连通分量数判定：1 个为共识，多于 1 个为裂变。

样式与 fig_bifurcation.py（旧版 BA 图）相同。

用法：python figures/paper/fig_bifurcation_hk.py [--out 输出路径（不含扩展名）]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "style"))
sys.path.insert(0, HERE)
from vtff_style import *  # noqa: E402,F401,F403
import paper_data as pdt  # noqa: E402

RUN_DIR = pdt.P("results", "validation", "hk_rerun_3_6")
TRAJ = os.path.join(RUN_DIR, "bifurcation_trajectories.csv")
SUMMARY = os.path.join(RUN_DIR, "bifurcation_summary.csv")
GAMMA = 0.185
SIGMA_TH = 0.06
N_SHOW = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "output", "Fig_Bifurcation"))
    out = ap.parse_args().out

    summ = pd.read_csv(SUMMARY)
    summ = summ[np.isclose(summ.gamma, GAMMA)].sort_values("seed")
    summ["outcome"] = np.where(summ.n_communities > 1, "fragmentation", "consensus")
    traj = pd.read_csv(TRAJ)
    traj = traj[np.isclose(traj.gamma, GAMMA)]
    n_all = len(summ)
    k_all = int((summ.outcome == "fragmentation").sum())
    p = k_all / n_all
    ci = 1.96 * np.sqrt(p * (1 - p) / n_all)

    n_frag = int(round(N_SHOW * p))
    show = {"fragmentation": summ[summ.outcome == "fragmentation"].seed.tolist()[:n_frag],
            "consensus": summ[summ.outcome == "consensus"].seed.tolist()[:N_SHOW - n_frag]}

    fig, ax = plt.subplots(figsize=SINGLE)
    for key in ["consensus", "fragmentation"]:
        for seed in show[key]:
            d = traj[traj.seed == seed].sort_values("step")
            ax.plot(d.step, d.global_variance, color=COLOR[key], lw=LW_SECONDARY, alpha=LINE_ALPHA, zorder=2)
    threshold_line(ax, SIGMA_TH, r"$\sigma^2_{\mathrm{th}}$", color=INK2, label_pos=0.02)
    handles = [Line2D([0], [0], color=COLOR["consensus"], lw=LW_MAIN,
                      label=f"Consensus ({len(show['consensus'])}/{N_SHOW})"),
               Line2D([0], [0], color=COLOR["fragmentation"], lw=LW_MAIN,
                      label=f"Fragmentation ({len(show['fragmentation'])}/{N_SHOW})")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    note(ax, rf"$\gamma$ = {GAMMA}; {N_SHOW} runs shown", loc="upper left")
    ax.set_xlim(0, 500)
    ax.set_ylim(0, None)
    ax.set_xlabel("Time step, $t$")
    ax.set_ylabel(r"Global variance, $\sigma^2_{\mathrm{global}}$")
    save(fig, out, sources=[TRAJ, SUMMARY])
    print(f"seeds shown: fragmentation {show['fragmentation']}; consensus {show['consensus']}")
    print(f"all {n_all} runs: fragmentation {k_all} ({p:.1%}, 95% CI {p - ci:.1%}–{p + ci:.1%})")
    print("saved", out)


if __name__ == "__main__":
    main()
