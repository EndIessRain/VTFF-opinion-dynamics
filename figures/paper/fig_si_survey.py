# -*- coding: utf-8 -*-
"""Supplementary Fig. (Note 11): weekly discomfort and actions in the scenario-based
behavioural experiment.

a  mean discomfort (0-10) per week, human (n = 50) and AI (n = 100); 95% CI (t)
b  share of human participants choosing each of the five actions per week
c  same for AI participants

Data: results/paper_stats/survey_weekly.csv (written by stats_batch5.py).
Style: the shared VTFF figure style (figures/style/vtff_style.py in the repository).
Run from the repository root:  python figures/paper/fig_si_survey.py
Output: figures/paper/output/Fig_SI_Survey.{pdf,png,sources.json}
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "figures", "style"))
from vtff_style import *  # noqa: E402,F401,F403

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO, "results", "paper_stats", "survey_weekly.csv")
OUT = os.path.join(HERE, "output", "Fig_SI_Survey")

ACTIONS = ["Keep reading as usual", "Post less, only read", "Mute notifications",
           "Block certain members", "Leave the group"]
ACTION_COLORS = [GRID, LIGHT_GRAY, BLUE, ORANGE, RED]
SAMPLES = [("human", "Human participants", INK, "o"), ("ai_new", "AI participants", GRAY, "s")]


def main():
    d = pd.read_csv(SRC)
    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 62 * MM),
                             gridspec_kw=dict(wspace=0.38, left=0.07, right=0.985, top=0.88, bottom=0.27))
    weeks = np.arange(1, 6)

    ax = axes[0]
    for name, label, color, marker in SAMPLES:
        g = d[d["sample"] == name].sort_values("week")
        n = int(g[[f"action_{k}" for k in range(1, 6)]].iloc[0].sum())
        err = np.vstack([g.discomfort_mean - g.ci_lo, g.ci_hi - g.discomfort_mean])
        ax.errorbar(weeks, g.discomfort_mean, yerr=err, color=color, marker=marker, ms=3.5, lw=LW_MAIN,
                    elinewidth=0.8, capsize=2, capthick=0.8, label=f"{label} ($n$ = {n})", zorder=3)
    ax.set_xticks(weeks)
    ax.set_xlim(0.6, 5.4)
    ax.set_ylim(0, 10)
    ax.set_xlabel("Week")
    ax.set_ylabel("Discomfort (0–10)")
    # direct labels in empty regions (above the AI line, below the human line)
    ax.grid(axis="x", visible=False)   # week ticks suffice; keeps the direct labels clear of grid lines
    box = dict(facecolor="white", edgecolor="none", pad=0.6)
    ax.text(3.0, 9.3, "AI participants ($n$ = 100)", color=GRAY, ha="center", va="center", fontsize=6.5,
            bbox=box, zorder=4)
    ax.text(4.0, 2.7, "Human participants\n($n$ = 50)", color=INK, ha="center", va="center", fontsize=6.5,
            bbox=box, zorder=4)

    for ax, (name, label, _, _) in zip(axes[1:], SAMPLES):
        g = d[d["sample"] == name].sort_values("week")
        counts = g[[f"action_{k}" for k in range(1, 6)]].to_numpy(float)
        share = 100 * counts / counts.sum(axis=1, keepdims=True)
        bottom = np.zeros(len(weeks))
        for k in range(5):
            ax.bar(weeks, share[:, k], bottom=bottom, width=0.72, color=ACTION_COLORS[k],
                   edgecolor="white", linewidth=0.4, label=ACTIONS[k], zorder=2)
            bottom += share[:, k]
        ax.set_xticks(weeks)
        ax.set_xlim(0.4, 5.6)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Week")
        ax.set_ylabel("Participants (%)")
        ax.set_title(f"{label} ($n$ = {int(counts[0].sum())})", fontsize=7, pad=3)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.2, columnspacing=1.0, fontsize=6.5)
    panel_labels(fig, axes)

    fig.canvas.draw()
    save(fig, OUT, sources=[SRC])
    print("saved", OUT)


if __name__ == "__main__":
    main()
