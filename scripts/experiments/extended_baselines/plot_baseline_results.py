"""Extended-baseline figures: terminal KDEs and specificity bars."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sstats

import os
REPO_ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("VTFF_BASELINE_OUTPUT", REPO_ROOT / "outputs" / "extended_baselines"))
DATASETS = ["reddit2016", "reddit2015", "covid", "synthetic_hk"]
DS_LABEL = {"reddit2016": "Reddit 2016", "reddit2015": "Reddit 2015",
            "covid": "COVID-19", "synthetic_hk": "Synthetic HK"}
MODELS = ["initial", "FJ", "Baumann", "Sasahara"]
M_LABEL = {"initial": "Initial ($t=0$)", "FJ": "Friedkin–Johnsen",
           "Baumann": "Baumann (static)", "Sasahara": "Sasahara"}
COLORS = {"initial": "#888888", "FJ": "#1f77b4", "Baumann": "#2ca02c",
          "Sasahara": "#d62728"}


def kde_fig():
    z = np.load(OUT / "terminal_opinions_seed0.npz")
    fig, axes = plt.subplots(len(MODELS), len(DATASETS), figsize=(14, 9),
                             sharex="col")
    for j, dsn in enumerate(DATASETS):
        for i, m in enumerate(MODELS):
            ax = axes[i, j]
            x = np.asarray(z[f"{dsn}__{m}"] if m != "initial"
                           else z[f"{dsn}__initial"], dtype=float)
            native = m == "Baumann"
            if np.var(x) < 1e-14:
                ax.axvline(float(np.mean(x)), color=COLORS[m], lw=2)
            else:
                kde = sstats.gaussian_kde(x)
                lo, hi = x.min(), x.max()
                pad = 0.08 * (hi - lo + 1e-9)
                g = np.linspace(lo - pad, hi + pad, 400)
                ax.fill_between(g, kde(g), color=COLORS[m], alpha=0.55, lw=1.2)
            if i == 0:
                ax.set_title(DS_LABEL[dsn], fontsize=11)
            if j == 0:
                ax.set_ylabel(M_LABEL[m], fontsize=9)
            ax.set_yticks([])
            if native:
                ax.text(0.97, 0.85, "native scale", transform=ax.transAxes,
                        fontsize=7, ha="right", color="#555555")
            else:
                ax.set_xlim(-0.02, 1.02)
    axes[-1, 0].set_xlabel("Opinion $x$")
    fig.suptitle("Terminal opinion distributions: new baselines vs shared initial condition "
                 "(seed 0, selected configs)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_kde_models.{ext}", dpi=180)
    plt.close(fig)
    print("kde fig saved")


def specificity_fig():
    chk = pd.read_csv(OUT / "signature_checklist.csv")
    vt = pd.read_csv(OUT / "vtff_reference_rows.csv")
    models = ["FJ", "Baumann", "Sasahara"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.35
    xs = np.arange(len(models) + 1)
    g16, g15 = [], []
    for m in models:
        r16 = chk[(chk.model == m) & (chk.dataset == "reddit2016")].iloc[0]
        r15 = chk[(chk.model == m) & (chk.dataset == "reddit2015")].iloc[0]
        g16.append(max(r16.gl_meso_mean if r16.gl_meso_valid else 1.0, 1e-2))
        g15.append(max(r15.gl_meso_mean if r15.gl_meso_valid else 1.0, 1e-2))
    g16.append(vt[vt.dataset == "reddit2016"].gl_ratio_meso.iloc[0])
    g15.append(vt[vt.dataset == "reddit2015"].gl_ratio_components.iloc[0])
    ax.bar(xs - width / 2, g16, width, label="Reddit 2016 (election)", color="#d62728")
    ax.bar(xs + width / 2, g15, width, label="Reddit 2015 (control)", color="#7f7f7f")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xticks(xs, models + ["VTFF"])
    ax.set_yscale("log")
    ax.set_ylabel("terminal $G/L$ (meso), log scale")
    ax.set_title("Specificity: polarization signature on 2016 vs 2015 control\n"
                 "(degenerate ratios shown as 1; VTFF 2015 value is component-level)")
    ax.legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_specificity.{ext}", dpi=180)
    plt.close(fig)
    print("specificity fig saved")


if __name__ == "__main__":
    kde_fig()
    specificity_fig()
