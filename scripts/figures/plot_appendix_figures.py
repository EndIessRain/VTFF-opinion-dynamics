# -*- coding: utf-8 -*-
"""
plot_appendix_figures.py  –  Nature Communications quality
==========================================================
Generate Appendix **Fig D** (scaling law + α heatmap) and
**Fig E** (robustness bar charts) for the VTFF manuscript.

Style is matched to the existing paper figures (Fig 1–5):
  • White background, top/right spines removed
  • Bold **(A)** / **(B)** panel labels
  • VTFF red (#E74C3C), fit line black, scatter grey
  • Viridis for heatmaps with cell annotations
  • Mean ± SEM error bars

Outputs PDF + PNG (300 dpi) to:  outputs/figures/
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT
MATRIX_DIR = BASE_DIR / "results" / "matrix"
if not MATRIX_DIR.exists():
    MATRIX_DIR = BASE_DIR / "outputs" / "matrix"
ALPHA_CSV = BASE_DIR / "results" / "summary" / "alpha_sensitivity.csv"
if not ALPHA_CSV.exists():
    ALPHA_CSV = BASE_DIR / "outputs" / "alpha_sensitivity.csv"
OUT_DIR = BASE_DIR / "outputs" / "figures"

# ---------------------------------------------------------------------------
# Global RC (matches existing paper figures)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    # ---- font ----
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":  "stix",
    "font.size":         11,
    "axes.labelsize":    13,
    "axes.titlesize":    13,
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "legend.fontsize":   10,
    # ---- layout ----
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "axes.grid":         False,
    "legend.frameon":    False,
    # ---- output ----
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.05,
})

# Paper palette  (consistent with Fig 1-5)
C_VTFF   = "#E74C3C"
C_BLUE   = "#3498DB"
C_GREEN  = "#2ECC71"
C_PURPLE = "#9B59B6"
C_ORANGE = "#F39C12"
C_BLACK  = "#222222"
C_GREY   = "#888888"

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _despine(ax, right=True, top=True):
    """Remove top and right spines (NC convention)."""
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)


def _panel_label(ax, label, x=-0.08, y=1.06, fontsize=15):
    """Add bold panel label like **(A)** in upper-left corner."""
    ax.text(x, y, f"({label})", transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left")


def _collect_final_gl(folder: Path) -> np.ndarray:
    """Return array of terminal G/L ratios from all seed CSVs in *folder*."""
    if not folder.exists():
        return np.array([], dtype=float)
    ratios = []
    for csv in sorted(folder.glob("seed*.csv")):
        try:
            df = pd.read_csv(csv)
            if df.empty:
                continue
            row = df.iloc[-1]
            gv = float(row["global_variance"])
            lv = max(float(row["local_variance"]), 1e-12)
            r = gv / lv
            if np.isfinite(r):
                ratios.append(r)
        except Exception:
            continue
    return np.array(ratios, dtype=float)


# ===================================================================
# ===================================================================

def _load_t0_data(
    csv_path: Path = None,
    sigma_th: float = 0.06,
    lambda_tanh: float = 5.0,
) -> pd.DataFrame:
    """
    Load pre-computed raw t₀(γ, seed) data from alpha_scaling_raw_t0.csv.
    Falls back to alpha_sensitivity_raw.csv if available.
    """
    if csv_path is None:
        csv_path = BASE_DIR / "results" / "summary" / "alpha_scaling_raw_t0.csv"
        if not csv_path.exists():
            csv_path = BASE_DIR / "outputs" / "alpha_scaling_raw_t0.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw t₀ data not found at {csv_path}.\n"
            "Please run run_alpha_sensitivity.py first."
        )

    df = pd.read_csv(csv_path)

    # Filter to the requested (sigma_th, lambda) if columns exist
    if {"sigma_th", "lambda"}.issubset(df.columns):
        df = df[
            (np.isclose(df["sigma_th"], sigma_th))
            & (np.isclose(df["lambda"], lambda_tanh))
        ].copy()

    print(f"[Fig D] Loaded {len(df)} records from {csv_path.name} "
          f"(σ²_th={sigma_th}, λ={lambda_tanh})")
    return df[["gamma", "seed", "t0"]].copy()


def plot_fig_d(sigma_th: float = 0.06, lambda_tanh: float = 5.0) -> None:
    """
    Fig D: Scaling law  t₀ vs γ  scatter + power-law fit (Matches Fig 4 style).
    Sensitivity heatmap removed per analytical derivation.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- data ----------
    raw = _load_t0_data(sigma_th=sigma_th, lambda_tanh=lambda_tanh)
    valid = raw[np.isfinite(raw["t0"]) & (raw["t0"] > 0)].copy()
    mean_df = valid.groupby("gamma", as_index=False)["t0"].agg(
        mean="mean", sem="sem"
    )

    # fit
    x_log = np.log(mean_df["gamma"].values)
    y_log = np.log(mean_df["mean"].values)
    reg = stats.linregress(x_log, y_log)
    alpha = -reg.slope
    r2 = reg.rvalue ** 2
    A_coeff = np.exp(reg.intercept)

    # ---------- figure ----------
    fig, ax_a = plt.subplots(figsize=(6.5, 5.0))

    # ---- Panel: scaling plot (linear-scale, matching Fig 4A style) ----
    # individual seeds: small grey dots
    ax_a.scatter(
        valid["gamma"], valid["t0"],
        s=14, alpha=0.35, color=C_GREY, edgecolors="none",
        zorder=2, rasterized=True,
    )
    ax_a.errorbar(
        mean_df["gamma"], mean_df["mean"], yerr=mean_df["sem"],
        fmt="o", color=C_VTFF, markersize=5.5, markeredgecolor="white",
        markeredgewidth=0.6, capsize=3, capthick=1.0,
        elinewidth=1.0, ecolor=C_VTFF, zorder=4,
        label="Simulation (mean ± SEM)",
    )
    # fit line (black, matching Fig 4A)
    x_fit = np.linspace(mean_df["gamma"].min(), mean_df["gamma"].max(), 300)
    y_fit = A_coeff * x_fit ** (-alpha)
    ax_a.plot(
        x_fit, y_fit, "-", color=C_BLACK, linewidth=1.8, zorder=3,
        label=rf"Fit: $t_0 = {A_coeff:.2f}\cdot\gamma^{{-{alpha:.3f}}}$",
    )

    ax_a.set_xlabel(r"Intervention Intensity ($\gamma$)")
    ax_a.set_ylabel(r"Critical Fission Time ($t_0$)")
    ax_a.legend(loc="upper right", fontsize=9)

    ax_a.text(
        0.97, 0.55,
        rf"$(R^2={r2:.4f})$",
        transform=ax_a.transAxes, ha="right", va="top",
        fontsize=11, style="italic",
    )

    _despine(ax_a)

    # ---- save ----
    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig_D_Scaling.pdf")
    fig.savefig(OUT_DIR / "Fig_D_Scaling.png", dpi=300)
    plt.close(fig)
    print(f"[Fig D] Saved → {OUT_DIR / 'Fig_D_Scaling.pdf'}")


# ===================================================================
# ===================================================================

def plot_fig_e() -> None:
    """
    Fig E: two panels.
      (A)  Initial-condition robustness (3 distributions)
      (B)  Split-method robustness (k-means vs median, two datasets)
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # ===================== Panel A: init conditions =====================
    init_configs = {
        "Gaussian\n(default)": MATRIX_DIR / "synthetic_hk_VTFF_initdefault",
        "Uniform":             MATRIX_DIR / "synthetic_hk_VTFF_inituniform",
        "Bimodal\n(Beta)":     MATRIX_DIR / "synthetic_hk_VTFF_initbimodal",
    }
    init_names = list(init_configs.keys())
    init_data = [_collect_final_gl(p) for p in init_configs.values()]
    init_means = [np.mean(d) if len(d) else 0 for d in init_data]
    init_sems  = [np.std(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
                  for d in init_data]

    bar_colors_a = ["#A8D8EA", "#6CB4D9", "#3B8EBF"]

    x_a = np.arange(len(init_names))
    bars_a = ax_a.bar(
        x_a, init_means, yerr=init_sems,
        width=0.55, capsize=4, color=bar_colors_a,
        edgecolor="white", linewidth=0.8, zorder=3,
        error_kw=dict(lw=1.2, capthick=1.0, color=C_BLACK),
    )
    # value labels on top
    for bar, m in zip(bars_a, init_means):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5,
            f"{m:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
    # G/L = 1 reference line
    ax_a.axhline(1.0, color=C_GREY, ls="--", lw=0.8, alpha=0.6, zorder=1)
    ax_a.text(len(init_names) - 0.5, 1.5, "$G/L = 1$", fontsize=8,
              color=C_GREY, ha="right")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(init_names, fontsize=10)
    ax_a.set_ylabel("Terminal $G/L$ Ratio")
    ax_a.set_title("Initial Distribution Robustness", fontweight="bold", pad=10)
    _despine(ax_a)
    _panel_label(ax_a, "A")

    # ===================== Panel B: split method =====================
    datasets_b = ["Reddit 2016", "Synthetic HK"]
    km_folders = [MATRIX_DIR / "reddit2016_VTFF",     MATRIX_DIR / "synthetic_hk_VTFF"]
    md_folders = [MATRIX_DIR / "reddit2016_VTFF_median", MATRIX_DIR / "synthetic_hk_VTFF_median"]

    km_data = [_collect_final_gl(f) for f in km_folders]
    md_data = [_collect_final_gl(f) for f in md_folders]

    km_means = [np.mean(d) if len(d) else 0 for d in km_data]
    km_sems  = [np.std(d, ddof=1)/np.sqrt(len(d)) if len(d)>1 else 0 for d in km_data]
    md_means = [np.mean(d) if len(d) else 0 for d in md_data]
    md_sems  = [np.std(d, ddof=1)/np.sqrt(len(d)) if len(d)>1 else 0 for d in md_data]

    x_b = np.arange(len(datasets_b))
    w = 0.32

    bars_km = ax_b.bar(
        x_b - w/2, km_means, width=w, yerr=km_sems,
        capsize=4, color=C_VTFF, alpha=0.85, edgecolor="white",
        linewidth=0.8, label="$k$-means", zorder=3,
        error_kw=dict(lw=1.2, capthick=1.0, color=C_BLACK),
    )
    bars_md = ax_b.bar(
        x_b + w/2, md_means, width=w, yerr=md_sems,
        capsize=4, color=C_BLUE, alpha=0.85, edgecolor="white",
        linewidth=0.8, label="Median", zorder=3,
        error_kw=dict(lw=1.2, capthick=1.0, color=C_BLACK),
    )

    # value labels
    for bars, means in [(bars_km, km_means), (bars_md, md_means)]:
        for bar, m in zip(bars, means):
            offset = max(means) * 0.03 + 0.5
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                f"{m:.1f}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold",
            )

    ax_b.axhline(1.0, color=C_GREY, ls="--", lw=0.8, alpha=0.6, zorder=1)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(datasets_b, fontsize=10)
    ax_b.set_ylabel("Terminal $G/L$ Ratio")
    ax_b.set_title("Split Method Robustness", fontweight="bold", pad=10)
    ax_b.legend(loc="upper left", fontsize=10)
    _despine(ax_b)
    _panel_label(ax_b, "B")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "Fig_E_Robustness.pdf")
    fig.savefig(OUT_DIR / "Fig_E_Robustness.png", dpi=300)
    plt.close(fig)
    print(f"[Fig E] Saved → {OUT_DIR / 'Fig_E_Robustness.pdf'}")


# ===================================================================
#  MAIN
# ===================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VTFF Appendix Figures (NC quality)")
    parser.add_argument("--skip-d", action="store_true", help="Skip Fig D")
    parser.add_argument("--skip-e", action="store_true", help="Skip Fig E")
    parser.add_argument("--sigma", type=float, default=0.06)
    parser.add_argument("--lam",   type=float, default=5.0)
    args = parser.parse_args()

    if not args.skip_d:
        plot_fig_d(sigma_th=args.sigma, lambda_tanh=args.lam)
    if not args.skip_e:
        plot_fig_e()
    print("[Done] All appendix figures generated.")
