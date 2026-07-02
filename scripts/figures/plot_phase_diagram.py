# -*- coding: utf-8 -*-
"""
plot_phase_diagram.py
---------------------
Generate the fission stability phase diagram heatmap (SIFig_PhaseDiagram.pdf)
for the VTFF paper appendix.

Style: viridis-style colormap (dark-to-bright, matching Fig.1 right panels),
with red dashed fitted boundary line overlay.
Date: 2026-04-11
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.interpolate import griddata
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT
SUMMARY_CSV = BASE_DIR / "results" / "matrix" / "phase_diagram" / "phase_diagram_summary.csv"
if not SUMMARY_CSV.exists():
    SUMMARY_CSV = BASE_DIR / "results" / "summary" / "phase_diagram_summary.csv"
if not SUMMARY_CSV.exists():
    SUMMARY_CSV = BASE_DIR / "outputs" / "matrix" / "phase_diagram" / "phase_diagram_summary.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Fitted boundary: gamma_50(k) = 0.141 + 0.006 * <k>
# equivalently gamma_50(m) = 0.141 + 0.011 * m
BOUNDARY_INTERCEPT = 0.141
BOUNDARY_SLOPE = 0.006  # per unit <k>

# ============================================================
# Load and prepare data
# ============================================================

df = pd.read_csv(SUMMARY_CSV)

# Compute <k> = 2*m (approximate for Holme-Kim)
if "avg_degree" in df.columns:
    df["k_avg"] = df["avg_degree"]
else:
    df["k_avg"] = 2 * df["m"]

# Use only the distinct (m, gamma) rows with fission_rate
df_plot = df[["m", "gamma", "k_avg", "fission_rate"]].dropna(subset=["fission_rate"])

print(f"Loaded {len(df_plot)} summary rows from {SUMMARY_CSV}")
print(f"m range: {sorted(df_plot['m'].unique())}")
print(f"gamma range: [{df_plot['gamma'].min():.3f}, {df_plot['gamma'].max():.3f}]")

# ============================================================
# Create interpolated grid for smooth heatmap
# ============================================================

# Grid for interpolation
gamma_grid = np.linspace(df_plot["gamma"].min(), df_plot["gamma"].max(), 300)
k_grid = np.linspace(df_plot["k_avg"].min(), df_plot["k_avg"].max(), 200)
GAMMA, K = np.meshgrid(gamma_grid, k_grid)

# Interpolate fission_rate onto grid
points = df_plot[["gamma", "k_avg"]].values
values = df_plot["fission_rate"].values
Z = griddata(points, values, (GAMMA, K), method="linear", fill_value=np.nan)

# Clip to [0, 1]
Z = np.clip(Z, 0.0, 1.0)

# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)

# Heatmap
im = ax.pcolormesh(
    GAMMA, K, Z,
    cmap="viridis",
    norm=Normalize(vmin=0, vmax=1),
    shading="nearest",
    rasterized=True,
)

# Colorbar
cbar = fig.colorbar(im, ax=ax, label="Fission Rate", pad=0.02, fraction=0.046)
cbar.ax.tick_params(labelsize=11)
cbar.set_label("Fission Rate", fontsize=13)

# Contour at fission_rate = 0.5 (white thin line for reference)
try:
    cs = ax.contour(GAMMA, K, Z, levels=[0.5], colors="white", linewidths=1.0, linestyles="--", alpha=0.6)
except Exception:
    pass

# Fitted boundary: gamma_50(<k>) = 0.141 + 0.006 * <k>
# Plot as red dashed line
k_fit = np.linspace(3, 34, 100)
gamma_fit = BOUNDARY_INTERCEPT + BOUNDARY_SLOPE * k_fit
# Only plot within the gamma range of our data
mask = (gamma_fit >= df_plot["gamma"].min()) & (gamma_fit <= df_plot["gamma"].max())
ax.plot(
    gamma_fit[mask], k_fit[mask],
    color="#FF3333", linewidth=2.5, linestyle="--",
    label=r"$\gamma_{50} = 0.141 + 0.006\,\langle k \rangle$",
    zorder=10,
)

# Scatter the actual data points (small dots)
unique_mk = df_plot.drop_duplicates(subset=["m", "gamma"])
ax.scatter(
    unique_mk["gamma"], unique_mk["k_avg"],
    c="none", edgecolors="white", s=8, linewidths=0.3, alpha=0.3, zorder=5,
)

# Labels and styling
ax.set_xlabel(r"Intervention Intensity $\gamma$", fontsize=14, labelpad=8)
ax.set_ylabel(r"Average Degree $\langle k \rangle$", fontsize=14, labelpad=8)
ax.set_title("Fission Stability Phase Diagram", fontsize=15, fontweight="bold", pad=12)
ax.tick_params(axis="both", labelsize=12)

# Legend
ax.legend(
    loc="lower right", fontsize=11, framealpha=0.85,
    edgecolor="gray", fancybox=True,
)

# Axis limits
ax.set_xlim(df_plot["gamma"].min(), df_plot["gamma"].max())
ax.set_ylim(df_plot["k_avg"].min() - 0.5, df_plot["k_avg"].max() + 0.5)

plt.tight_layout()

# Save
pdf_path = OUTPUT_DIR / "SIFig_PhaseDiagram.pdf"
png_path = OUTPUT_DIR / "SIFig_PhaseDiagram.png"
fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
fig.savefig(png_path, bbox_inches="tight", dpi=300)
print(f"\nSaved: {pdf_path}")
print(f"Saved: {png_path}")

plt.show()
