# -*- coding: utf-8 -*-
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
import sys
sys.stdout.reconfigure(encoding='utf-8')

"""
generate_SI_fitting_curves.py
-----------------------------
Generate SI Figure: Phenomenological fitting of V(t) for each gamma value.

Reads the CSV time-series data from the "裂变情况下用于拟合曲线" directory,
fits V(t) = A*exp(-λ_d*t) + K/(1+exp(-r*(t-t0))) + C for each gamma,
and produces a multi-panel figure.

Output: SIFig_Fitting_Curves.pdf / .png
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# =============================================
# 1. Style Configuration (Publication Quality)
# =============================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.size'] = 4
plt.rcParams['ytick.major.size'] = 4

# Color palette for gamma values
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

# =============================================
# 2. Define Fitting Model
# =============================================
def variance_model(t, A, lambda_d, K, r, t0, C):
    """
    V(t) = A * exp(-lambda_d * t) + K / (1 + exp(-r * (t - t0))) + C
    
    Term 1: Deffuant consensus decay
    Term 2: Backfire-induced polarization (sigmoid)
    Term 3: Baseline offset
    """
    return A * np.exp(-lambda_d * t) + K / (1.0 + np.exp(-r * (t - t0))) + C

# =============================================
# 3. Load Data
# =============================================
data_dir = os.path.join(os.path.dirname(__file__), '裂变情况下用于拟合曲线')
csv_files = sorted(glob.glob(os.path.join(data_dir, 'Result_Gamma*.csv')))

if not csv_files:
    print("ERROR: No CSV files found in:", data_dir)
    exit(1)

print(f"Found {len(csv_files)} CSV files:")
for f in csv_files:
    print(f"  {os.path.basename(f)}")

# =============================================
# 4. Fit and Plot
# =============================================
n_files = len(csv_files)
n_cols = min(3, n_files)
n_rows = (n_files + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows),
                         squeeze=False)

fit_results = []

for idx, csv_path in enumerate(csv_files):
    row, col = divmod(idx, n_cols)
    ax = axes[row][col]
    
    # Extract gamma from filename
    basename = os.path.basename(csv_path)
    gamma_str = basename.split('Gamma')[1].split('_')[0]
    gamma_val = float(gamma_str)
    
    # Load data - only need step and global_variance columns
    print(f"\nProcessing gamma={gamma_val}...")
    df = pd.read_csv(csv_path, usecols=['step', 'global_variance'])
    
    t_data = df['step'].values.astype(float)
    v_data = df['global_variance'].values.astype(float)
    
    # Initial guess for parameters
    # A ~ initial variance, lambda_d ~ 0.02, K ~ max variance, r ~ 0.05, t0 ~ midpoint, C ~ 0
    v_max = v_data.max()
    v_min = v_data.min()
    t_mid = t_data[np.argmax(np.gradient(v_data))]  # rough inflection point
    
    p0 = [v_min, 0.02, v_max - v_min, 0.05, t_mid, 0.0]
    bounds = ([0, 0, 0, 0.001, 0, -0.1],
              [1, 1, 1, 1.0, 500, 0.5])
    
    try:
        popt, pcov = curve_fit(variance_model, t_data, v_data, p0=p0, 
                               bounds=bounds, maxfev=10000)
        perr = np.sqrt(np.diag(pcov))
        
        A_fit, lam_fit, K_fit, r_fit, t0_fit, C_fit = popt
        
        v_pred = variance_model(t_data, *popt)
        ss_res = np.sum((v_data - v_pred) ** 2)
        ss_tot = np.sum((v_data - np.mean(v_data)) ** 2)
        r_squared = 1 - ss_res / ss_tot
        
        fit_results.append({
            'gamma': gamma_val,
            'A': A_fit, 'lambda_d': lam_fit, 'K': K_fit,
            'r': r_fit, 't0': t0_fit, 'C': C_fit,
            'R2': r_squared
        })
        
        print(f"  t0 = {t0_fit:.1f}, K = {K_fit:.4f}, R² = {r_squared:.4f}")
        
        # Plot
        t_smooth = np.linspace(0, t_data.max(), 500)
        v_smooth = variance_model(t_smooth, *popt)
        
        ax.scatter(t_data[::2], v_data[::2], s=8, alpha=0.4, color='gray',
                   label='Simulation', zorder=1)
        ax.plot(t_smooth, v_smooth, '-', color=COLORS[idx % len(COLORS)],
                linewidth=2.0, label='Fit', zorder=2)
        ax.axvline(t0_fit, color='black', linestyle=':', linewidth=1.0,
                   alpha=0.7, label=f'$t_0={t0_fit:.0f}$')
        
        # Annotation
        eq_text = f'$R^2 = {r_squared:.4f}$\n$t_0 = {t0_fit:.1f}$'
        ax.text(0.95, 0.05, eq_text, transform=ax.transAxes, fontsize=9,
                ha='right', va='bottom',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        
    except Exception as e:
        print(f"  Fitting FAILED: {e}")
        ax.scatter(t_data[::2], v_data[::2], s=8, alpha=0.4, color='gray')
        ax.text(0.5, 0.5, 'Fit Failed', transform=ax.transAxes,
                ha='center', fontsize=12, color='red')
    
    ax.set_xlabel('Time Step ($t$)', fontsize=11)
    ax.set_ylabel(r'Global Variance $\sigma^2_{global}$', fontsize=11)
    ax.set_title(f'$\\gamma = {gamma_val}$', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='upper left', frameon=False)
    ax.set_xlim(0, 500)
    ax.grid(True, linestyle='--', alpha=0.2)

# Hide unused subplots
for idx in range(n_files, n_rows * n_cols):
    row, col = divmod(idx, n_cols)
    axes[row][col].set_visible(False)

fig.suptitle('Phenomenological Fitting of Variance Evolution\n'
             r'$V(t) = A\,e^{-\lambda_d t} + K\,/\,(1+e^{-r(t-t_0)}) + C$',
             fontsize=14, fontweight='bold', y=1.02)

plt.tight_layout()

# Save
output_dir = os.path.dirname(__file__)
fig_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", "figures", "legacy")

for out_dir in [output_dir, fig_dir]:
    plt.savefig(os.path.join(out_dir, 'SIFig_Fitting_Curves.pdf'),
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(out_dir, 'SIFig_Fitting_Curves.png'),
                dpi=300, bbox_inches='tight')

print("\n=== Fitting Results Summary ===")
for r in fit_results:
    print(f"  gamma={r['gamma']:.2f}: t0={r['t0']:.1f}, K={r['K']:.4f}, R2={r['R2']:.4f}")

print(f"\nFigure saved to {fig_dir}")
plt.show()
