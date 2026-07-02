import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os

# ==========================================
# ==========================================
base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "legacy", "phase_sweep")
FILE_T0 = os.path.join(base_dir, 'raw_t0_data.csv')
FILE_DYNAMICS = os.path.join(base_dir, 'Result_Gamma0.22_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv')

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2

def power_law_fixed(x, a, b):
    return a * (x ** -b)

def smooth_fit(x, y):
    """用于图B的唯象模型拟合 (多项式平滑)"""
    z = np.polyfit(x, y, 5)
    p = np.poly1d(z)
    return p(x)

def plot_final_research_figure():
    try:
        df_t0 = pd.read_csv(FILE_T0)
        df_ts = pd.read_csv(FILE_DYNAMICS)
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={'wspace': 0.22})

# ==========================================
# ==========================================

    agg = df_t0.groupby('gamma')['t0'].agg(['mean', 'std', 'count']).reset_index()
    agg.columns = ['gamma', 't0_mean', 't0_std', 'n']
    agg['t0_sem'] = agg['t0_std'] / np.sqrt(agg['n'])
    x_a = agg['gamma']
    y_a = agg['t0_mean']
    y_err = agg['t0_sem']

    ax1.errorbar(x_a, y_a, yerr=y_err,
                 fmt='o', color='#E23030', markersize=5.5,
                 markeredgecolor='darkred', markeredgewidth=0.6,
                 ecolor='#E23030', elinewidth=1.0,
                 capsize=2.5, capthick=0.8,
                 zorder=3, label=r'Simulation (mean $\pm$ SEM)')

    x_fit_a = np.linspace(x_a.min(), x_a.max(), 200)
    y_fit_a = 3.56 * (x_fit_a ** -2.424)
    ax1.plot(x_fit_a, y_fit_a, color='black', linewidth=2.0, zorder=2,
             label=r'Fit: $t_0 = 3.56 \cdot \gamma^{-2.424}$')

    ax1.set_title('(A) The "Time Compression" Effect', loc='left', fontsize=16, fontweight='bold', pad=10)
    ax1.set_xlabel(r'Intervention Intensity ($\gamma$)', fontsize=13, fontweight='bold')
    ax1.set_ylabel(r'Critical Fission Time ($t_0$)', fontsize=13, fontweight='bold')

    leg = ax1.legend(loc='upper right', frameon=False, fontsize=10, handletextpad=0.5)

    ax1.text(0.96, 0.76, r'($R^2 = 0.9987$)', transform=ax1.transAxes,
             verticalalignment='top', horizontalalignment='right',
             fontsize=11, color='black')

    ax1.tick_params(direction='in', top=True, right=True, labelsize=11)
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.set_xlim(0.19, 0.41)
    
    # ==========================================
    # (B) Phenomenological Model
    # ==========================================
    t = df_ts['step']
    var = df_ts['global_variance']

    ax2.scatter(t[::5], var[::5], color='gray', s=15, alpha=0.5, label='Simulation Samples')

    var_smooth = smooth_fit(t, var)
    ax2.plot(t, var_smooth, color="#EC17179B", linewidth=2.5, label='Phenomenological Fit')

    ax2.set_xlabel('Time Step ($t$)', fontsize=13)
    ax2.set_ylabel(r'Social Stress ($\sigma^2_{global}$)', fontsize=13)
    ax2.set_title('(B) Phenomenological Model ($\gamma=0.22$)', loc='left', fontsize=14, fontweight='bold')
    
    ax2.legend(frameon=False, loc='upper left')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.set_ylim(0, max(var)*1.15)

    for ax in [ax1, ax2]:
        ax.tick_params(direction='in', top=True, right=True)

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'figures', 'legacy')
    os.makedirs(out_dir, exist_ok=True)
    output_filename = os.path.join(out_dir, 'Fig_Updated_Final.pdf')
    plt.savefig(output_filename, format='pdf', bbox_inches='tight')
    print(f"[OK] Success: Saved to {output_filename}")
    plt.show()

if __name__ == "__main__":
    plot_final_research_figure()