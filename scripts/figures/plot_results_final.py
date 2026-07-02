"""
Figure Generation Script for Paper Results
Generates Figure 1 (Opinion KDE evolution) and Figure 2 (G/L Variance)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# =========================================
# USER-ADJUSTABLE PARAMETERS
# =========================================
TIME_POINTS = [0, 250, 500]  # 可以改为 [0, 100, 250] 等
FINAL_STEP = 500             # 终态时间步（用于G/L计算）

# TIME_POINTS = [0, 125, 250]
# FINAL_STEP = 250

# =========================================
# CONFIGURATION
# =========================================
REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT
DATA_DIR = BASE_DIR / "results" / "matrix"
if not DATA_DIR.exists():
    DATA_DIR = BASE_DIR / "outputs" / "matrix"
OUTPUT_DIR = BASE_DIR / "outputs" / "figures"
ALT_OUTPUT_DIR = BASE_DIR / "outputs" / "figures"

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ['reddit2016', 'reddit2015', 'synthetic_hk']
DATASETS_GL = ['reddit2016', 'reddit2015', 'synthetic_hk', 'covid']
MODELS = ['VTFF', 'DW', 'HK', 'HN', 'KB']
N_SEEDS = 20

# Color scheme (Nature Communications style)
MODEL_COLORS = {
    'VTFF': '#E74C3C',  # Red (protagonist)
    'DW':   '#3498DB',  # Blue
    'HK':   '#2ECC71',  # Green
    'HN':   '#9B59B6',  # Purple
    'KB':   '#F39C12',  # Orange
}

# Dataset color intensities for grouped bar chart
# Nature-like, colorblind-friendly dataset colors (Okabe-Ito style)
# Same 4 colors repeat under each model to improve readability with 4 datasets.
DATASET_COLORS = {
    'reddit2016': '#0072B2',    # Blue
    'reddit2015': '#E69F00',    # Orange
    'synthetic_hk': '#009E73',  # Bluish green
    'covid': '#CC79A7',         # Reddish purple / orchid
}

DATASET_LABELS = {
    'reddit2016': 'Reddit 2016',
    'reddit2015': 'Reddit 2015',
    'synthetic_hk': 'Synthetic HK',
    'covid': 'COVID',
}

# Global plot style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.linewidth': 1.0,
    'axes.grid': False,
    'legend.frameon': False,
    'legend.fancybox': False,
})


def load_csv_safe(filepath):
    """Load CSV with proper handling of the opinions column format"""
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def parse_opinions(opinions_str):
    """
    Parse opinions string (semicolon-separated) to float array
    CSV中 opinions 每10步记录一次，用分号分隔
    """
    if pd.isna(opinions_str) or opinions_str == "" or str(opinions_str).strip() == "":
        return None
    
    try:
        # Opinions are semicolon-separated
        opinions_str = str(opinions_str).strip().strip('"')
        if not opinions_str:
            return None
        parts = opinions_str.split(';')
        opinions = [float(x) for x in parts if x.strip()]
        if len(opinions) == 0:
            return None
        return np.array(opinions)
    except Exception as e:
        return None


def get_opinions_at_step(dataset, model, target_step, seed=None):
    """
    Get all opinions at a specific step across all seeds
    注意：opinions 每10步记录一次，所以需要找最近的记录点
    """
    folder = DATA_DIR / f"{dataset}_{model}"
    if not folder.exists():
        return None
    
    all_opinions = []

    seed_list = [seed] if seed is not None else list(range(N_SEEDS))

    for seed_id in seed_list:
        csv_path = folder / f"seed{seed_id}.csv"
        if not csv_path.exists():
            continue
        
        df = load_csv_safe(csv_path)
        if df is None:
            continue
        
        actual_step = (target_step // 10) * 10
        
        row = df[df['step'] == actual_step]
        if len(row) == 0:
            continue
        
        opinions = parse_opinions(row.iloc[0]['opinions'])
        if opinions is not None:
            all_opinions.extend(opinions)
    
    if len(all_opinions) == 0:
        return None
    
    return np.array(all_opinions)


def get_variance_timeseries(dataset, model):
    """Get mean variance time series across all seeds"""
    folder = DATA_DIR / f"{dataset}_{model}"
    if not folder.exists():
        return None, None, None
    
    global_vars_all = []
    local_vars_all = []
    
    for seed in range(N_SEEDS):
        csv_path = folder / f"seed{seed}.csv"
        if not csv_path.exists():
            continue
        
        df = load_csv_safe(csv_path)
        if df is None:
            continue
        
        global_vars_all.append(df['global_variance'].values)
        local_vars_all.append(df['local_variance'].values)
    
    if len(global_vars_all) == 0:
        return None, None, None
    
    # Average across seeds
    steps = np.arange(len(global_vars_all[0]))
    global_mean = np.mean(global_vars_all, axis=0)
    local_mean = np.mean(local_vars_all, axis=0)
    
    return steps, global_mean, local_mean


def get_final_gl_ratio(dataset, model, final_step=None):
    """Get G/L ratio at final step for all seeds.

    Returns:
        mean_ratio, std_ratio, unstable_all

    Stability rule (seed-level):
    1) Underflow regime: both variances are extremely tiny (< 1e-8)
    2) Denominator-collapse regime: local variance is tiny (< 1e-8)
       but global variance is still substantial (>= 1e-4)

    If unstable seeds occupy >=10% of available seeds for a dataset-model pair,
    mark this pair as unstable (dagger, zero-height bar).
    """
    if final_step is None:
        final_step = FINAL_STEP
    
    folder = DATA_DIR / f"{dataset}_{model}"
    if not folder.exists():
        return np.nan, np.nan, False
    
    gl_ratios = []
    unstable_count = 0
    valid_count = 0
    
    for seed in range(N_SEEDS):
        csv_path = folder / f"seed{seed}.csv"
        if not csv_path.exists():
            continue
        
        df = load_csv_safe(csv_path)
        if df is None:
            continue
        
        row = df[df['step'] == final_step]
        if len(row) == 0:
            row = df.iloc[[-1]]  # Last row as fallback
        
        row = row.iloc[0]
        gv = float(row['global_variance'])
        lv_raw = float(row['local_variance'])

        valid_count += 1

        # Numerically unstable regimes for ratio statistics.
        underflow_unstable = (gv < 1e-8 and lv_raw < 1e-8)
        denom_collapse_unstable = (lv_raw < 1e-8 and gv >= 1e-4)
        if underflow_unstable or denom_collapse_unstable:
            unstable_count += 1
            continue

        lv = max(lv_raw, 1e-6)  # Avoid div by zero
        
        gl_ratios.append(gv / lv)
    
    if valid_count == 0:
        return np.nan, np.nan, False

    # If instability is common, mark this dataset-model pair as unstable.
    unstable_fraction = unstable_count / max(valid_count, 1)
    if unstable_count > 0 and unstable_fraction >= 0.10:
        return 0.0, 0.0, True

    if len(gl_ratios) == 0:
        return np.nan, np.nan, False
    
    return np.mean(gl_ratios), np.std(gl_ratios), False


def get_first_fission_time(dataset, model):
    """Get mean first fission time"""
    folder = DATA_DIR / f"{dataset}_{model}"
    if not folder.exists():
        return np.nan
    
    t0_values = []
    
    for seed in range(N_SEEDS):
        csv_path = folder / f"seed{seed}.csv"
        if not csv_path.exists():
            continue
        
        df = load_csv_safe(csv_path)
        if df is None:
            continue
        
        fission_rows = df[df['n_communities'] > 1]
        if len(fission_rows) > 0:
            t0_values.append(fission_rows.iloc[0]['step'])
    
    if len(t0_values) == 0:
        return np.nan
    
    return np.mean(t0_values)


def plot_figure1_opinion_kde():
    """
    Figure 1: Opinion Distribution Evolution
    NEW LAYOUT:
    - Row 0: One large shared panel for t=0 (initial condition, same for all models)
    - Row 1-2: 5 columns × 2 rows for t=250, t=500 (each model separately)
    
    This solves the KB "flat line" problem by giving each model its own y-scale
    while showing the common initial condition clearly.
    """
    print("\n" + "="*60)
    print("Generating Figure 1: Opinion KDE Evolution")
    print("="*60)
    
    # Check if opinions data exists
    test_opinions = get_opinions_at_step('reddit2016', 'VTFF', 0)
    if test_opinions is None:
        print("[WARNING] opinions data not recorded in CSV!")
        print("Skipping Figure 1 - opinions column is empty.")
        return False
    
    # Create figure with GridSpec for flexible layout
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(14, 9))
    
    # Layout: top row spans all columns (shared t=0), bottom 2 rows have 5 columns each
    gs = GridSpec(3, 5, figure=fig, height_ratios=[1.2, 1, 1], hspace=0.48, wspace=0.25)
    
    # ========================================
    # Top row: Shared t=0 panel
    # ========================================
    ax_top = fig.add_subplot(gs[0, :])  # Span all columns
    
    # Get t=0 opinions from seed0 only (per user request)
    opinions_t0 = get_opinions_at_step('reddit2016', 'VTFF', 0, seed=0)
    if opinions_t0 is not None:
        opinions_t0 = np.clip(opinions_t0, 0, 1)
        kde = gaussian_kde(opinions_t0, bw_method=0.03)
        x_grid = np.linspace(0, 1, 500)
        y_kde = kde(x_grid)
        
        # Use a neutral gray color for initial condition
        ax_top.fill_between(x_grid, y_kde, alpha=0.4, color='#555555')
        ax_top.plot(x_grid, y_kde, color='#333333', linewidth=2)
        
        # Add rug plot
        n_rug = min(500, len(opinions_t0))
        rug_indices = np.random.choice(len(opinions_t0), n_rug, replace=False)
        ax_top.plot(opinions_t0[rug_indices], np.zeros(n_rug) - 0.1, 
                   '|', color='#555555', alpha=0.3, markersize=4)
        
        ax_top.set_xlim(0, 1)
        ax_top.set_ylim(-0.2, np.max(y_kde) * 1.15)
        ax_top.set_xlabel('Opinion $x$', fontsize=12, labelpad=2)
        ax_top.set_ylabel('Density', fontsize=12)
        ax_top.set_title('$t = 0$ (Initial Condition, Shared by All Models)', 
                        fontweight='bold', fontsize=13)
        ax_top.spines['top'].set_visible(False)
        ax_top.spines['right'].set_visible(False)
        
        # No extra annotation in the top-right corner (kept intentionally minimal)
    
    # ========================================
    # Bottom rows: t=250 and t=500 for each model
    # ========================================
    time_points_bottom = [250, 500]
    
    # Collect KDE data and find y-max per model
    all_kde_data = {}
    y_max_per_model = {m: 0 for m in MODELS}
    
    for model in MODELS:
        for t in time_points_bottom:
            opinions = get_opinions_at_step('reddit2016', model, t)
            
            if opinions is not None and len(opinions) > 10:
                opinions = np.clip(opinions, 0, 1)
                std_op = np.std(opinions)
                
                # Use a stable bandwidth to avoid needle-like spikes and
                # preserve visibility for concentrated models (HK/KB/DW).
                bw = 0.025
                
                try:
                    kde = gaussian_kde(opinions, bw_method=bw)
                    x_grid = np.linspace(0, 1, 4000)
                    y_kde = kde(x_grid)
                    all_kde_data[(model, t)] = (x_grid, y_kde, opinions, std_op)
                    y_max_per_model[model] = max(y_max_per_model[model], np.max(y_kde))
                except:
                    all_kde_data[(model, t)] = None
            else:
                all_kde_data[(model, t)] = None
    
    print("  Y-axis max per model (t=250,500):")
    for m in MODELS:
        print(f"    {m}: {y_max_per_model[m]:.2f}")
    
    # Plot each model's t=250 and t=500
    for col_idx, model in enumerate(MODELS):
        y_max_col = y_max_per_model[model]
        if y_max_col == 0:
            y_max_col = 1  # Fallback
        
        for row_offset, t in enumerate(time_points_bottom):
            row_idx = row_offset + 1  # Rows 1 and 2 (0 is shared t=0)
            ax = fig.add_subplot(gs[row_idx, col_idx])
            
            data = all_kde_data.get((model, t))
            color = MODEL_COLORS[model]
            
            if data is not None:
                x_grid, y_kde, opinions, std_op = data
                
                ax.fill_between(x_grid, y_kde, alpha=0.35, color=color)
                ax.plot(x_grid, y_kde, color=color, linewidth=1.5)
                
                # Rug plot
                n_rug = min(300, len(opinions))
                rug_indices = np.random.choice(len(opinions), n_rug, replace=False)
                ax.plot(opinions[rug_indices], np.zeros(n_rug) - y_max_col*0.02, 
                       '|', color=color, alpha=0.4, markersize=4)
                
                # No sigma annotation (removed by request)
            else:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', 
                       transform=ax.transAxes, fontsize=9, color='gray')
            
            ax.set_xlim(0, 1)
            ax.set_ylim(-y_max_col*0.05, y_max_col * 1.15)
            
            # Labels
            if row_idx == 2:  # Bottom row
                ax.set_xlabel('Opinion $x$')
            else:
                ax.set_xticklabels([])
            
            if col_idx == 0:  # Left column
                ax.set_ylabel(f'$t={t}$\nDensity', fontsize=11)
            
            # Model title on first data row (row_idx=1)
            if row_idx == 1:
                ax.set_title(model, fontweight='bold', fontsize=13, color=color, pad=1)
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
    
    # Save
    fig.savefig(OUTPUT_DIR / 'Fig_Opinion_KDE.pdf', bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'Fig_Opinion_KDE.png', bbox_inches='tight', dpi=300)
    print(f"[OK] Saved: {OUTPUT_DIR / 'Fig_Opinion_KDE.pdf'}")
    print(f"[OK] Saved: {OUTPUT_DIR / 'Fig_Opinion_KDE.png'}")
    
    plt.close(fig)
    return True


def plot_figure2_gl_variance():
    """
    Figure 2: Variance Evolution + G/L Bar Chart
    Left panel (2A): Variance time series for Reddit 2016
    Right panel (2B): G/L ratio grouped bar chart (4 datasets × 5 models)
    
    Key fix: t₀ marker now shows range [min, max] instead of single point,
    and legend moved to avoid being covered by VTFF curve.
    """
    print("\n" + "="*60)
    print("Generating Figure 2: G/L Variance Analysis")
    print("="*60)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # ========================================
    # Left Panel (2A): Variance Time Series
    # ========================================
    
    # Get fission time range for VTFF
    t0_values = []
    for seed in range(N_SEEDS):
        csv_path = DATA_DIR / f"reddit2016_VTFF" / f"seed{seed}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            fission_rows = df[df['n_communities'] > 1]
            if len(fission_rows) > 0:
                t0_values.append(fission_rows.iloc[0]['step'])
    
    t0_min = min(t0_values) if t0_values else None
    t0_max = max(t0_values) if t0_values else None
    t0_mean = np.mean(t0_values) if t0_values else None
    
    print(f"  VTFF fission time range: [{t0_min}, {t0_max}], mean={t0_mean:.1f}")
    
    for model in MODELS:
        steps, global_var, local_var = get_variance_timeseries('reddit2016', model)
        
        if steps is None:
            continue
        
        color = MODEL_COLORS[model]
        
        # Global variance (solid line)
        ax1.plot(steps, global_var, color=color, linewidth=2, 
                label=f'{model}', linestyle='-')
        
        # Local variance (dashed line) - same color, thinner
        ax1.plot(steps, local_var, color=color, linewidth=1.5, 
                linestyle='--', alpha=0.7)
    
    # Mark VTFF fission time RANGE (shaded region)
    if t0_min is not None and t0_max is not None:
        ax1.axvspan(t0_min, t0_max, alpha=0.15, color='gray', label=None)
        ax1.axvline(x=t0_min, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        ax1.axvline(x=t0_max, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        # Label at mean
        y_pos = ax1.get_ylim()[1] * 0.75
        ax1.annotate(r'$t_0$ range', xy=(t0_mean, y_pos), fontsize=10, color='gray',
                    ha='center', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Variance')
    ax1.set_title('(A) Variance Evolution (Reddit 2016)', fontweight='bold', loc='left')
    ax1.set_xlim(0, FINAL_STEP)
    ax1.set_ylim(bottom=0)
    
    # Custom legend - MOVED to upper left or center right to avoid VTFF curve
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color=MODEL_COLORS[m], linewidth=2, label=m) 
                      for m in MODELS]
    legend_elements.append(Line2D([0], [0], color='gray', linestyle='--', linewidth=1.5, 
                                  label='Local var'))
    ax1.legend(handles=legend_elements, loc='center right', framealpha=0.95,
              bbox_to_anchor=(0.99, 0.5))
    
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # ========================================
    # Right Panel (2B): G/L Ratio Bar Chart
    # ========================================
    n_models = len(MODELS)
    n_datasets = len(DATASETS_GL)
    bar_width = 0.18
    x = np.arange(n_models)
    
    # Collect data
    gl_data = {}
    max_gl = 0
    has_unstable = False
    
    for dataset in DATASETS_GL:
        gl_data[dataset] = {'means': [], 'stds': [], 'unstable': []}
        for model in MODELS:
            mean, std, unstable_all = get_final_gl_ratio(dataset, model, FINAL_STEP)
            if unstable_all:
                has_unstable = True
            
            gl_data[dataset]['means'].append(mean)
            gl_data[dataset]['stds'].append(std)
            gl_data[dataset]['unstable'].append(unstable_all)
            
            if not np.isnan(mean) and mean > 0:
                max_gl = max(max_gl, mean + std)
    
    # Plot bars
    offsets = (np.arange(n_datasets) - (n_datasets - 1) / 2.0) * bar_width

    for i, dataset in enumerate(DATASETS_GL):
        means = gl_data[dataset]['means']
        stds = gl_data[dataset]['stds']
        unstable_flags = gl_data[dataset]['unstable']
        
        color = DATASET_COLORS[dataset]
        
        bars = ax2.bar(x + offsets[i], means, bar_width, 
                      yerr=stds, capsize=3,
                      color=color, alpha=0.92,
                      label=DATASET_LABELS[dataset],
                      edgecolor='black', linewidth=0.7)
        
        # Mark unstable values with dagger and keep zero-height bars.
        for j, unstable in enumerate(unstable_flags):
            if unstable:
                ax2.text(x[j] + offsets[i], 0.12, '†',
                        ha='center', va='bottom', fontsize=11, color='black')
    
    ax2.set_xlabel('Model')
    ax2.set_ylabel('G/L Ratio')
    ax2.set_title('(B) Terminal G/L Ratio by Dataset', fontweight='bold', loc='left')
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODELS)
    
    # Keep log-style axis for broad dynamic range while allowing zero bars.
    ax2.set_yscale('symlog', linthresh=1.0)
    ax2.set_ylim(0, max(10.0, max_gl * 1.3))
    
    # Legend for datasets (place outside axes to avoid overlap with bars).
    from matplotlib.patches import Patch
    legend_patches = [
        Patch(facecolor=DATASET_COLORS['reddit2016'], edgecolor='black', label='Reddit 2016'),
        Patch(facecolor=DATASET_COLORS['reddit2015'], edgecolor='black', label='Reddit 2015'),
        Patch(facecolor=DATASET_COLORS['synthetic_hk'], edgecolor='black', label='Synthetic HK'),
        Patch(facecolor=DATASET_COLORS['covid'], edgecolor='black', label='COVID'),
    ]
    ax2.legend(handles=legend_patches, loc='upper left', bbox_to_anchor=(1.02, 1.00), borderaxespad=0.)
    
    # Add footnote if unstable values exist
    if has_unstable:
        fig.text(0.55, 0.02, '† Both variances < 10⁻⁴; ratio numerically unstable.', 
                fontsize=9, ha='left', style='italic')
    
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    plt.tight_layout(rect=[0, 0.05, 0.90, 1])
    
    # Save
    fig.savefig(OUTPUT_DIR / 'Fig_GL_Variance.pdf', bbox_inches='tight', dpi=300)
    fig.savefig(OUTPUT_DIR / 'Fig_GL_Variance.png', bbox_inches='tight', dpi=300)
    fig.savefig(ALT_OUTPUT_DIR / 'Fig_GL_Variance.pdf', bbox_inches='tight', dpi=300)
    fig.savefig(ALT_OUTPUT_DIR / 'Fig_GL_Variance.png', bbox_inches='tight', dpi=300)
    print(f"[OK] Saved: {OUTPUT_DIR / 'Fig_GL_Variance.pdf'}")
    print(f"[OK] Saved: {OUTPUT_DIR / 'Fig_GL_Variance.png'}")
    print(f"[OK] Saved: {ALT_OUTPUT_DIR / 'Fig_GL_Variance.pdf'}")
    print(f"[OK] Saved: {ALT_OUTPUT_DIR / 'Fig_GL_Variance.png'}")
    
    plt.close(fig)
    return True


def main():
    print("="*60)
    print("FIGURE GENERATION SCRIPT FOR VTFF PAPER")
    print("="*60)
    print(f"\nData directory: {DATA_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Time points for KDE: {TIME_POINTS}")
    print(f"Final step for G/L: {FINAL_STEP}")
    print()
    
    # Check data availability
    for dataset in DATASETS:
        for model in MODELS:
            folder = DATA_DIR / f"{dataset}_{model}"
            if folder.exists():
                n_files = len(list(folder.glob("seed*.csv")))
                print(f"  [OK] {dataset}_{model}: {n_files} files")
            else:
                print(f"  [X] {dataset}_{model}: NOT FOUND")
    
    # Generate figures
    fig1_ok = plot_figure1_opinion_kde()
    fig2_ok = plot_figure2_gl_variance()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Figure 1 (Opinion KDE): {'SUCCESS' if fig1_ok else 'SKIPPED (no data)'}")
    print(f"Figure 2 (G/L Variance): {'SUCCESS' if fig2_ok else 'FAILED'}")
    print(f"\nOutput files in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
