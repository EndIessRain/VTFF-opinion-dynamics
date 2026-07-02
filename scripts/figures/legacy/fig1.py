import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ==========================================
# ==========================================
# Input files used by this plotting script
BASE_DIR = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'legacy', 'phase_sweep')
FILE_LAMBDA = os.path.join(BASE_DIR, 'sweep_data_HighRes_Eps0.5.csv')
FILE_SIGMA = os.path.join(BASE_DIR, 'sweep_data_sigma.csv')


plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# ==========================================
# ==========================================
def load_and_pivot(filename, x_col, y_col, val_col):
    """Load a CSV file and pivot it into a matrix for heatmap plotting."""
    try:
        df = pd.read_csv(filename)
        grouped = df.groupby([y_col, x_col])[val_col].mean().reset_index()
        matrix = grouped.pivot(index=y_col, columns=x_col, values=val_col)
        return matrix
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return None

# ==========================================
# ==========================================
def plot_combined_figure():
    fig = plt.figure(figsize=(12, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.3, hspace=0.3)
    
    ax1 = fig.add_subplot(gs[0, 0]) # (A) Sigma - Communities
    ax2 = fig.add_subplot(gs[0, 1]) # (B) Sigma - Variance
    ax3 = fig.add_subplot(gs[1, 0]) # (C) Lambda - Communities
    ax4 = fig.add_subplot(gs[1, 1]) # (D) Lambda - Variance
    
    axes = [ax1, ax2, ax3, ax4]
    labels = ['(A)', '(B)', '(C)', '(D)']
    
    # Row 1: Sigma Sweep (x = sigma_th)
    mat_sigma_comm = load_and_pivot(FILE_SIGMA, 'sigma_th', 'gamma', 'n_communities')
    mat_sigma_var  = load_and_pivot(FILE_SIGMA, 'sigma_th', 'gamma', 'global_variance')
    
    # Row 2: Lambda Sweep (x = lambda_tanh)
    mat_lambda_comm = load_and_pivot(FILE_LAMBDA, 'lambda_tanh', 'gamma', 'n_communities')
    mat_lambda_var  = load_and_pivot(FILE_LAMBDA, 'lambda_tanh', 'gamma', 'global_variance')

    plots_config = [
        (ax1, mat_sigma_comm, 'Number of Communities', 'jet', r'Tolerance Threshold $\sigma_{th}$'),
        (ax2, mat_sigma_var,  'Global Variance',       'viridis', r'Tolerance Threshold $\sigma_{th}$'),
        (ax3, mat_lambda_comm,'Number of Communities', 'jet', r'Cognitive Rigidity $\lambda$'),
        (ax4, mat_lambda_var, 'Global Variance',       'viridis', r'Cognitive Rigidity $\lambda$')
    ]

    for i, (ax, matrix, title, cmap, xlabel) in enumerate(plots_config):
        if matrix is None:
            ax.text(0.5, 0.5, "Data Not Found", ha='center', va='center')
            continue
            
        extent = [matrix.columns.min(), matrix.columns.max(), 
                  matrix.index.min(), matrix.index.max()]
        
        im = ax.imshow(matrix, origin='lower', aspect='auto', 
                       extent=extent, cmap=cmap, interpolation='nearest')
        
        ax.set_title(title, fontweight='bold', pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r'Intervention Intensity $\gamma$')
        
        ax.text(-0.15, 1.05, labels[i], transform=ax.transAxes, 
                fontsize=16, fontweight='bold', va='top', ha='right')

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        plt.colorbar(im, cax=cax)

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'figures', 'legacy')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'Fig1_Combined_Phase_Diagrams.pdf')
    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    print(f"Saved figure to {out_path}")

if __name__ == "__main__":
    plot_combined_figure()
