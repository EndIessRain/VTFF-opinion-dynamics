# -*- coding: utf-8 -*-
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
import sys
sys.stdout.reconfigure(encoding='utf-8')

"""
generate_SI_sensitivity.py
--------------------------
S3: Parameter Sensitivity Analysis for VTFF Model

Runs discrete-point simulations for:
  - epsilon in {0.3, 0.5, 0.7} with gamma=0.25
  - sigma_th in {0.03, 0.06, 0.10} with gamma=0.25

Each condition: 20 repeats x 500 steps
Output: SIFig_Sensitivity.pdf / .png (2x3 panel figure)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Pool, freeze_support
from itertools import product
from typing import Dict, Any

# Import simulation model
from vtff_legacy.model_refactored import OpinionNetwork

# ===============================
# 1. Configuration
# ===============================
REPEATS = 20
STEPS = 500
N_PROCESSES = min(20, os.cpu_count() or 4)
GAMMA = 0.25
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", "figures", "legacy")

# Parameter sets to test
EPSILON_VALUES = [0.3, 0.5, 0.7]       # Bounded confidence threshold
SIGMA_TH_VALUES = [0.03, 0.06, 0.10]   # Fission variance threshold

# Fixed default parameters
DEFAULT_PARAMS = {
    'N': 1000,
    'M': 4,
    'epsilon': 0.5,
    'mu': 0.3,
    'p_triad': 0.3,
    'alpha': 1.0,
    'fission_interval': 10,
    'min_cluster_size': 10,
    'network_type': 'Holme-Kim',
    # step params
    'gamma': GAMMA,
    'p_media': 0.2,
    'G_signal': [0.1, 0.9],
    'signal_weights': [0.5, 0.5],
    'sigma_th': 0.06,
    'lambda_tanh': 5.0,
}

# ===============================
# 2. Style
# ===============================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

COLORS = {
    'epsilon': ['#1f77b4', '#2ca02c', '#d62728'],
    'sigma_th': ['#9467bd', '#ff7f0e', '#e377c2'],
}

# ===============================
# 3. Worker Function
# ===============================
def run_single_sim(task: Dict[str, Any]) -> Dict:
    """Run a single simulation and return time series."""
    init_params = {k: task[k] for k in ['N', 'M', 'epsilon', 'mu', 'p_triad', 
                                         'alpha', 'fission_interval', 'min_cluster_size', 
                                         'network_type'] if k in task}
    init_params['seed'] = task.get('seed', None)
    
    step_params = {k: task[k] for k in ['gamma', 'p_media', 'G_signal', 
                                         'signal_weights', 'sigma_th', 'lambda_tanh'] if k in task}
    
    net = OpinionNetwork(**init_params)
    
    global_var = []
    local_var = []
    n_communities = []
    
    for t in range(task['steps']):
        net.step(**step_params)
        metrics = net.get_metrics()
        global_var.append(metrics['global_variance'])
        local_var.append(metrics['local_variance'])
        n_communities.append(metrics['n_communities'])
    
    return {
        'param_name': task['param_name'],
        'param_value': task['param_value'],
        'repeat': task['repeat'],
        'global_var': global_var,
        'local_var': local_var,
        'n_communities': n_communities,
    }


def main():
    # ===============================
    # 4. Build Task List
    # ===============================
    tasks = []
    
    # Sweep epsilon
    for eps_val in EPSILON_VALUES:
        for rep in range(REPEATS):
            task = {**DEFAULT_PARAMS}
            task['epsilon'] = eps_val
            task['steps'] = STEPS
            task['seed'] = rep * 1000 + int(eps_val * 100)
            task['param_name'] = 'epsilon'
            task['param_value'] = eps_val
            task['repeat'] = rep
            tasks.append(task)
    
    # Sweep sigma_th
    for sth_val in SIGMA_TH_VALUES:
        for rep in range(REPEATS):
            task = {**DEFAULT_PARAMS}
            task['sigma_th'] = sth_val
            task['steps'] = STEPS
            task['seed'] = rep * 2000 + int(sth_val * 1000)
            task['param_name'] = 'sigma_th'
            task['param_value'] = sth_val
            task['repeat'] = rep
            tasks.append(task)
    
    print(f"Total simulations: {len(tasks)}")
    print(f"Using {N_PROCESSES} processes")
    
    # ===============================
    # 5. Run Simulations
    # ===============================
    with Pool(N_PROCESSES) as pool:
        results = pool.map(run_single_sim, tasks)
    
    print(f"Completed {len(results)} simulations")
    
    # ===============================
    # 6. Aggregate and Plot
    # ===============================
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # --- Row 1: Epsilon sensitivity ---
    for param_name, param_values, colors, row_idx, label_fmt in [
        ('epsilon', EPSILON_VALUES, COLORS['epsilon'], 0, r'$\varepsilon = {:.1f}$'),
        ('sigma_th', SIGMA_TH_VALUES, COLORS['sigma_th'], 1, r'$\sigma^2_{{th}} = {:.2f}$'),
    ]:
        param_results = [r for r in results if r['param_name'] == param_name]
        
        for val_idx, val in enumerate(param_values):
            val_results = [r for r in param_results if r['param_value'] == val]
            
            # Stack all repeats
            gv_matrix = np.array([r['global_var'] for r in val_results])
            lv_matrix = np.array([r['local_var'] for r in val_results])
            nc_matrix = np.array([r['n_communities'] for r in val_results])
            
            t = np.arange(STEPS)
            gv_mean = gv_matrix.mean(axis=0)
            gv_std = gv_matrix.std(axis=0)
            lv_mean = lv_matrix.mean(axis=0)
            lv_std = lv_matrix.std(axis=0)
            nc_mean = nc_matrix.mean(axis=0)
            
            color = colors[val_idx]
            label = label_fmt.format(val)
            
            # Col 1: Global Variance
            ax = axes[row_idx][0]
            ax.plot(t, gv_mean, '-', color=color, linewidth=1.5, label=label)
            ax.fill_between(t, gv_mean - gv_std, gv_mean + gv_std, 
                          color=color, alpha=0.15)
            
            # Col 2: Local Variance
            ax = axes[row_idx][1]
            ax.plot(t, lv_mean, '-', color=color, linewidth=1.5, label=label)
            ax.fill_between(t, lv_mean - lv_std, lv_mean + lv_std, 
                          color=color, alpha=0.15)
            
            # Col 3: Number of Communities
            ax = axes[row_idx][2]
            ax.plot(t, nc_mean, '-', color=color, linewidth=1.5, label=label)
    
    # Decorate axes
    row_labels = [r'Confidence Bound $\varepsilon$', r'Fission Threshold $\sigma^2_{th}$']
    col_labels = [r'Global Variance $\sigma^2_{global}$', 
                  r'Local Variance $\sigma^2_{local}$',
                  r'Number of Communities $M$']
    
    for row in range(2):
        for col in range(3):
            ax = axes[row][col]
            ax.set_xlabel('Time Step ($t$)', fontsize=10)
            ax.set_ylabel(col_labels[col], fontsize=10)
            ax.legend(fontsize=8, loc='best', frameon=False)
            ax.grid(True, linestyle='--', alpha=0.2)
            ax.set_xlim(0, STEPS)
            
            if row == 0 and col == 0:
                ax.set_title(f'Sensitivity to {row_labels[0]}', fontsize=12, 
                           fontweight='bold', loc='left')
            if row == 1 and col == 0:
                ax.set_title(f'Sensitivity to {row_labels[1]}', fontsize=12, 
                           fontweight='bold', loc='left')
    
    # Add panel labels
    for idx, ax in enumerate(axes.flat):
        panel = chr(97 + idx)  # a, b, c, d, e, f
        ax.text(-0.12, 1.05, f'({panel})', transform=ax.transAxes,
                fontsize=13, fontweight='bold', va='bottom')
    
    plt.tight_layout()
    
    # Save
    for ext in ['pdf', 'png']:
        plt.savefig(os.path.join(OUTPUT_DIR, f'SIFig_Sensitivity.{ext}'),
                    dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(os.path.dirname(__file__), f'SIFig_Sensitivity.{ext}'),
                    dpi=300, bbox_inches='tight')
    
    print(f"Figure saved to {OUTPUT_DIR}")


if __name__ == '__main__':
    freeze_support()
    main()
