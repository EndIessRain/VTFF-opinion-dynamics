# -*- coding: utf-8 -*-
"""
generate_bifurcation_figure.py
-------------------------------
Generates a proper bifurcation fan plot for SIFig2.
Runs N_runs simulations at gamma=0.20, plots ALL global_variance
trajectories, colored by outcome (consensus vs fragmentation).
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Add model path
from vtff_legacy.model_refactored import OpinionNetwork

# ============================================
# Configuration
# ============================================
GAMMA = 0.20
LAMBDA_TANH = 5.0
SIGMA_TH = 0.06
P_MEDIA = 0.3
G_SIGNAL = [0.1, 0.9]
T_MAX = 500
N_RUNS = 20
N_AGENTS = 1000

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", "figures", "legacy")
OUTPUT_PDF = os.path.join(OUTPUT_DIR, 'SIFig2.pdf')
OUTPUT_PNG = os.path.join(OUTPUT_DIR, 'SIFig2.png')

# ============================================
# Run simulations
# ============================================
print(f"Running {N_RUNS} simulations at gamma={GAMMA}...")

all_trajectories = []  # list of (t_array, gvar_array, n_communities_final)

for run_id in range(N_RUNS):
    seed = 1000 + run_id
    net = OpinionNetwork(N=N_AGENTS, seed=seed)
    
    t_list = []
    gvar_list = []
    
    for t in range(T_MAX):
        net.step(gamma=GAMMA, p_media=P_MEDIA, G_signal=G_SIGNAL,
                 sigma_th=SIGMA_TH, lambda_tanh=LAMBDA_TANH)
        
        if t % 10 == 0:  # sample every 10 steps
            metrics = net.get_metrics()
            t_list.append(t)
            gvar_list.append(metrics['global_variance'])
    
    # Final metrics
    final_metrics = net.get_metrics()
    n_comm = final_metrics['n_communities']
    final_gvar = final_metrics['global_variance']
    
    all_trajectories.append({
        't': np.array(t_list),
        'gvar': np.array(gvar_list),
        'n_communities': n_comm,
        'final_gvar': final_gvar
    })
    
    outcome = "Fragmented" if n_comm > 1 else "Consensus"
    print(f"  Run {run_id+1:2d}/{N_RUNS}: seed={seed}, "
          f"n_communities={n_comm}, final_gvar={final_gvar:.4f} -> {outcome}")

# ============================================
# Classify runs
# ============================================
consensus_runs = [r for r in all_trajectories if r['n_communities'] == 1]
fragment_runs  = [r for r in all_trajectories if r['n_communities'] > 1]

print(f"\nResults: {len(consensus_runs)} consensus, {len(fragment_runs)} fragmented")

# ============================================
# Plot
# ============================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2

fig, ax = plt.subplots(figsize=(8, 5))

# Plot each trajectory
for run in consensus_runs:
    ax.plot(run['t'], run['gvar'], color='#2E86C1', alpha=0.35, linewidth=1.2)

for run in fragment_runs:
    ax.plot(run['t'], run['gvar'], color='#E74C3C', alpha=0.35, linewidth=1.2)

# Custom legend
legend_elements = [
    Line2D([0], [0], color='#2E86C1', linewidth=2.0, alpha=0.8,
           label=f'Consensus attractor ({len(consensus_runs)}/{N_RUNS} runs)'),
    Line2D([0], [0], color='#E74C3C', linewidth=2.0, alpha=0.8,
           label=f'Fragmentation attractor ({len(fragment_runs)}/{N_RUNS} runs)'),
]
ax.legend(handles=legend_elements, loc='upper left', frameon=True, 
          fancybox=True, framealpha=0.9, fontsize=11)

# Labels
ax.set_xlabel('Time Step', fontsize=14, fontweight='bold')
ax.set_ylabel(r'Global Variance ($\sigma^2_{global}$)', fontsize=14, fontweight='bold')
ax.set_title(r'Dynamical Bifurcation at Criticality ($\gamma = 0.20$)',
             fontsize=15, fontweight='bold', pad=12)

# Styling
ax.tick_params(direction='in', top=True, right=True, labelsize=11)
ax.grid(True, linestyle=':', alpha=0.4)
ax.set_xlim(0, T_MAX)
ax.set_ylim(bottom=0)

# Annotate sigma_th line
ax.axhline(y=SIGMA_TH, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.text(T_MAX * 0.82, SIGMA_TH + 0.003, r'$\sigma_{th}^2 = 0.06$',
        fontsize=10, color='gray', alpha=0.8)

plt.tight_layout()

# Save
fig.savefig(OUTPUT_PDF, format='pdf', bbox_inches='tight', dpi=300)
fig.savefig(OUTPUT_PNG, format='png', bbox_inches='tight', dpi=150)
plt.close(fig)

print(f"\n[OK] Saved: {OUTPUT_PDF}")
print(f"[OK] Saved: {OUTPUT_PNG}")
