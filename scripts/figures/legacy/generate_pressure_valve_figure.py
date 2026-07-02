# -*- coding: utf-8 -*-
"""
generate_pressure_valve_figure.py
----------------------------------
Generates Fig 3: "Pressure Valve" mechanism showing global+local variance
for both standard VTFF and No-Fission control, averaged over multiple runs.
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from vtff_legacy.model_refactored import OpinionNetwork

# ============================================
# Configuration
# ============================================
GAMMA = 0.25  # clear fission regime (not the bistable 0.20)
LAMBDA_TANH = 5.0
SIGMA_TH = 0.06
P_MEDIA = 0.3
G_SIGNAL = [0.1, 0.9]
T_MAX = 500
N_RUNS = 10
N_AGENTS = 1000
SAMPLE_INTERVAL = 5

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", "figures", "legacy")
OUTPUT_PDF = os.path.join(OUTPUT_DIR, 'Fig3_Pressure_Valve_Mechanism.pdf')
OUTPUT_PNG = os.path.join(OUTPUT_DIR, 'Fig3_Pressure_Valve_Mechanism.png')

# ============================================
# Run simulations
# ============================================
def run_simulation(gamma, sigma_th, n_runs, fission_enabled=True):
    """Run multiple simulations and return averaged time series."""
    all_gvar = []
    all_lvar = []
    
    label = "VTFF" if fission_enabled else "No-Fission"
    
    for run_id in range(n_runs):
        seed = 2000 + run_id + (0 if fission_enabled else 100)
        net = OpinionNetwork(N=N_AGENTS, seed=seed)
        
        t_list = []
        gvar_list = []
        lvar_list = []
        
        for t in range(T_MAX):
            if fission_enabled:
                net.step(gamma=gamma, p_media=P_MEDIA, G_signal=G_SIGNAL,
                         sigma_th=sigma_th, lambda_tanh=LAMBDA_TANH)
            else:
                # No-Fission: run opinion dynamics without fission
                # Manually call internal/external dynamics but skip fission
                net.t += 1
                net._internal_dynamics()
                net._external_dynamics(gamma, P_MEDIA, G_SIGNAL, None, LAMBDA_TANH)
                net.opinions = np.clip(net.opinions, 0.0, 1.0)
            
            if t % SAMPLE_INTERVAL == 0:
                metrics = net.get_metrics()
                t_list.append(t)
                gvar_list.append(metrics['global_variance'])
                lvar_list.append(metrics['local_variance'])
        
        all_gvar.append(np.array(gvar_list))
        all_lvar.append(np.array(lvar_list))
        print(f"  [{label}] Run {run_id+1}/{n_runs} done")
    
    t_arr = np.array(t_list)
    gvar_mean = np.mean(all_gvar, axis=0)
    lvar_mean = np.mean(all_lvar, axis=0)
    gvar_std = np.std(all_gvar, axis=0)
    lvar_std = np.std(all_lvar, axis=0)
    
    return t_arr, gvar_mean, lvar_mean, gvar_std, lvar_std

print(f"=== Generating Pressure Valve Figure (gamma={GAMMA}) ===\n")

print(f"[1/2] Running VTFF (fission enabled)...")
t_vtff, gvar_vtff, lvar_vtff, gvar_vtff_std, lvar_vtff_std = \
    run_simulation(GAMMA, SIGMA_TH, N_RUNS, fission_enabled=True)

print(f"\n[2/2] Running No-Fission control...")
t_nf, gvar_nf, lvar_nf, gvar_nf_std, lvar_nf_std = \
    run_simulation(GAMMA, SIGMA_TH, N_RUNS, fission_enabled=False)

# ============================================
# Plot
# ============================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2

fig, ax = plt.subplots(figsize=(8, 5.5))

# --- VTFF curves (solid) ---
ax.plot(t_vtff, gvar_vtff, color='#2E86C1', linewidth=2.2, 
        label=r'Global Variance $\sigma^2_{global}$ (VTFF)')
ax.fill_between(t_vtff, gvar_vtff - gvar_vtff_std, gvar_vtff + gvar_vtff_std,
                color='#2E86C1', alpha=0.12)

ax.plot(t_vtff, lvar_vtff, color='#E67E22', linewidth=2.2, 
        label=r'Local Variance $\sigma^2_{local}$ (VTFF)')
ax.fill_between(t_vtff, 
                np.maximum(0, lvar_vtff - lvar_vtff_std), 
                lvar_vtff + lvar_vtff_std,
                color='#E67E22', alpha=0.12)

# --- No-Fission curves (dashed) ---
ax.plot(t_nf, gvar_nf, color='#2E86C1', linewidth=1.8, linestyle='--', alpha=0.7,
        label=r'Global Variance $\sigma^2_{global}$ (No-Fission)')

ax.plot(t_nf, lvar_nf, color='#E67E22', linewidth=1.8, linestyle='--', alpha=0.7,
        label=r'Local Variance $\sigma^2_{local}$ (No-Fission)')

# --- Threshold line ---
ax.axhline(y=SIGMA_TH, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.text(T_MAX * 0.82, SIGMA_TH + 0.002, r'$\sigma_{th}^2$',
        fontsize=10, color='gray', alpha=0.7)

# --- Labels ---
ax.set_xlabel('Time Step', fontsize=14, fontweight='bold')
ax.set_ylabel('Variance', fontsize=14, fontweight='bold')
ax.set_title(r'Thermodynamic Relaxation via Structural Fission ($\gamma=0.25$)',
             fontsize=14, fontweight='bold', pad=12)

# --- Legend ---
ax.legend(loc='center right', frameon=True, fancybox=True, 
          framealpha=0.9, fontsize=9.5)

# --- Styling ---
ax.tick_params(direction='in', top=True, right=True, labelsize=11)
ax.grid(True, linestyle=':', alpha=0.3)
ax.set_xlim(0, T_MAX)
ax.set_ylim(bottom=0)

plt.tight_layout()

fig.savefig(OUTPUT_PDF, format='pdf', bbox_inches='tight', dpi=300)
fig.savefig(OUTPUT_PNG, format='png', bbox_inches='tight', dpi=150)
plt.close(fig)

print(f"\n[OK] Saved: {OUTPUT_PDF}")
print(f"[OK] Saved: {OUTPUT_PNG}")
