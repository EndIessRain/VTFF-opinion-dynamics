# -*- coding: utf-8 -*-
"""Redraw every data figure of the paper (main text and Supplementary Information).

Usage (repository root, in vtff_env):
    python figures/paper/make_all.py

Output: figures/paper/output/<name>.{pdf,png,sources.json}

Fig. 1 of the main text (model framework) is a schematic drawn by hand and has no script.
The statistics figure Fig_SI_Survey reads results/paper_stats/survey_weekly.csv, written
by scripts/paper_stats/stats_batch5.py.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (script, [figure names, with the paper figure they appear as])
FIGS = [
    # main text
    ("fig_opinion_kde.py", ["Fig_Opinion_KDE (Fig. 2)"]),
    ("fig_gl_variance.py", ["Fig_GL_Variance (Fig. 3)"]),
    ("fig_network_snapshots.py", ["Fig_Network_Snapshots (Fig. 4)"]),
    ("fig_si_critical_field.py", ["Fig_SI_Critical_Field (Fig. 5)"]),
    ("fig_topology_synthetic.py", ["Fig_Topology_Synthetic (Fig. 6)"]),
    ("fig_split_rules.py", ["Fig_Split_Rules (Fig. 7)"]),
    ("fig_robustness_main.py", ["Fig_Robustness (Fig. 8)"]),
    ("fig_phase_diagrams.py", ["Fig_Phase_Diagrams (Fig. 9)"]),
    ("fig_scaling_dynamics.py", ["Fig_Scaling_Dynamics (Fig. 10)"]),
    ("fig_bifurcation_hk.py", ["Fig_Bifurcation (Fig. 11)"]),
    ("fig_pressure_valve_hk.py", ["Fig_Pressure_Valve (Fig. 12)"]),
    ("fig_empirical_temporal.py", ["Fig_Empirical_Temporal (Fig. 13)"]),
    # Supplementary Information
    ("fig_opinion_heatmaps.py", ["Fig_Opinion_Heatmaps"]),
    ("fig_si_kde_grid.py", ["Fig_SI_KDE_Grid_1", "Fig_SI_KDE_Grid_2"]),
    ("fig_si_fission_rules.py", ["Fig_SI_Partial_Cut", "Fig_SI_Adaptive_K"]),
    ("fig_si_sensitivity.py", ["Fig_SI_Sensitivity"]),
    ("fig_si_robustness.py", ["Fig_SI_Robustness"]),
    ("fig_si_legacy.py", ["Fig_SI_Variance_Fits", "Fig_SI_Topology (not used in the paper)"]),
    ("fig_si_survey.py", ["Fig_SI_Survey"]),
]

if __name__ == "__main__":
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for script, names in FIGS:
        print(f"==> {script}: {', '.join(names)}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, env=env)
