# -*- coding: utf-8 -*-
"""Redraw every data figure of the paper (main text and Supplementary Information).

Usage (repository root):
    python figures/paper/make_all.py                # all figures, current interpreter
    python figures/paper/make_all.py --env vtff_env # only the figures drawn in vtff_env
    python figures/paper/make_all.py --env py311    # only the figures drawn in Python 3.11

Output: figures/paper/output/<name>.{pdf,png,sources.json}

The published figures were drawn in two environments (see README). Each figure is
reproduced pixel for pixel in the environment listed below; in the other environment
it differs only in rendering details (matplotlib 3.9.2 vs 3.10.7), not in the data.
Fig. 1 of the main text (model framework) is a schematic drawn by hand and has no script.
The statistics figure Fig_SI_Survey reads results/paper_stats/survey_weekly.csv, written
by scripts/paper_stats/stats_batch5.py.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (script, environment, [figure names, with the paper figure they appear as])
FIGS = [
    # main text
    ("fig_opinion_kde.py", "vtff_env", ["Fig_Opinion_KDE (Fig. 2)"]),
    ("fig_gl_variance.py", "vtff_env", ["Fig_GL_Variance (Fig. 3)"]),
    ("fig_network_snapshots.py", "vtff_env", ["Fig_Network_Snapshots (Fig. 4)"]),
    ("fig_si_critical_field.py", "py311", ["Fig_SI_Critical_Field (Fig. 5)"]),
    ("fig_topology_synthetic.py", "vtff_env", ["Fig_Topology_Synthetic (Fig. 6)"]),
    ("fig_split_rules.py", "vtff_env", ["Fig_Split_Rules (Fig. 7)"]),
    ("fig_robustness_main.py", "vtff_env", ["Fig_Robustness (Fig. 8)"]),
    ("fig_phase_diagrams.py", "vtff_env", ["Fig_Phase_Diagrams (Fig. 9)"]),
    ("fig_scaling_dynamics.py", "vtff_env", ["Fig_Scaling_Dynamics (Fig. 10)"]),
    ("fig_bifurcation_hk.py", "py311", ["Fig_Bifurcation (Fig. 11)"]),
    ("fig_pressure_valve_hk.py", "py311", ["Fig_Pressure_Valve (Fig. 12)"]),
    ("fig_empirical_temporal.py", "py311", ["Fig_Empirical_Temporal (Fig. 13)"]),
    # Supplementary Information
    ("fig_opinion_heatmaps.py", "py311", ["Fig_Opinion_Heatmaps"]),
    ("fig_si_kde_grid.py", "vtff_env", ["Fig_SI_KDE_Grid_1", "Fig_SI_KDE_Grid_2"]),
    ("fig_si_fission_rules.py", "py311", ["Fig_SI_Partial_Cut", "Fig_SI_Adaptive_K"]),
    ("fig_si_sensitivity.py", "py311", ["Fig_SI_Sensitivity"]),
    ("fig_si_robustness.py", "py311", ["Fig_SI_Robustness"]),
    ("fig_si_legacy.py", "py311", ["Fig_SI_Variance_Fits", "Fig_SI_Topology (not used in the paper)"]),
    ("fig_si_survey.py", "py311", ["Fig_SI_Survey"]),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["vtff_env", "py311"], help="draw only the figures of this environment")
    args = ap.parse_args()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for script, where, names in FIGS:
        if args.env and where != args.env:
            continue
        print(f"==> {script} [{where}]: {', '.join(names)}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, env=env)
