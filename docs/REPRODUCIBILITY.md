# Reproducibility map

This document maps the manuscript's added validation claims to the smallest public set of scripts and numerical source data needed to inspect or reproduce them.

Figures, tables and the statistics of the Supplementary Information are mapped to their scripts and source data in the README ("Figures and tables of the paper", "Statistics and tables of the Supplementary Information").

| Evidence block | Primary scripts | Public source data |
|---|---|---|
| Reddit community variance predicts next-month dissolution and interaction decay | `scripts/experiments/temporal_validation/run_temporal_validation.py`, `quantile_panel_analysis.py` | `results/validation/temporal/panel_quantile.csv`, `main_quantile_regressions.csv`, `cv_quantile.csv` |
| Discordant ties dissolve faster | `scripts/experiments/temporal_validation/edge_survival_analysis.py` | `results/validation/temporal/edge_panel.csv.gz`, `edge_level_survival.csv`, `edge_binned_dissolution.csv` |
| Nonlinear dissolution response and estimated breakpoint | `quantile_panel_analysis.py`, `quantile_inference.py` | `nonlinear_quantile.json`, `binned_edge_dissolution_quantile.csv`, `permutation_draws.npz` |
| Temporal and community-definition robustness | `opinion_window_robustness.py`, `scripts/experiments/bluesky/run_extended_validation.py` | `branch_window2_regressions.csv`, `branch_window6_regressions.csv`, `branch_min20_regressions.csv`, `branch_quantile_extra.csv` |
| Partial cutting and adaptive cluster number | `scripts/experiments/fission_robustness/` | `results/validation/fission_robustness/partial_cut_sweep.csv`, `adaptive_k_results.csv`, `adaptive_k_events.csv` |
| Extended model comparison | `scripts/experiments/extended_baselines/` | `results/validation/extended_baselines/runs_grid.csv`, `runs_matrix.csv`, `main_table.csv`, `field_augmented_full.csv` |
| Bluesky dense and density-matched networks | `scripts/experiments/bluesky/`, `scripts/experiments/topology_generalization/backbone.py`, `run_bluesky_backbone_matrix.py` | `data/processed/bluesky2024*`, `results/validation/bluesky/` |
| Real-topology generalisation | `scripts/experiments/topology_generalization/topologies.py`, `run_topology_matrix.py` | `data/processed/topology_generalization/`, `results/validation/topology_generalization/` |

## Raw and processed boundaries

- Raw SNAP Reddit TSV files are downloaded from SNAP and placed in `data/raw/reddit/`. They are excluded from Git.
- Raw POLITISKY24 parquet files remain at the source repository. The included processed tables remap users to local identifiers.
- The topology downloader records source URLs and hashes. Processed largest-connected-component edge lists are included because they are the exact simulation inputs.
- No account mapping, profile text, or post text is part of this package.

## Result conventions

- Reported standard deviations use seed-level runs where stochastic replication applies.
- Community-level regressions use month fixed effects and community-clustered standard errors.
- Edge-level survival models use edge-clustered standard errors, with month clustering retained as a check.
- A large raw global-to-local variance ratio is not counted as decoupling unless the global-variance growth guard is satisfied.
- Failed, partial, and null checks remain in the published tables.

## Generated files

All reruns write to `outputs/`, which is intentionally excluded from version control. Promote only final numerical source tables to `results/` after checking schemas, seed counts, and manuscript values.
