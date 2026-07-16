# Validation source data

This directory contains final numerical source data for the experiments added during manuscript validation. It intentionally excludes logs, checkpoints, generated figures, private notes, and resumable worker state.

- `temporal/`: community-month and edge-month Reddit analyses, threshold tests, permutation results, and robustness branches.
- `fission_robustness/`: full-cut anchors, partial-cut sweeps, and adaptive cluster-number results.
- `extended_baselines/`: grid selection, seed-level runs, aggregated metrics, and field-augmented baseline results.
- `bluesky/`: dense and backbone model matrices, construction metadata, and seed-level runs.
- `topology_generalization/`: three-network model matrix and four-signature checklist.

The code-to-file mapping is in `docs/REPRODUCIBILITY.md`.
