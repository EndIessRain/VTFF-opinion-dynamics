# Pre-Release Notes

This repository is a public reproduction package for the VTFF computational experiments. It contains the code, processed inputs, result tables, and plotting scripts needed for public review and reuse.

## Included

- Current VTFF model implementation and baseline models.
- Legacy synthetic-network implementation needed by the high-resolution sweep.
- Experiment runners that generate CSV/PKL outputs.
- Processed VTFF-format input data.
- Seed-level matrix outputs used by the main experiments and robustness checks.
- Compact summary result CSV files.
- Selected legacy result files needed by legacy plotting scripts.
- Data-source documentation for SNAP Reddit and COVID vaccine stance data.

## Excluded

- Raw SNAP Reddit files.
- Raw COVID tweet-level files.
- Local editor settings, caches, and private working notes.

## Cleanup Applied

- Reorganized files into `src/`, `scripts/`, `data/`, and `results/`.
- Replaced local absolute paths with repository-relative paths.
- Standardized imports so scripts can be run from the repository root.
- Removed non-public local comments from public scripts.
- Added a concise README and dependency file for review before release.
