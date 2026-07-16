# VTFF Opinion Dynamics

This repository contains the code, processed inputs, and numerical source data for the manuscript on Variance-Triggered Fission and Fusion (VTFF). The public repository is [EndIessRain/VTFF-opinion-dynamics](https://github.com/EndIessRain/VTFF-opinion-dynamics).

VTFF links within-community opinion variance to discrete structural fission. The reproduction package covers the main simulations, the longitudinal Reddit validation, nonlinear threshold tests, extended model comparisons, fission-rule robustness, Bluesky analyses, and generalisation across three independent real topologies.

## Installation

Python 3.9.25 was used for the reported experiments.

```bash
conda create -n vtff_env python=3.9.25
conda activate vtff_env
python -m pip install -r requirements.txt
```

Run commands from the repository root. Make `src` importable before running the simulation scripts.

PowerShell:

```powershell
$env:PYTHONPATH = "$PWD;$PWD\src"
```

Bash:

```bash
export PYTHONPATH="$PWD:$PWD/src"
```

## Repository layout

```text
data/processed/                         Processed, analysis-ready network inputs
results/matrix/                         Original seed-level simulation matrices
results/summary/                        Original compact summary tables
results/validation/                     Source data for the added validation analyses
scripts/data/                           Data-preparation scripts
scripts/experiments/                    Simulation and validation runners
scripts/figures/                        Figure-generation scripts
src/vtff/                               VTFF and classical-model implementations
docs/REPRODUCIBILITY.md                 Claim-to-code and claim-to-data map
```

`outputs/` is intentionally ignored. It is a local scratch directory for logs, checkpoints, generated figures, and resumable runs; it is not part of the public reproduction package.

## Data

Analysis-ready node and edge tables are provided for Reddit 2015, Reddit 2016, COVID-19 vaccine discourse, the dense and backbone Bluesky constructions, and the three topology-generalisation networks. The common schemas and provenance notes are documented in `data/processed/README.md`.

Raw third-party files are not redistributed when their original source is the appropriate access point:

- Reddit hyperlink data: [SNAP Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html)
- COVID-19 vaccine stance data: [covid-vax-stance](https://github.com/sohampoddar26/covid-vax-stance)
- Bluesky election interactions and stance labels: [POLITISKY24](https://doi.org/10.18653/v1/2025.findings-emnlp.1198)
- Topology benchmarks: source URLs and checks are recorded in `scripts/experiments/topology_generalization/topologies.py`

The Bluesky tables use remapped node identifiers and contain no handles, profile text, posts, salts, or mappings back to accounts. Data from the ongoing two-snapshot follow study are not included because that study is not part of the completed empirical results.

## Reproducing the added analyses

### Longitudinal Reddit validation

Place the two SNAP TSV files in `data/raw/reddit/`, then run:

```bash
python scripts/experiments/temporal_validation/calibrate_reddit_universe.py
python scripts/experiments/temporal_validation/run_temporal_validation.py
python scripts/experiments/temporal_validation/quantile_panel_analysis.py
python scripts/experiments/temporal_validation/edge_survival_analysis.py
python scripts/experiments/temporal_validation/opinion_window_robustness.py
```

The reported community-month panel, edge-month panel, clustered regressions, threshold fits, permutation outputs, and robustness branches are archived under `results/validation/temporal/`.

### Fission-rule robustness

```bash
python scripts/experiments/fission_robustness/run_fission_robustness.py
python scripts/experiments/fission_robustness/run_fission_diagnostics.py
```

Partial edge cutting, the full-cut anchor comparison, and silhouette-selected cluster-number results are under `results/validation/fission_robustness/`.

### Extended baselines

```bash
python scripts/experiments/extended_baselines/run_extended_baselines.py --phase all
python scripts/experiments/extended_baselines/assemble_baseline_results.py
python scripts/experiments/bluesky/run_extended_validation.py --phase field
```

The included implementations cover Friedkin-Johnsen, the static-network Baumann adaptation, Sasahara, and the field-augmented Sasahara variant. Grid-selection and seed-level result tables are under `results/validation/extended_baselines/`.

### Bluesky dense graph and backbone

The processed dense and backbone inputs are already provided. To reconstruct them from the POLITISKY24 parquet files, use `build_bluesky.py` and the final construction-only backbone rule:

```bash
python scripts/experiments/bluesky/build_bluesky.py --help
python scripts/experiments/topology_generalization/backbone.py --help
python -m scripts.experiments.topology_generalization.run_bluesky_backbone_matrix --phase all
```

Dense-graph, backbone, like-inclusive robustness, construction metadata, and seed-level matrices are under `results/validation/bluesky/`.

### Independent real topologies

```bash
python scripts/experiments/topology_generalization/topologies.py --help
python -m scripts.experiments.topology_generalization.run_topology_matrix
```

Processed topology inputs and the full nine-model results are under `data/processed/topology_generalization/` and `results/validation/topology_generalization/`.

## Interpretation boundaries

The longitudinal Reddit results are observational associations, not causal identification. The network-level lead-lag test is inconclusive with 39 monthly observations and is retained as such. The Bluesky backbone provides partial rather than complete support for the prespecified signature set. Null and failed checks are included in the source tables rather than filtered out.

## Citation

A manuscript citation will be added when a public identifier is available. Please also cite the original data sources listed above.
