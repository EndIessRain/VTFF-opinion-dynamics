# VTFF Opinion Dynamics

This repository contains the code, processed inputs, and numerical source data for the manuscript on Variance-Triggered Fission and Fusion (VTFF). The repository is hosted at [EndIessRain/VTFF-opinion-dynamics](https://github.com/EndIessRain/VTFF-opinion-dynamics).

VTFF links within-community opinion variance to discrete structural fission. The reproduction package covers the main nine-model simulations, the Reddit 2015 control, the synthetic-network experiments (phase diagrams, first-fission scaling, bifurcation and the no-fission control), the critical-field sweep, the longitudinal Reddit validation, nonlinear threshold tests, extended model comparisons, fission-rule robustness, Bluesky analyses, and generalisation across three independent real topologies. Figures and plotting code are not included; every reported number can be recomputed from the source tables listed below.

## Installation

All analyses use the conda environment `vtff_env` (Python 3.9.25). Package versions are pinned in `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate vtff_env
```

Do not install `python-louvain` in this environment. `src/vtff/classical_models.py` uses it when it is present and otherwise measures communities as connected components; the archived results were produced without it.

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
results/matrix/                         Seed-level trajectories of the main simulation matrix
results/summary/                        Compact summary tables
results/legacy/                         Synthetic-network results of the earlier model implementation
results/validation/                     Source data for the validation and robustness analyses
scripts/data/                           Data-preparation scripts
scripts/experiments/                    Simulation and validation runners
src/vtff/                               VTFF and classical-model implementations
src/vtff_legacy/                        Earlier VTFF implementation used for the synthetic-network experiments
environment.yml, requirements.txt       Reference environment
docs/REPRODUCIBILITY.md                 Claim-to-code and claim-to-data map
```

`outputs/` is intentionally ignored. It is a local scratch directory for logs, checkpoints, and resumable runs; it is not part of the public reproduction package. Runners write there by default, and final tables are copied to `results/` after checking schemas, seed counts, and manuscript values.

## Data

Analysis-ready node and edge tables are provided for Reddit 2015, Reddit 2016 (original inputs and the common-mapping versions `reddit2015_remap/`, `reddit2016_remap/`), COVID-19 vaccine discourse, the dense and backbone Bluesky constructions, and the three topology-generalisation networks. The common schemas and provenance notes are documented in `data/processed/README.md`.

Raw third-party files are not redistributed when their original source is the appropriate access point:

- Reddit hyperlink data: [SNAP Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html)
- COVID-19 vaccine stance data: [covid-vax-stance](https://github.com/sohampoddar26/covid-vax-stance)
- Bluesky election interactions and stance labels: [POLITISKY24](https://doi.org/10.18653/v1/2025.findings-emnlp.1198) (dataset: [Zenodo 10.5281/zenodo.15616911](https://doi.org/10.5281/zenodo.15616911), CC BY 4.0)
- Topology benchmarks: source URLs and checks are recorded in `scripts/experiments/topology_generalization/topologies.py`

The Bluesky tables use remapped node identifiers and contain no handles, profile text, posts, or mappings back to accounts.

## Reproducing the analyses

### Main simulation matrix

VTFF, DW, HK, HN and KB on Reddit 2016, COVID-19 and the Holme-Kim synthetic network, 20 seeds and 500 steps each:

```bash
python scripts/experiments/run_experiment_matrix.py --all --parallel 16
python scripts/experiments/run_experiment_matrix.py --dataset synthetic_hk --model VTFF --init uniform
python scripts/experiments/run_experiment_matrix.py --dataset synthetic_hk --model VTFF --init bimodal
python scripts/experiments/run_experiment_matrix.py --dataset synthetic_hk --model VTFF --split median
python scripts/experiments/run_experiment_matrix.py --dataset reddit2016 --model VTFF --split median
```

Seed-level trajectories are under `results/matrix/<dataset>_<model>/seed*.csv`. The split-rule controls (k-means, median, random, degree, Louvain) are run with `scripts/experiments/run_split_negative_controls.py`; the archived table is `results/summary/split_negative_controls.csv`.

### Reddit 2015 control

Both years use one opinion mapping fitted on Reddit 2016:

```bash
python scripts/data/remap_reddit_opinions.py
python scripts/experiments/reddit_remap/run_reddit_remap_formal.py --workers 16
```

The nine-model results for both years are archived under `results/validation/reddit_remap/`.

### Critical field strength

```bash
python scripts/experiments/gamma_critical/run_gamma_critical.py --blocks E,T,H,S --workers 16
python scripts/experiments/gamma_critical/analyze_gamma_critical.py
python scripts/experiments/gamma_critical/fit_relations.py
```

Settings are described in `scripts/experiments/gamma_critical/README.md`. The run-level results, per-condition critical field strengths and the fits of Relations A and B are under `results/validation/gamma_critical/`.

### Synthetic-network experiments

These use the earlier implementation in `src/vtff_legacy/`.

```bash
python scripts/experiments/sweep.py
python scripts/experiments/collect_t0_data.py
python scripts/experiments/bifurcation_sweep/run_bifurcation_sweep.py --n-runs 1000
python scripts/experiments/legacy_reruns/run_legacy_trajectories.py pressure_valve
python scripts/experiments/legacy_reruns/run_legacy_trajectories.py heatmap --gamma 0.05
python scripts/experiments/legacy_reruns/run_sensitivity_trajectories.py
```

`collect_t0_data.py` writes `raw_t0_data.csv` to the working directory. `sweep.py` is configured for the field strength x cognitive rigidity diagram (40 x 50 grid, 20 runs per cell). The field strength x variance threshold diagram uses the same script with `X_PARAM` set to `sigma_th` (60 values from 0.02 to 0.20). Results are under `results/legacy/` and `results/validation/{bifurcation_sweep,legacy_reruns}/`.

### Longitudinal Reddit validation

Place the two SNAP TSV files in `data/raw/reddit/`, then run:

```bash
python scripts/experiments/temporal_validation/calibrate_reddit_universe.py
python scripts/experiments/temporal_validation/run_temporal_validation.py
python scripts/experiments/temporal_validation/quantile_panel_analysis.py
python scripts/experiments/temporal_validation/update_permutation_test.py
python scripts/experiments/temporal_validation/edge_survival_analysis.py
python scripts/experiments/temporal_validation/opinion_window_robustness.py
```

`run_temporal_validation.py` writes the panel checkpoints to `outputs/temporal_validation/checkpoints/`, which the later scripts read; set `VTFF_TEMPORAL_CHECKPOINTS` to use checkpoints stored elsewhere. The reported community-month panel, edge-month panel, clustered regressions, threshold fits, permutation outputs, and robustness branches are archived under `results/validation/temporal/`.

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
