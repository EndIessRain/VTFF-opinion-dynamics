# VTFF Opinion Dynamics

Code, processed inputs and numerical source data for the manuscript "Cognitive pressure drives structural phase transitions in opinion networks", which introduces the Variance-Triggered Fission and Fusion (VTFF) model.

VTFF links within-community opinion variance to discrete structural fission: when the opinion variance of a community exceeds a threshold, the community splits along its opinion divide and ties are rewired within each side. This repository contains everything needed to rerun the simulations and analyses, recompute every number reported in the main text and the Supplementary Information, and redraw every data figure:

- the VTFF model and the eight baseline models;
- the nine-model comparison on Reddit 2016, Reddit 2015 (control), COVID-19, Bluesky and synthetic networks, and on six further topologies;
- the synthetic-network experiments (phase diagrams, first-fission scaling, bifurcation, no-fission control), the critical-field scan and the robustness analyses;
- the longitudinal Reddit analysis (2014-2017);
- the scenario-based behavioural experiment (anonymized human responses and AI-generated questionnaires);
- the statistics and tables of the Supplementary Information, and the plotting code of all data figures.

## Installation

The archived results were produced with two Python environments. Sections marked (py311) below used Python 3.11, the others vtff_env; `figures/paper/make_all.py` lists the environment of each figure.

**vtff_env** (Python 3.9.25; most simulations and analyses). Versions are pinned in `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate vtff_env
```

Do not install `python-louvain` in this environment. `src/vtff/classical_models.py` uses it when it is present and otherwise measures communities as connected components; the results produced in this environment were obtained without it.

**py311** (Python 3.11.9; the runs with the common Reddit opinion mapping, the statistics of the Supplementary Information and part of the figures). Versions are pinned in `requirements-py311.txt`.

```bash
python -m venv .venv-py311
.venv-py311\Scripts\activate          # Windows; on Linux/macOS: source .venv-py311/bin/activate
pip install -r requirements-py311.txt
```

The two environments are not interchangeable for exact reproduction: HN's rewiring order differs between them, and the statistics scripts print NumPy scalars differently. Reruns in the other environment give the same conclusions but not bit-identical files.

Run all commands from the repository root, with `src` importable:

```powershell
$env:PYTHONPATH = "$PWD;$PWD\src"      # PowerShell
```

```bash
export PYTHONPATH="$PWD:$PWD/src"      # Bash
```

## Repository layout

```text
src/vtff/                     VTFF and baseline-model implementations
src/vtff_legacy/              Earlier VTFF implementation used for the synthetic-network experiments
data/processed/               Analysis-ready network inputs
data/survey/                  Anonymized responses of the behavioural experiment
scripts/data/                 Data preparation
scripts/experiments/          Simulation and validation runners
scripts/paper_stats/          Statistics and LaTeX tables of the Supplementary Information
figures/paper/, figures/style/  Plotting code of all data figures
results/matrix/               Seed-level trajectories of the main simulation matrix
results/summary/              Compact summary tables
results/legacy/               Results of the earlier implementation (synthetic networks)
results/validation/           Source data of the validation and robustness analyses
results/paper_stats/          Output of scripts/paper_stats (statistics and tables)
docs/REPRODUCIBILITY.md       Claim-to-code and claim-to-data map of the validation analyses
```

`outputs/` is a local scratch directory for logs, checkpoints and resumable runs and is not tracked. Runners write there by default; the archived tables were copied to `results/` after checking schemas, seed counts and the values reported in the paper.

## Figures and tables of the paper

All data figures are redrawn by

```bash
python figures/paper/make_all.py --env vtff_env    # in vtff_env
python figures/paper/make_all.py --env py311       # in py311
```

which writes `figures/paper/output/<name>.{pdf,png,sources.json}`. Each figure is reproduced pixel for pixel in the environment listed; the `sources.json` file next to each figure lists the files it read.

| Paper | Script (`figures/paper/`) | Env | Source data |
|---|---|---|---|
| Fig. 1 | schematic, drawn by hand | | |
| Fig. 2 | `fig_opinion_kde.py` | vtff_env | `data/processed/reddit2016/`, `results/matrix/reddit2016_*`, `results/validation/fission_robustness/trajectories_pcut1_seeds0-19/`, `results/validation/extended_baselines/terminal_opinions_*.npz` |
| Fig. 3 | `fig_gl_variance.py` | vtff_env | `results/matrix/reddit2016_*`, `results/validation/fission_robustness/`, `results/validation/reddit_remap/aggregate.csv`, `results/validation/bluesky/merged_master_table.csv` |
| Fig. 4 | `fig_network_snapshots.py` | vtff_env | `results/legacy/network_snapshots_gamma035/` |
| Fig. 5 | `fig_si_critical_field.py` | py311 | `results/validation/gamma_critical/`, `results/summary/phase_diagram_results.csv` |
| Fig. 6 | `fig_topology_synthetic.py` | vtff_env | `results/validation/topology_synthetic/` |
| Fig. 7 | `fig_split_rules.py` | vtff_env | `results/summary/split_negative_controls.csv` |
| Fig. 8 | `fig_robustness_main.py` | vtff_env | `results/validation/fission_robustness/`, `results/summary/{reconnect_ablation,asymmetric_signal,size_scaling}_results.csv`, `results/matrix/synthetic_hk_VTFF_init*` |
| Fig. 9 | `fig_phase_diagrams.py` | vtff_env | `results/legacy/phase_sweep/` |
| Fig. 10 | `fig_scaling_dynamics.py` | vtff_env | `results/legacy/phase_sweep/raw_t0_data.csv`, `results/legacy/fig4_scaling/` |
| Fig. 11 | `fig_bifurcation_hk.py` | py311 | `results/validation/hk_rerun_3_6/bifurcation_*` |
| Fig. 12 | `fig_pressure_valve_hk.py` | py311 | `results/validation/hk_rerun_3_6/valve_trajectories.csv` |
| Fig. 13 | `fig_empirical_temporal.py` | py311 | `results/validation/temporal/` |
| Table 1 | | | `results/validation/bluesky/merged_master_table.csv`, `results/validation/reddit_remap/`; same as `results/paper_stats/tables/tab_master.tex` |
| Table 2 | | | `results/validation/topology_synthetic/four_signature_checklist.csv`, `results/validation/topology_generalization/`; same as `results/paper_stats/tables/tab_topology.tex` |

Supplementary figures: `fig_opinion_heatmaps.py`, `fig_si_kde_grid.py` (vtff_env), `fig_si_fission_rules.py`, `fig_si_sensitivity.py`, `fig_si_robustness.py`, `fig_si_legacy.py` (variance fits) and `fig_si_survey.py` (py311); see `make_all.py` for the environment of each. Supplementary tables are written by `scripts/paper_stats/make_tables.py` (below).

## Data

Analysis-ready node and edge tables are provided for Reddit 2015, Reddit 2016 (original inputs and the common-mapping versions `reddit2015_remap/`, `reddit2016_remap/`), COVID-19 vaccine discourse, the dense and backbone Bluesky constructions, and the three topology-generalisation networks. Schemas and provenance notes are in `data/processed/README.md`.

Raw third-party files are not redistributed; they are available from the original sources:

- Reddit hyperlink data: [SNAP Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html)
- COVID-19 vaccine stance data: [covid-vax-stance](https://github.com/sohampoddar26/covid-vax-stance)
- Bluesky election interactions and stance labels: [POLITISKY24](https://doi.org/10.18653/v1/2025.findings-emnlp.1198) (dataset: [Zenodo 10.5281/zenodo.15616911](https://doi.org/10.5281/zenodo.15616911), CC BY 4.0)
- Topology benchmarks: source URLs and checks are recorded in `scripts/experiments/topology_generalization/topologies.py`

The Bluesky tables use remapped node identifiers and contain no handles, profile text, posts or mappings back to accounts.

The behavioural experiment is described in `data/survey/README.md`: the human responses are provided without the personal fields of the survey-platform export (IP address, submission time, source).

## Reproducing the analyses

### Main simulation matrix (vtff_env)

VTFF, DW, HK, HN and KB on Reddit 2016, COVID-19 and the Holme-Kim synthetic network, 20 seeds and 500 steps each:

```bash
python scripts/experiments/run_experiment_matrix.py --all --parallel 16
python scripts/experiments/run_experiment_matrix.py --dataset synthetic_hk --model VTFF --init uniform
python scripts/experiments/run_experiment_matrix.py --dataset synthetic_hk --model VTFF --init bimodal
python scripts/experiments/run_experiment_matrix.py --dataset synthetic_hk --model VTFF --split median
python scripts/experiments/run_experiment_matrix.py --dataset reddit2016 --model VTFF --split median
```

Seed-level trajectories are under `results/matrix/<dataset>_<model>/seed*.csv` (file `seed{k}` uses random seed 42 + k). The split-rule controls (k-means, median, random, degree, Louvain) are run with `scripts/experiments/run_split_negative_controls.py`; the archived table is `results/summary/split_negative_controls.csv`.

The VTFF trajectories behind the Reddit 2016 and synthetic-network numbers of the main text (complete cutting, seeds 0-19) are recorded by

```bash
python scripts/experiments/fission_robustness/record_trajectories_seeds0_19.py --workers 20
```

and archived in `results/validation/fission_robustness/trajectories_pcut1_seeds0-19/`; their final values equal the `p_cut = 1` rows of `partial_cut_sweep.csv`.

### Reddit 2015 control and common opinion mapping (py311)

Both years use one opinion mapping fitted on Reddit 2016:

```bash
python scripts/data/remap_reddit_opinions.py
python scripts/experiments/reddit_remap/run_reddit_remap_formal.py --workers 16
```

HN was first run with 10 seeds on these inputs and on the Bluesky backbone and was topped up to 20 seeds with `scripts/experiments/hn_topup/run_hn_topup.py` (part `reddit` in py311, part `bluesky` in vtff_env; see the script header). The nine-model results for both years are archived under `results/validation/reddit_remap/`.

### Critical field strength

```bash
python scripts/experiments/gamma_critical/run_gamma_critical.py --blocks E,T,H,S --workers 16
python scripts/experiments/gamma_critical/analyze_gamma_critical.py
python scripts/experiments/gamma_critical/fit_relations.py
```

Settings are described in `scripts/experiments/gamma_critical/README.md`. The run-level results, per-condition critical field strengths and the fits of Relations A and B are under `results/validation/gamma_critical/`.

### Synthetic-network experiments

The phase diagrams, first-fission scaling, network snapshots and sensitivity runs use the earlier implementation in `src/vtff_legacy/`:

```bash
python scripts/experiments/sweep.py
python scripts/experiments/collect_t0_data.py
python scripts/experiments/bifurcation_sweep/run_bifurcation_sweep.py --n-runs 1000
python scripts/experiments/legacy_reruns/run_legacy_trajectories.py pressure_valve
python scripts/experiments/legacy_reruns/run_legacy_trajectories.py heatmap --gamma 0.05
python scripts/experiments/legacy_reruns/run_sensitivity_trajectories.py
```

`collect_t0_data.py` writes `raw_t0_data.csv` to the working directory. `sweep.py` is configured for the field strength x cognitive rigidity diagram (40 x 50 grid, 20 runs per cell). The field strength x variance threshold diagram uses the same script with `X_PARAM` set to `sigma_th` (60 values from 0.02 to 0.20). Results are under `results/legacy/` and `results/validation/{bifurcation_sweep,legacy_reruns}/`.

The bifurcation (Fig. 11), the no-fission control (Fig. 12) and the critical field strength of this setting were rerun on Holme-Kim networks with the current model and the main-experiment settings:

```bash
python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py gamma50 --seeds 40
python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py bifurcation --gamma 0.185 --n-runs 1000
python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py valve
python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py phase --repeats 20
```

Results and the exact settings (`*_config.json`) are in `results/validation/hk_rerun_3_6/`.

### Synthetic topologies (vtff_env)

Nine models on Holme-Kim, Barabasi-Albert, Erdos-Renyi and Watts-Strogatz networks (N = 1000, mean degree about 8, 20 newly generated networks per type):

```bash
python -m scripts.experiments.topology_generalization.run_synthetic_topology_matrix --workers 16
```

Results are in `results/validation/topology_synthetic/` (`RESULTS.md` summarizes them).

### Independent real topologies

```bash
python scripts/experiments/topology_generalization/topologies.py --help
python -m scripts.experiments.topology_generalization.run_topology_matrix
```

Processed topology inputs and the full nine-model results are under `data/processed/topology_generalization/` and `results/validation/topology_generalization/`.

### Bluesky dense graph and backbone

The processed dense and backbone inputs are already provided. To reconstruct them from the POLITISKY24 parquet files, use `build_bluesky.py` and the construction-only backbone rule:

```bash
python scripts/experiments/bluesky/build_bluesky.py --help
python scripts/experiments/topology_generalization/backbone.py --help
python -m scripts.experiments.topology_generalization.run_bluesky_backbone_matrix --phase all
```

Dense-graph, backbone, like-inclusive robustness, construction metadata (including `construction_report_backbone.md`) and seed-level matrices are under `results/validation/bluesky/`.

### Fission-rule robustness

```bash
python scripts/experiments/fission_robustness/run_fission_robustness.py
python scripts/experiments/fission_robustness/run_fission_diagnostics.py
```

Partial edge cutting, the full-cut anchor comparison and silhouette-selected cluster-number results are under `results/validation/fission_robustness/`.

### Extended baselines

```bash
python scripts/experiments/extended_baselines/run_extended_baselines.py --phase all
python scripts/experiments/extended_baselines/assemble_baseline_results.py
python scripts/experiments/bluesky/run_extended_validation.py --phase field
```

The implementations cover Friedkin-Johnsen, the static-network Baumann adaptation, Sasahara and the field-augmented Sasahara variant. Grid-selection and seed-level result tables are under `results/validation/extended_baselines/`.

### Longitudinal Reddit analysis

Place the two SNAP TSV files in `data/raw/reddit/`, then run:

```bash
python scripts/experiments/temporal_validation/calibrate_reddit_universe.py
python scripts/experiments/temporal_validation/run_temporal_validation.py
python scripts/experiments/temporal_validation/quantile_panel_analysis.py
python scripts/experiments/temporal_validation/update_permutation_test.py
python scripts/experiments/temporal_validation/edge_survival_analysis.py
python scripts/experiments/temporal_validation/opinion_window_robustness.py
```

`run_temporal_validation.py` writes the panel checkpoints to `outputs/temporal_validation/checkpoints/`, which the later scripts read; set `VTFF_TEMPORAL_CHECKPOINTS` to use checkpoints stored elsewhere. The community-month panel, edge-month panel, clustered regressions, threshold fits, permutation outputs and robustness branches are archived under `results/validation/temporal/`.

### Scenario-based behavioural experiment

The questionnaire materials (Chinese original, three escalation levels; the human questionnaire used the extreme level) were generated by `scripts/experiments/survey_validation/export_wjx_v4.py` and are in `scripts/experiments/survey_validation/results_v4/人类问卷/`. The AI participants were generated with DeepSeek (`deepseek-chat`, temperature 1.3):

```bash
export DEEPSEEK_API_KEY=...          # never hard-coded
python scripts/experiments/survey_validation/run_survey_variant0.py --n 200
```

The generated questionnaires are archived as `results_v4_variant0/survey_results_v4_variant0.json` (the batch analysed in the paper) and `results_v4/survey_results_v4.json` (an earlier batch with five versions of the group chat). The human responses are in `data/survey/`.

### Statistics and tables of the Supplementary Information (py311)

```bash
python scripts/paper_stats/stats_batch3.py        # rewiring ablation, asymmetric signals
python scripts/paper_stats/stats_batch4.py        # critical field strength: bootstrap, variance fits
python scripts/paper_stats/stats_batch5.py        # behavioural experiment
python scripts/paper_stats/stats_batch6.py        # longitudinal Reddit analysis
python scripts/paper_stats/stats_remap2016.py     # Reddit 2016 with the common mapping
python scripts/paper_stats/check_circular_perm.py
python scripts/paper_stats/check_gl_definition.py
python scripts/paper_stats/make_tables.py         # LaTeX tables of the Supplementary Information
```

Outputs go to `results/paper_stats/` (tables in `results/paper_stats/tables/`); the archived files are the ones reported in the paper. `make_tables.py` reads the outputs of the statistics scripts, so run it last.

## Interpretation boundaries

The longitudinal Reddit results are observational associations, not causal identification. The network-level lead-lag test is inconclusive with 39 monthly observations and is retained as such. The Bluesky backbone provides partial rather than complete support for the prespecified signature set. Null and failed checks are included in the source tables rather than filtered out.

## License and citation

The code is released under the MIT License (`LICENSE`). A citation for the manuscript will be added when it is available. Please also cite the original data sources listed above.
