# VTFF Opinion Dynamics

## Overview

This repository contains the implementation and experiment materials for the VTFF opinion-dynamics model.

VTFF stands for **Variance-Triggered Fission and Fusion**. The model studies how external pressure and intra-community variance can drive structural transitions in opinion networks.

The repository includes simulation code, processed experiment inputs, seed-level result matrices, summary tables, and plotting scripts for reproducing the computational experiments.

## Table of Contents

1. Installation
2. Data
3. Usage Instructions
4. Repository Structure
5. Acknowledgements
6. Citation

---

## Installation

### Prerequisites

- Conda
- Python 3.9.25
- Windows 10/11 or Linux

### Setup

```bash
conda create -n vtff_env python=3.9.25
conda activate vtff_env
python -m pip install -r requirements.txt
```

When running scripts from the repository root, add `src` to `PYTHONPATH`.

PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
```

Bash:

```bash
export PYTHONPATH="$PWD/src"
```

---

## Data

Processed VTFF-format inputs are provided under:

```text
data/processed/reddit2015/
data/processed/reddit2016/
data/processed/covid/
```

Seed-level experiment outputs are provided under:

```text
results/matrix/
```

This directory contains the matrix outputs used for the main model comparison and robustness checks, including phase diagrams, size scaling, reconnect ablation, asymmetric signal experiments, initialization controls, and mean/median split-rule controls. The directory is approximately 728 MB.

Compact summary tables are provided under:

```text
results/summary/
```

### Reddit Hyperlink Network

The Reddit experiments use the SNAP Reddit Hyperlink Network. To rebuild the processed Reddit inputs from scratch, download the original SNAP files from:

https://snap.stanford.edu/data/soc-RedditHyperlinks.html

Relevant SNAP files:

```text
soc-redditHyperlinks-body.tsv
soc-redditHyperlinks-title.tsv
```

### COVID Vaccine Stance Data

The COVID experiment is based on the public `covid-vax-stance` dataset:

https://github.com/sohampoddar26/covid-vax-stance

The conversion script is provided at:

```text
scripts/data/prepare_covid_for_vtff.py
```

---

## Usage Instructions

### Running the Main Experiment Matrix

```bash
python -m scripts.experiments.run_experiment_matrix --all
```

### Running Robustness and Appendix Experiments

```bash
python -m scripts.experiments.run_fission_phase_diagram
python -m scripts.experiments.run_split_negative_controls
python -m scripts.experiments.run_reconnect_ablation
python -m scripts.experiments.run_asymmetric_signal
python -m scripts.experiments.run_size_scaling
```

### Running the High-Resolution Parameter Sweep

```bash
python -m scripts.experiments.sweep
```

The sweep script runs a `lambda_tanh x gamma` grid with repeated simulations and may take many hours depending on CPU resources.

### Generating Figures

```bash
python -m scripts.figures.plot_results_final
python -m scripts.figures.plot_appendix_figures
python -m scripts.figures.plot_phase_diagram
```

The plotting scripts read from `results/matrix/` and `results/summary/` by default. Legacy plotting scripts are kept under `scripts/figures/legacy/` for tracing earlier synthetic-network figure panels.

---

## Repository Structure

```text
VTFF-opinion-dynamics/
+-- README.md
+-- requirements.txt
+-- data/
|   +-- covid/                         # Notes for the COVID data source
|   +-- reddit/                        # Notes for the SNAP Reddit data source
|   +-- processed/                     # Processed VTFF-format inputs
+-- docs/
|   +-- PRE_RELEASE_NOTES.md           # Public-release checklist
+-- results/
|   +-- matrix/                        # Seed-level experiment matrices
|   +-- summary/                       # Summary tables for analysis and plotting
|   +-- legacy/                        # Selected legacy intermediate outputs
+-- scripts/
|   +-- data/                          # Data preprocessing scripts
|   +-- experiments/                   # Simulation and sweep scripts
|   +-- figures/                       # Figure-generation scripts
+-- src/
    +-- vtff/                          # Current VTFF model and baselines
    +-- vtff_legacy/                   # Legacy synthetic-network implementation
```

---

## Acknowledgements

We acknowledge the SNAP Reddit Hyperlink Network and the `covid-vax-stance` repository for the public data resources used in this study.

---

## Citation

A citation entry will be added after the manuscript is publicly available.
