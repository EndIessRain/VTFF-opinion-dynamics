# Critical field strength scan

## Question

How strong must the external signal be (the critical field strength) for a network to undergo fission within 500 steps, and how does this value depend on the initial opinion variance V0, network structure, the shape of the opinion distribution, homophily, the variance threshold and system size?

All simulations call the VTFF model in `src/vtff/model_v3_realdata.py` with the parameters of the main simulation matrix (p_media = 0.4, λ = 5, σ²_th = 0.07, ε = 0.5, μ = 0.3, check interval 10, 500 steps). A run counts as "fission" if its first fission occurs within 500 steps.

## Condition blocks (`--blocks`)

| Block | What varies | Conditions |
|---|---|---|
| E | Empirical inputs as they are: Reddit 2015 (common mapping), Reddit 2016, Reddit 2015 with the original mapping (control), COVID-19, Bluesky backbone | 5 |
| T | Network structure × V0. Normal opinions placed at random. Networks: Holme-Kim (mean degree 4, 8, 16, 32), ER, WS and six empirical networks | 72 |
| D | Distribution shape at equal V0: two groups 50/50, two groups 80/20, mean shifted to 0.35 | 12 |
| H | Homophily: similar opinions placed on neighbouring nodes (ordering by the Fiedler vector), strength 0.5 / 0.8 / 1.0 | 9 |
| S | Variance threshold σ²_th = 0.05 / 0.09 / 0.11, to test whether the critical value depends on V0 or on V0/σ²_th | 12 |
| N | System size N = 500 / 2000 | 6 |

## Two-stage scan

1. **Stage 1**: a coarse grid for every condition, γ from 0.05 to 1.20 in steps of 0.05, 4 seeds per γ.
2. **Stage 2**: the script refines each condition around its transition, in steps of 0.01, 12 seeds per γ.

A run stops at its first fission, so runs above the critical value are short.

## Running

From the repository root:

```bash
# 1) workload only
python scripts/experiments/gamma_critical/run_gamma_critical.py --workers 20 --dry-run
# 2) full run (stage 2 follows stage 1 automatically)
python scripts/experiments/gamma_critical/run_gamma_critical.py --workers 20
# 3) analysis
python scripts/experiments/gamma_critical/analyze_gamma_critical.py
python scripts/experiments/gamma_critical/fit_relations.py
```

- **Resuming**: run the same command again; finished runs in `outputs/gamma_critical/runs.csv` are skipped.
- **Quick look**: `--blocks E,T --quick` (fewer seeds, stage-2 step 0.02); a later run without `--quick` adds only the missing seeds.
- **Subset of networks**: e.g. `--networks hk_k4,hk_k8,hk_k16,hk_k32`.
- **Run time**: one run with N = 1000 and 500 steps takes about 15 s on one core. Stage 1 of all blocks takes at most about 4.7 h on 20 cores (early stopping after fission usually halves this); stage 2 takes about as long.

## Output

Runs write to `outputs/gamma_critical/` (not tracked). The archived results used in the paper are in `results/validation/gamma_critical/`:

- `runs.csv`: one row per run (γ, seed, V0, fission or not, t0, maximum and plateau of the pre-fission variance)
- `condition_features.csv`: network and opinion features of each condition (V0, mean degree, clustering, coefficient of variation of degree, opinion assortativity, skewness, share of intermediate opinions, means of S and Ω)
- `analysis/gamma_c_table.csv`: γ50 of each condition (γ at which the probability of fission is 0.5, with 95% bootstrap interval) and transition width
- `analysis/fits.txt`, `analysis/per_network_V0_fits.csv`, `analysis/relation_fits.csv`: the fits, including Relations A and B of the paper
- `run_config.json`: settings of the scan

`--horizon 300` recomputes the outcomes with a 300-step observation period from the stored runs, without new simulations.
