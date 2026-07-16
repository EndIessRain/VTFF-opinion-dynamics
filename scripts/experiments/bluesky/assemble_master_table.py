"""Assemble the five-dataset by nine-model master table.

Legacy VTFF/DW/HK/HN/KB rows are recomputed from the already existing
per-seed CSV files.  This module never launches a simulation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = ("reddit2016", "reddit2015", "covid", "synthetic_hk")
LEGACY_MODELS = ("VTFF", "DW", "HK", "HN", "KB")
RUN_METRICS = (
    "gl_ratio_components",
    "gl_ratio_meso",
    "global_variance",
    "local_variance_components",
    "local_variance_meso",
    "louvain_modularity",
    "n_communities",
    "n_meso_communities",
    "centrist_mass_025_075",
    "centrist_mass_040_060",
    "centrist_mass_relative",
    "sarle_bimodality",
    "kde_n_peaks",
    "opinion_assortativity",
    "cross_opinion_edge_fraction",
    "t0_rewire_5pct",
    "cumulative_rewires",
    "dip_statistic",
    "dip_pvalue",
)
INIT_METRICS = (
    "init_centrist_mass_040_060",
    "init_centrist_mass_relative",
    "init_global_variance",
)


def aggregate_run_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed terminal rows using the common result schema."""
    rows: list[dict[str, object]] = []
    group_cols = ["model", "dataset", "config"]
    for (model, dataset, config), group in frame.groupby(group_cols, dropna=False):
        row: dict[str, object] = {
            "model": model,
            "dataset": dataset,
            "config": config,
            "n_seeds": int(len(group)),
        }
        for metric in RUN_METRICS:
            if metric in group:
                values = pd.to_numeric(group[metric], errors="coerce")
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_sd"] = (
                    float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
                )
        if {"kde_n_peaks", "sarle_bimodality"}.issubset(group.columns):
            row["bimodal_rate"] = float(
                ((group["kde_n_peaks"] >= 2) & (group["sarle_bimodality"] > 0.555)).mean()
            )
        for metric in INIT_METRICS:
            if metric in group:
                row[metric] = float(pd.to_numeric(group[metric], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _legacy_folder(matrix_root: Path, dataset: str, model: str) -> Path:
    return matrix_root / f"{dataset}_{model}"


def legacy_rows(matrix_root: Path) -> pd.DataFrame:
    """Read existing legacy seed files and produce 20 aggregate rows."""
    rows: list[dict[str, object]] = []
    numeric_columns = [
        "step",
        "global_variance",
        "local_variance",
        "n_communities",
    ]
    for dataset in DATASETS:
        for model in LEGACY_MODELS:
            seed_rows: list[dict[str, float]] = []
            folder = _legacy_folder(matrix_root, dataset, model)
            for path in sorted(folder.glob("seed*.csv")):
                data = pd.read_csv(path, usecols=lambda column: column in numeric_columns)
                if data.empty:
                    continue
                final = data.loc[data["step"].eq(500)]
                terminal = final.iloc[-1] if not final.empty else data.iloc[-1]
                initial = data.iloc[0]
                global_variance = float(terminal["global_variance"])
                local_variance = float(terminal["local_variance"])
                seed_rows.append(
                    {
                        "global_variance": global_variance,
                        "local_variance_components": local_variance,
                        "gl_ratio_components": (
                            global_variance / local_variance
                            if local_variance > 1e-10
                            else np.nan
                        ),
                        "n_communities": float(terminal["n_communities"]),
                        "init_global_variance": float(initial["global_variance"]),
                    }
                )
            seed_frame = pd.DataFrame(seed_rows)
            if seed_frame.empty:
                raise FileNotFoundError(f"No usable legacy seeds in {folder}")
            row: dict[str, object] = {
                "model": model,
                "dataset": dataset,
                "config": "legacy_existing_T500",
                "n_seeds": int(len(seed_frame)),
                "source": "existing_raw_matrix",
                "status": "ok",
                "note": "Re-aggregated only; simulations were not rerun.",
            }
            for metric in (
                "global_variance",
                "local_variance_components",
                "gl_ratio_components",
                "n_communities",
            ):
                row[f"{metric}_mean"] = float(seed_frame[metric].mean())
                row[f"{metric}_sd"] = float(seed_frame[metric].std(ddof=1))
            row["init_global_variance"] = float(seed_frame["init_global_variance"].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _tag(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    tagged = frame.copy()
    tagged["source"] = source
    tagged["status"] = "ok"
    tagged["note"] = ""
    return tagged


def assemble(
    matrix_root: Path,
    baseline_csv: Path,
    field_runs_csv: Path,
    bluesky_csv: Path,
) -> pd.DataFrame:
    legacy = legacy_rows(matrix_root)
    baselines = _tag(pd.read_csv(baseline_csv), "extended_baseline_table")
    field = _tag(aggregate_run_frame(pd.read_csv(field_runs_csv)), "field_augmented_runs")
    bluesky = _tag(pd.read_csv(bluesky_csv), "bluesky_model_matrix")
    skipped_hn = pd.DataFrame(
        [
            {
                "model": "HN",
                "dataset": "bluesky2024",
                "config": "legacy parameterization",
                "n_seeds": 0,
                "source": "runtime_limit",
                "status": "skipped",
                "note": (
                    "Each seed exceeded 30 CPU-min with no completion; stopped under "
                    "the per-run five-minute complexity rule."
                ),
            }
        ]
    )
    result = pd.concat([legacy, baselines, field, bluesky, skipped_hn], ignore_index=True, sort=False)
    result = result.sort_values(["dataset", "model"], kind="stable").reset_index(drop=True)
    keys = result[["dataset", "model"]]
    if len(result) != 45 or keys.duplicated().any():
        raise ValueError(
            f"Expected 45 unique dataset/model rows, got {len(result)} rows and "
            f"{int(keys.duplicated().sum())} duplicate keys"
        )
    expected_models = set(LEGACY_MODELS) | {"FJ", "Baumann", "Sasahara", "Sasahara+field"}
    if set(result["model"]) != expected_models:
        raise ValueError("Unexpected model coverage")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--baseline-table", type=Path, required=True)
    parser.add_argument("--field-runs", type=Path, required=True)
    parser.add_argument("--bluesky", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = assemble(args.matrix_root, args.baseline_table, args.field_runs, args.bluesky)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.groupby(["dataset", "status"]).size().to_string())


if __name__ == "__main__":
    main()
