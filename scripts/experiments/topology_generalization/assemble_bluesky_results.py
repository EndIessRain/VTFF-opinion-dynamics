"""Final-round table assembly that never launches simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MODELS = ("Baumann", "DW", "FJ", "HK", "HN", "KB", "Sasahara", "Sasahara+field", "VTFF")


def update_master_with_backbone_stop(
    old: pd.DataFrame,
    models: list[str] | tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    result = old.copy()
    result.loc[result["dataset"].eq("bluesky2024"), "dataset"] = "bluesky2024_dense"
    result = result[~result["dataset"].eq("bluesky2024_backbone")].copy()
    rows = []
    for model in models:
        rows.append({
            "model": model,
            "dataset": "bluesky2024_backbone",
            "config": "not_run_construction_gate",
            "n_seeds": 0,
            "source": "backbone_construction_stop",
            "status": "skipped",
            "note": (
            "Weight-threshold scan and top-k=12 fallback failed the prespecified "
                "mean-degree [6,16] plus stance-coverage >=60% gate; no simulation run."
            ),
        })
    result = pd.concat([result, pd.DataFrame(rows)], ignore_index=True, sort=False)
    keys = result[["dataset", "model"]]
    if keys.duplicated().any():
        raise ValueError("duplicate dataset/model rows after initial merge")
    return result.sort_values(["dataset", "model"], kind="stable").reset_index(drop=True)


def update_master_with_backbone_results(
    old: pd.DataFrame,
    backbone: pd.DataFrame,
) -> pd.DataFrame:
    """Replace stopped construction rows with final backbone aggregates."""
    result = old.copy()
    result.loc[result["dataset"].eq("bluesky2024"), "dataset"] = "bluesky2024_dense"
    result = result[~result["dataset"].eq("bluesky2024_backbone")].copy()
    main = backbone[backbone["dataset"].eq("bluesky2024_backbone")].copy()
    if main.empty:
        raise ValueError("matrix contains no bluesky2024_backbone rows")
    result = pd.concat([result, main], ignore_index=True, sort=False)
    if result[["dataset", "model"]].duplicated().any():
        raise ValueError("duplicate dataset/model rows after final merge")
    return result.sort_values(["dataset", "model"], kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone-results", type=Path)
    args = parser.parse_args()
    old = pd.read_csv(args.input)
    result = (
        update_master_with_backbone_results(old, pd.read_csv(args.backbone_results))
        if args.backbone_results is not None
        else update_master_with_backbone_stop(old)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.groupby(["dataset", "status"]).size().to_string())


if __name__ == "__main__":
    main()
