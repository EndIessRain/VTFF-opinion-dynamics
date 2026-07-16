"""Hartigan dip-test helpers for terminal opinion snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from diptest import diptest


def dip_metrics(values: np.ndarray) -> dict[str, float]:
    """Return Hartigan's dip statistic and p-value for finite 1-D values."""
    x = np.asarray(values, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    if len(x) < 4 or np.ptp(x) <= 1e-15:
        return {"dip_statistic": 0.0, "dip_pvalue": 1.0}
    statistic, pvalue = diptest(np.sort(x))
    return {"dip_statistic": float(statistic), "dip_pvalue": float(pvalue)}


def npz_dip_table(path: Path | str) -> pd.DataFrame:
    """Compute dip metrics for every named vector in a compressed NPZ."""
    rows: list[dict[str, float | int | str]] = []
    with np.load(Path(path), allow_pickle=False) as store:
        for key in sorted(store.files):
            values = np.asarray(store[key], dtype=float).reshape(-1)
            row: dict[str, float | int | str] = {"snapshot": key, "n": int(np.isfinite(values).sum())}
            row.update(dip_metrics(values))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    table = npz_dip_table(args.input_npz)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_csv, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
