"""Run additional quantile branches and the field-augmented Sasahara matrix."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


FIELD_GAMMA = {
    # Match the VTFF main-matrix calibration actually used for the four old
    # datasets. Covid is the exact density-normalised value 0.35*(6/8).
    "reddit2016": 0.55,
    "reddit2015": 0.40,
    "covid": 0.2625,
    "synthetic_hk": 0.30,
}
P_MEDIA = 0.4
LAMBDA_TANH = 5.0
T_STEPS = 500


def validated_workers(value: int) -> int:
    if int(value) < 1:
        raise ValueError("workers must be positive")
    return min(int(value), 16)


def quantile_branch_configurations() -> list[dict[str, object]]:
    return [
        {"name": "quantile_monthly_leiden", "mapping": "quantile"},
        {"name": "quantile_bimonthly_leiden", "mapping": "quantile", "slice_months": 2},
        {"name": "quantile_quarterly_leiden", "mapping": "quantile", "slice_months": 3},
        {"name": "quantile_monthly_louvain", "mapping": "quantile", "community_method": "louvain"},
    ]


def field_jobs(datasets: list[str]) -> list[tuple[str, int]]:
    return [(dataset, seed) for dataset in datasets for seed in range(20)]


def _quantile_worker(core_root: str, event_checkpoint: str, universe: set[str], config: dict):
    temporal_dir = Path(core_root) / "scripts" / "experiments" / "temporal_validation"
    sys.path.insert(0, str(temporal_dir))
    from run_temporal_validation import _robust_worker_from_checkpoint

    return _robust_worker_from_checkpoint(event_checkpoint, universe, config)


def run_quantile_branches(core_root: Path, repo_root: Path, out_csv: Path, workers: int = 4) -> pd.DataFrame:
    nodes = pd.read_csv(repo_root / "data" / "processed" / "reddit2016" / "nodes.csv")
    universe = set(nodes["node"].astype(str).str.lower())
    checkpoint = repo_root / "outputs" / "temporal_validation" / "checkpoints" / "fixed_universe_events.pkl"
    configs = quantile_branch_configurations()
    frames: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=min(validated_workers(workers), len(configs))) as pool:
        futures = {
            pool.submit(_quantile_worker, str(core_root), str(checkpoint), universe, config): config
            for config in configs
        }
        for future in as_completed(futures):
            name, frame, meta = future.result()
            if meta["status"] != "ok":
                raise RuntimeError(f"{name} failed: {meta['error']}")
            frame.insert(1, "panel_rows", int(meta["panel_rows"]))
            frame.insert(2, "runtime_seconds", float(meta["runtime_seconds"]))
            frames.append(frame)
    result = pd.concat(frames, ignore_index=True).sort_values(["branch", "outcome", "model"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_csv, index=False)
    return result


def _field_worker(job: tuple[str, int, str, str]) -> dict:
    dataset, seed, core_root, data_root = job
    baseline_dir = Path(core_root) / "scripts" / "experiments" / "extended_baselines"
    sys.path.insert(0, str(baseline_dir))
    sys.path.insert(0, str(Path(core_root) / "scripts" / "experiments" / "bluesky"))
    import datasets as ds
    import metrics as mx
    from dip_patch import dip_metrics
    from sasahara import SasaharaModel

    started = time.perf_counter()
    graph, x0, stubbornness = ds.load(dataset, seed=seed, data_root=Path(data_root))
    if dataset == "synthetic_hk":
        omega = np.random.default_rng(seed + 10_000).beta(2, 2, len(x0))
    else:
        omega = pd.read_csv(Path(data_root) / dataset / "nodes.csv")["Omega"].to_numpy(float)
    model = SasaharaModel(graph, 2.0 * x0 - 1.0, epsilon=0.3, q=0.1,
                          mode="random", mu=0.5, seed=seed)
    rng = np.random.default_rng(seed + 777)
    gamma = FIELD_GAMMA[dataset]
    for _ in range(T_STEPS):
        model.step()
        unit = (model.opinions + 1.0) / 2.0
        exposed = rng.random(len(unit)) < P_MEDIA
        signal = np.where(rng.random(len(unit)) < 0.5, 0.1, 0.9)
        distance = np.abs(unit - signal)
        delta = gamma * (signal - unit) * (1.0 - stubbornness) * np.tanh(
            LAMBDA_TANH * (omega - distance)
        )
        unit = np.clip(unit + np.where(exposed, delta, 0.0), 0.0, 1.0)
        model.opinions = 2.0 * unit - 1.0
    terminal = (np.clip(model.opinions, -1.0, 1.0) + 1.0) / 2.0
    row = {
        "model": "Sasahara+field", "dataset": dataset, "seed": seed,
        "config": json.dumps({"epsilon": 0.3, "mode": "random", "q": 0.1}, sort_keys=True),
        "gamma": gamma, "t0_rewire_5pct": model.t0_five_percent,
        "cumulative_rewires": model.cumulative_rewires,
        "runtime_s": round(time.perf_counter() - started, 3),
    }
    row.update(mx.terminal_metrics(model.graph, x_unit=terminal))
    row.update(mx.initial_metrics(graph, x0))
    row.update(dip_metrics(terminal))
    return row


def _existing_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    return set(zip(frame["dataset"].astype(str), frame["seed"].astype(int)))


def run_field_matrix(core_root: Path, data_root: Path, out_csv: Path,
                     datasets: list[str], workers: int = 16) -> pd.DataFrame:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = _existing_keys(out_csv)
    jobs = [(*job, str(core_root), str(data_root)) for job in field_jobs(datasets) if job not in done]
    if jobs:
        with ProcessPoolExecutor(max_workers=validated_workers(workers)) as pool:
            for row in pool.map(_field_worker, jobs, chunksize=1):
                pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
                print(f"field done {row['dataset']} seed={row['seed']} runtime={row['runtime_s']}", flush=True)
    return pd.read_csv(out_csv).sort_values(["dataset", "seed"])


def main() -> None:
    default_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-root", type=Path, default=default_root)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--phase", choices=["branches", "field", "all"], default="all")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--datasets", nargs="*", default=list(FIELD_GAMMA))
    args = parser.parse_args()
    out = args.repo_root / "outputs" / "extended_validation"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.phase in ("branches", "all"):
        result = run_quantile_branches(args.core_root, args.repo_root,
                                       out / "branch_quantile_extra.csv", args.workers)
        print(result.groupby("branch")["panel_rows"].first().to_string())
    if args.phase in ("field", "all"):
        result = run_field_matrix(args.core_root, args.repo_root / "data" / "processed",
                                  out / "field_augmented_full.csv", args.datasets, args.workers)
        print(result.groupby("dataset").size().to_string())


if __name__ == "__main__":
    main()
