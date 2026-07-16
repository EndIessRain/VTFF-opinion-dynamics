"""Bluesky backbone matrices with per-run resource isolation."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
import psutil

try:
    from .run_topology_matrix import (
        INIT_METRICS, METRICS, _kill_tree, _tree_rss,
        atomic_result, collect_results, model_config,
    )
except ImportError:
    from run_topology_matrix import (
        INIT_METRICS, METRICS, _kill_tree, _tree_rss,
        atomic_result, collect_results, model_config,
    )

NON_HN_MODELS = (
    "VTFF", "DW", "HK", "KB", "FJ", "Baumann", "Sasahara",
    "Sasahara+field",
)
LIKE_MODELS = ("VTFF", "Sasahara", "Sasahara+field")
T_STEPS = 500
TIMEOUT_SECONDS = 600


def validated_workers(value: int) -> int:
    if int(value) < 1:
        raise ValueError("workers must be positive")
    return min(int(value), 16)


def _job(
    dataset: str,
    data_dir: str | Path,
    gamma: float,
    model: str,
    seed: int,
) -> dict:
    return {
        "dataset": dataset,
        "data_dir": str(data_dir),
        "gamma": float(gamma),
        "model": model,
        "seed": int(seed),
    }


def build_main_jobs(dataset: str, data_dir: str | Path, gamma: float) -> list[dict]:
    jobs = [
        _job(dataset, data_dir, gamma, model, seed)
        for model in NON_HN_MODELS
        for seed in range(20)
    ]
    jobs.extend(_job(dataset, data_dir, gamma, "HN", seed) for seed in range(10))
    return jobs


def build_like_jobs(dataset: str, data_dir: str | Path, gamma: float) -> list[dict]:
    return [
        _job(dataset, data_dir, gamma, model, seed)
        for model in LIKE_MODELS
        for seed in range(10)
    ]


def job_id(job: dict) -> str:
    model = str(job["model"]).replace("+", "_plus_")
    return f"{job['dataset']}__{model}__seed{int(job['seed']):02d}"


def _load_backbone(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, nx.Graph, np.ndarray, np.ndarray, np.ndarray]:
    root = Path(data_dir)
    nodes = pd.read_csv(root / "nodes.csv")
    edges = pd.read_csv(root / "edges.csv")
    nodes["node"] = nodes["node"].astype(str)
    edges["source"] = edges["source"].astype(str)
    edges["target"] = edges["target"].astype(str)
    index = {node: position for position, node in enumerate(nodes["node"])}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    for source, target, weight in zip(
        edges["source"], edges["target"], edges["weight"]
    ):
        u, v = index.get(source), index.get(target)
        if u is not None and v is not None and u != v:
            graph.add_edge(u, v, weight=float(weight))
    return (
        nodes,
        edges,
        graph,
        nodes["x0"].to_numpy(dtype=float),
        nodes["S"].to_numpy(dtype=float),
        nodes["Omega"].to_numpy(dtype=float),
    )


def run_one(job: dict, core_root: Path, tmp_root: Path) -> dict:
    started = time.perf_counter()
    sys.path.insert(0, str(core_root))
    sys.path.insert(0, str(core_root / "scripts" / "experiments"))
    sys.path.insert(0, str(core_root / "scripts" / "experiments" / "extended_baselines"))
    sys.path.insert(0, str(core_root / "scripts" / "experiments" / "bluesky"))
    import metrics as mx
    from dip_patch import dip_metrics

    dataset = str(job["dataset"])
    model = str(job["model"])
    seed = int(job["seed"])
    gamma = float(job["gamma"])
    data_dir = Path(job["data_dir"])
    nodes, edges, graph, x0, stubbornness, omega = _load_backbone(data_dir)
    terminal_graph = graph
    native_scale = False
    t0 = math.nan
    rewires = math.nan

    if model in ("VTFF", "DW", "HK", "HN", "KB"):
        import run_experiment_matrix as rem

        rem.DATASET_PATHS[dataset] = {
            "nodes": data_dir / "nodes.csv",
            "edges": data_dir / "edges.csv",
        }
        rem.VTFF_PARAMS_BY_DATASET[dataset] = model_config("VTFF", gamma)
        rem.OUTPUT_DIR = tmp_root / job_id(job)
        rem.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if model == "VTFF":
            obj = rem.create_vtff_model(dataset, nodes, edges, seed, "kmeans")
            for _ in range(T_STEPS):
                obj.step(
                    gamma=gamma,
                    p_media=0.4,
                    G_signal=[0.1, 0.9],
                    sigma_th=0.07,
                    lambda_tanh=5.0,
                )
            t0 = (
                float(obj.first_fission_t)
                if obj.first_fission_t is not None
                else math.nan
            )
            rewires = float(getattr(obj, "cumulative_rewires", math.nan))
        else:
            obj = rem.create_classical_model(model, nodes, edges, seed)
            for _ in range(T_STEPS):
                obj.step()
        terminal = np.asarray(obj.opinions, dtype=float)
        terminal_graph = obj.G
    elif model == "FJ":
        from friedkin_johnsen import run_friedkin_johnsen

        result = run_friedkin_johnsen(
            graph, x0, stubbornness, max_steps=T_STEPS
        )
        terminal = np.asarray(result.opinions, dtype=float)
    elif model == "Baumann":
        from run_extended_baselines import _run_baumann_chunked

        terminal, _ = _run_baumann_chunked(
            graph, 2.0 * x0 - 1.0, 0.05, 1.0
        )
        native_scale = True
    else:
        from sasahara import SasaharaModel

        obj = SasaharaModel(
            graph,
            2.0 * x0 - 1.0,
            epsilon=0.3,
            q=0.1,
            mode="random",
            mu=0.5,
            seed=seed,
        )
        field_rng = np.random.default_rng(seed + 777)
        for _ in range(T_STEPS):
            obj.step()
            if model == "Sasahara+field":
                unit = (obj.opinions + 1.0) / 2.0
                exposed = field_rng.random(len(unit)) < 0.4
                signal = np.where(
                    field_rng.random(len(unit)) < 0.5, 0.1, 0.9
                )
                distance = np.abs(unit - signal)
                delta = (
                    gamma
                    * (signal - unit)
                    * (1.0 - stubbornness)
                    * np.tanh(5.0 * (omega - distance))
                )
                unit = np.clip(
                    unit + np.where(exposed, delta, 0.0), 0.0, 1.0
                )
                obj.opinions = 2.0 * unit - 1.0
        terminal = (np.clip(obj.opinions, -1.0, 1.0) + 1.0) / 2.0
        terminal_graph = obj.graph
        t0 = (
            float(obj.t0_five_percent)
            if obj.t0_five_percent is not None
            else math.nan
        )
        rewires = float(obj.cumulative_rewires)

    row = {
        "model": model,
        "dataset": dataset,
        "seed": seed,
        "config": json.dumps(model_config(model, gamma), sort_keys=True),
        "gamma": gamma,
        "sigma2_th": 0.07,
        "status": "ok",
        "runtime_s": round(time.perf_counter() - started, 3),
        "t0_rewire_5pct": t0,
        "cumulative_rewires": rewires,
    }
    if native_scale:
        row.update(mx.terminal_metrics(terminal_graph, x_native=terminal))
    else:
        row.update(mx.terminal_metrics(terminal_graph, x_unit=terminal))
    row.update(mx.initial_metrics(graph, x0))
    row.update(dip_metrics(terminal))
    row["runtime_s"] = round(time.perf_counter() - started, 3)
    return row


def aggregate_runs(frame: pd.DataFrame, jobs: list[dict]) -> pd.DataFrame:
    rows = []
    expected = pd.DataFrame(jobs)
    for (dataset, model), planned in expected.groupby(["dataset", "model"], sort=True):
        group = frame[
            frame["dataset"].eq(dataset) & frame["model"].eq(model)
        ].copy()
        ok = group[group["status"].eq("ok")].copy()
        counts = Counter(group["status"])
        requested = len(planned)
        n_ok = len(ok)
        row = {
            "model": model,
            "dataset": dataset,
            "config": json.dumps(
                model_config(model, float(planned.iloc[0]["gamma"])), sort_keys=True
            ),
            "n_requested": requested,
            "n_seeds": n_ok,
            "n_timeout": counts.get("skipped_timeout_10min", 0),
            "n_memory_skipped": counts.get("skipped_memory_limit", 0),
            "n_error": counts.get("error", 0),
            "status": "ok" if n_ok == requested else ("partial" if n_ok else "skipped"),
            "gamma": float(planned.iloc[0]["gamma"]),
            "source": "bluesky_backbone_v17",
        }
        if n_ok:
            for metric in METRICS:
                if metric not in ok:
                    continue
                values = pd.to_numeric(ok[metric], errors="coerce")
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_sd"] = (
                    float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
                )
            for metric in INIT_METRICS:
                if metric in ok:
                    row[metric] = float(pd.to_numeric(ok[metric], errors="coerce").mean())
            if {"kde_n_peaks", "sarle_bimodality"}.issubset(ok.columns):
                row["bimodal_rate"] = float(
                    (
                        (pd.to_numeric(ok["kde_n_peaks"], errors="coerce") >= 2)
                        & (pd.to_numeric(ok["sarle_bimodality"], errors="coerce") > 0.555)
                    ).mean()
                )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)


def signature_checklist(aggregate: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in aggregate.iterrows():
        available = row.get("n_seeds", 0) > 0 and row.get("status") in {"ok", "partial"}
        gl = float(row.get("gl_ratio_meso_mean", math.nan))
        terminal_variance = float(row.get("global_variance_mean", math.nan))
        initial_variance = float(row.get("init_global_variance", math.nan))
        variance_valid = bool(
            available
            and not any(math.isnan(value) for value in (terminal_variance, initial_variance))
            and terminal_variance >= 0.01
            and terminal_variance >= 1.5 * initial_variance
        )
        sig_gl = bool(available and not math.isnan(gl) and gl >= 5.0 and variance_valid)
        bimodal_rate = float(row.get("bimodal_rate", math.nan))
        sig_bimodal = bool(
            available and not math.isnan(bimodal_rate) and bimodal_rate >= 0.5
        )
        terminal_centrist = float(row.get("centrist_mass_040_060_mean", math.nan))
        initial_centrist = float(row.get("init_centrist_mass_040_060", math.nan))
        sig_vacuum = bool(
            sig_bimodal
            and not any(math.isnan(value) for value in (terminal_centrist, initial_centrist))
            and initial_centrist > 0
            and terminal_centrist <= 0.5 * initial_centrist
        )
        t0_mean = float(row.get("t0_rewire_5pct_mean", math.nan))
        t0_sd = float(row.get("t0_rewire_5pct_sd", math.nan))
        t0_cv = (
            t0_sd / t0_mean
            if available and not math.isnan(t0_mean) and not math.isnan(t0_sd) and t0_mean > 0
            else math.nan
        )
        sig_t0 = bool(not math.isnan(t0_cv) and t0_mean >= 25.0 and t0_cv <= 0.35)
        rows.append({
            "dataset": row["dataset"],
            "model": row["model"],
            "n_seeds": row.get("n_seeds", 0),
            "sig_delayed_t0": sig_t0,
            "sig_gl_meso": sig_gl,
            "sig_bimodal": sig_bimodal,
            "sig_vacuum": sig_vacuum,
            "complete_four": bool(sig_t0 and sig_gl and sig_bimodal and sig_vacuum),
            "t0_mean": t0_mean,
            "t0_cv": t0_cv,
            "gl_meso_mean": gl,
            "variance_guard": variance_valid,
            "bimodal_rate": bimodal_rate,
            "centrist_terminal": terminal_centrist,
            "centrist_initial": initial_centrist,
        })
    return pd.DataFrame(rows)


def finalize_outputs(
    output_dir: Path,
    main_jobs: list[dict],
    like_jobs: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = output_dir / "checkpoints" / "v17_backbone"
    matrices = []
    for phase, jobs, filename in (
        ("main", main_jobs, "runs_bluesky_backbone.csv"),
        ("like", like_jobs, "runs_bluesky_like_backbone.csv"),
    ):
        runs = collect_results(root / f"{phase}_jobs")
        if runs.empty:
            continue
        runs = runs.sort_values(["dataset", "model", "seed"])
        runs.to_csv(output_dir / filename, index=False)
        matrices.append(aggregate_runs(runs, jobs))
    if not matrices:
        raise RuntimeError("no backbone run checkpoints found")
    matrix = pd.concat(matrices, ignore_index=True, sort=False)
    matrix = matrix.sort_values(["dataset", "model"]).reset_index(drop=True)
    matrix.to_csv(output_dir / "bluesky_backbone_matrix.csv", index=False)
    checklist = signature_checklist(matrix)
    checklist.to_csv(output_dir / "backbone_signature_checklist.csv", index=False)
    return matrix, checklist


def run_controller(
    jobs: list[dict],
    phase: str,
    core_root: Path,
    output_dir: Path,
    workers: int,
    timeout_seconds: int,
    memory_limit_gb: float,
) -> None:
    checkpoint_root = output_dir / "checkpoints" / "v17_backbone"
    results_dir = checkpoint_root / f"{phase}_jobs"
    logs_dir = checkpoint_root / f"{phase}_logs"
    tmp_root = checkpoint_root / "tmp"
    for path in (results_dir, logs_dir, tmp_root):
        path.mkdir(parents=True, exist_ok=True)
    done = {path.stem for path in results_dir.glob("*.json")}
    pending = [job for job in jobs if job_id(job) not in done]
    running: dict[subprocess.Popen, dict] = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(core_root)
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[variable] = "1"
    max_workers = validated_workers(workers)
    memory_limit = int(memory_limit_gb * 1024 ** 3)
    completed = len(done)
    print(
        f"[controller:{phase}] {len(pending)} pending, {completed} cached, "
        f"workers={max_workers}, memory_limit_gb={memory_limit_gb}",
        flush=True,
    )

    while pending or running:
        current_rss = sum(_tree_rss(process) for process in running)
        while (
            pending
            and len(running) < max_workers
            and current_rss < memory_limit * 0.90
        ):
            job = pending.pop(0)
            identity = job_id(job)
            result_path = results_dir / f"{identity}.json"
            log_handle = (logs_dir / f"{identity}.log").open(
                "w", encoding="utf-8"
            )
            command = [
                sys.executable,
                "-m",
                "scripts.experiments.topology_generalization.run_bluesky_backbone_matrix",
                "--worker-mode",
                "--core-root",
                str(core_root),
                "--tmp-root",
                str(tmp_root),
                "--data-dir",
                str(job["data_dir"]),
                "--dataset",
                str(job["dataset"]),
                "--model",
                str(job["model"]),
                "--seed",
                str(job["seed"]),
                "--gamma",
                repr(job["gamma"]),
                "--result",
                str(result_path),
            ]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=flags,
            )
            running[process] = {
                "job": job,
                "started": time.monotonic(),
                "result": result_path,
                "log": log_handle,
            }
            current_rss += _tree_rss(process)

        time.sleep(1.0)
        current_rss = sum(_tree_rss(process) for process in running)
        memory_victim = None
        if current_rss > memory_limit and running:
            memory_victim = max(running, key=_tree_rss)
        for process, info in list(running.items()):
            elapsed = time.monotonic() - info["started"]
            status = None
            if process == memory_victim:
                status = "skipped_memory_limit"
            elif elapsed >= timeout_seconds:
                status = "skipped_timeout_10min"
            elif process.poll() is not None:
                if not info["result"].exists():
                    status = "error"
            else:
                continue

            if status is not None:
                if process.poll() is None:
                    _kill_tree(process)
                row = {
                    "model": info["job"]["model"],
                    "dataset": info["job"]["dataset"],
                    "seed": info["job"]["seed"],
                    "config": json.dumps(
                        model_config(
                            info["job"]["model"], info["job"]["gamma"]
                        ),
                        sort_keys=True,
                    ),
                    "gamma": info["job"]["gamma"],
                    "sigma2_th": 0.07,
                    "status": status,
                    "runtime_s": round(elapsed, 3),
                    "error": (
                        "hard resource guard"
                        if status != "error"
                        else f"worker exit {process.returncode}"
                    ),
                }
                atomic_result(info["result"], row)
            info["log"].close()
            running.pop(process)
            completed += 1
            result = json.loads(info["result"].read_text(encoding="utf-8"))
            print(
                f"[done {completed}/{len(jobs)}] {result['dataset']} "
                f"{result['model']} seed={result['seed']} "
                f"status={result['status']} runtime={result.get('runtime_s')}",
                flush=True,
            )


def main() -> None:
    default_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-mode", action="store_true")
    parser.add_argument("--core-root", type=Path, default=default_root)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--phase", choices=("main", "like", "all"), default="all")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=int, default=TIMEOUT_SECONDS)
    parser.add_argument("--memory-limit-gb", type=float, default=11.5)
    parser.add_argument("--tmp-root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.worker_mode:
        job = {
            "dataset": args.dataset,
            "model": args.model,
            "seed": args.seed,
            "data_dir": str(args.data_dir),
            "gamma": args.gamma,
        }
        try:
            row = run_one(job, args.core_root, args.tmp_root)
        except Exception as exc:
            row = {
                "model": args.model,
                "dataset": args.dataset,
                "seed": args.seed,
                "config": json.dumps(
                    model_config(args.model, args.gamma), sort_keys=True
                ),
                "gamma": args.gamma,
                "sigma2_th": 0.07,
                "status": "error",
                "runtime_s": math.nan,
                "error": f"{type(exc).__name__}: {exc}",
            }
        atomic_result(args.result, row)
        return

    if args.repo_root is None:
        parser.error("controller requires --repo-root")
    output_dir = args.repo_root / "outputs" / "bluesky"
    metadata_path = output_dir / "backbone_construction_metadata.json"
    if not metadata_path.exists():
        metadata_path = (
            args.repo_root
            / "results"
            / "validation"
            / "bluesky"
            / "backbone_construction_metadata.json"
        )
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    if not metadata["bluesky2024_backbone"]["gate_met"]:
        raise RuntimeError("main backbone failed the construction gate")
    main_jobs = build_main_jobs(
        "bluesky2024_backbone",
        args.repo_root / "data" / "processed" / "bluesky2024_backbone",
        metadata["bluesky2024_backbone"]["gamma"],
    )
    like_jobs = build_like_jobs(
        "bluesky2024_like_backbone",
        args.repo_root / "data" / "processed" / "bluesky2024_like_backbone",
        metadata["bluesky2024_like_backbone"]["gamma"],
    )
    if args.phase in {"main", "all"}:
        run_controller(
            main_jobs,
            "main",
            args.core_root,
            output_dir,
            args.workers,
            args.timeout_seconds,
            args.memory_limit_gb,
        )
        finalize_outputs(output_dir, main_jobs, like_jobs)
    if args.phase in {"like", "all"}:
        if not metadata["bluesky2024_like_backbone"]["gate_met"]:
            raise RuntimeError("like-inclusive backbone failed the construction gate")
        run_controller(
            like_jobs,
            "like",
            args.core_root,
            output_dir,
            args.workers,
            args.timeout_seconds,
            args.memory_limit_gb,
        )
        finalize_outputs(output_dir, main_jobs, like_jobs)


if __name__ == "__main__":
    main()
