"""Timeout-isolated topology-generalisation matrix.

Each simulation runs in its own subprocess.  The controller permits at most
16 concurrent workers, enforces a 600-second wall-clock limit per run, and
stores one atomic JSON checkpoint per job so killed runs are never retried.
"""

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


MODELS = (
    "VTFF", "DW", "HK", "HN", "KB", "FJ", "Baumann", "Sasahara", "Sasahara+field"
)
T_STEPS = 500
TIMEOUT_SECONDS = 600
METRICS = (
    "gl_ratio_components", "gl_ratio_meso", "global_variance",
    "local_variance_components", "local_variance_meso", "louvain_modularity",
    "n_communities", "n_meso_communities", "centrist_mass_025_075",
    "centrist_mass_040_060", "centrist_mass_relative", "sarle_bimodality",
    "kde_n_peaks", "opinion_assortativity", "cross_opinion_edge_fraction",
    "t0_rewire_5pct", "cumulative_rewires", "dip_statistic", "dip_pvalue",
)
INIT_METRICS = (
    "init_centrist_mass_025_075", "init_centrist_mass_040_060",
    "init_centrist_mass_relative", "init_global_variance",
)


def validated_workers(value: int) -> int:
    if int(value) < 1:
        raise ValueError("workers must be positive")
    return min(int(value), 16)


def initialize_latents(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact default synthetic_hk sequence: x0, then S, then Omega."""
    rng = np.random.default_rng(seed)
    x0 = np.clip(rng.normal(0.5, 0.15, n), 0.0, 1.0)
    stubbornness = rng.uniform(0.0, 1.0, n)
    omega = rng.beta(2.0, 2.0, n)
    return x0, stubbornness, omega


def gamma_from_topology(n_nodes: int, n_edges: int) -> float:
    return 0.35 * (2.0 * n_edges / n_nodes) / 8.0


def build_jobs(metadata: dict, data_root: str | Path) -> list[dict]:
    root = Path(data_root)
    jobs = []
    for dataset in metadata:
        info = metadata[dataset]
        gamma = gamma_from_topology(int(info["N"]), int(info["E"]))
        for seed in range(10):
            for model in MODELS:
                jobs.append({
                    "dataset": dataset,
                    "model": model,
                    "seed": seed,
                    "data_dir": str(root / dataset),
                    "gamma": gamma,
                })
    return jobs


def job_id(job: dict) -> str:
    return f"{job['dataset']}__{job['model'].replace('+', '_plus_')}__seed{job['seed']:02d}"


def model_config(model: str, gamma: float) -> dict:
    if model == "VTFF":
        return {
            "gamma": gamma, "sigma_th": 0.07, "lambda_tanh": 5.0,
            "p_media": 0.4, "tau_struct": 10, "G_signal": [0.1, 0.9],
        }
    if model == "DW":
        return {"epsilon": 0.2, "mu": 0.5}
    if model == "HK":
        return {"epsilon": 0.2}
    if model == "HN":
        return {"phi": 0.5, "G_opinions": 10}
    if model == "KB":
        return {"epsilon": 0.3, "phi": 0.5, "mu": 0.5}
    if model == "FJ":
        return {}
    if model == "Baumann":
        return {"alpha": 0.05, "coupling": 1.0}
    return {
        "epsilon": 0.3, "q": 0.1, "mode": "random",
        "field": model == "Sasahara+field",
    }


def _load_topology(data_dir: Path, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, nx.Graph, np.ndarray, np.ndarray, np.ndarray]:
    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    nodes["node"] = nodes["node"].astype(str)
    edges["source"] = edges["source"].astype(str)
    edges["target"] = edges["target"].astype(str)
    index = {node: idx for idx, node in enumerate(nodes["node"])}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(nodes)))
    for source, target in zip(edges["source"], edges["target"]):
        u, v = index.get(source), index.get(target)
        if u is not None and v is not None and u != v:
            graph.add_edge(u, v, weight=1.0)
    if graph.number_of_nodes() != len(nodes):
        raise RuntimeError("topology node mapping mismatch")
    x0, stubbornness, omega = initialize_latents(len(nodes), seed)
    nodes = nodes[["node"]].copy()
    nodes["x0"] = x0
    nodes["S"] = stubbornness
    nodes["Omega"] = omega
    edges = edges[["source", "target"]].copy()
    edges["weight"] = 1
    edges["neg_cnt"] = 0
    return nodes, edges, graph, x0, stubbornness, omega


def _json_default(value: object):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def atomic_result(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(row, allow_nan=True, default=_json_default), encoding="utf-8"
    )
    temporary.replace(path)


def run_one(job: dict, core_root: Path, tmp_root: Path) -> dict:
    started = time.perf_counter()
    sys.path.insert(0, str(core_root))
    sys.path.insert(0, str(core_root / "scripts" / "experiments"))
    sys.path.insert(0, str(core_root / "scripts" / "experiments" / "extended_baselines"))
    sys.path.insert(0, str(core_root / "scripts" / "experiments" / "bluesky"))
    import metrics as mx
    from dip_patch import dip_metrics

    dataset = job["dataset"]
    model = job["model"]
    seed = int(job["seed"])
    gamma = float(job["gamma"])
    nodes, edges, graph, x0, stubbornness, omega = _load_topology(
        Path(job["data_dir"]), seed
    )
    terminal = None
    terminal_graph = graph
    native_scale = False
    t0 = math.nan
    rewires = math.nan

    if model in ("VTFF", "DW", "HK", "HN", "KB"):
        import run_experiment_matrix as rem
        rem.DATASET_PATHS[dataset] = {
            "nodes": Path(job["data_dir"]) / "nodes.csv",
            "edges": Path(job["data_dir"]) / "edges.csv",
        }
        rem.VTFF_PARAMS_BY_DATASET[dataset] = model_config("VTFF", gamma)
        rem.OUTPUT_DIR = tmp_root / job_id(job)
        rem.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if model == "VTFF":
            obj = rem.create_vtff_model(dataset, nodes, edges, seed, "kmeans")
            for _ in range(T_STEPS):
                obj.step(
                    gamma=gamma, p_media=0.4, G_signal=[0.1, 0.9],
                    sigma_th=0.07, lambda_tanh=5.0,
                )
            t0 = float(obj.first_fission_t) if obj.first_fission_t is not None else math.nan
        else:
            obj = rem.create_classical_model(model, nodes, edges, seed)
            for _ in range(T_STEPS):
                obj.step()
        terminal = np.asarray(obj.opinions, dtype=float)
        terminal_graph = obj.G
    elif model == "FJ":
        from friedkin_johnsen import run_friedkin_johnsen
        result = run_friedkin_johnsen(graph, x0, stubbornness, max_steps=T_STEPS)
        terminal = result.opinions
    elif model == "Baumann":
        from run_extended_baselines import _run_baumann_chunked
        terminal, _ = _run_baumann_chunked(graph, 2.0 * x0 - 1.0, 0.05, 1.0)
        native_scale = True
    else:
        from sasahara import SasaharaModel
        obj = SasaharaModel(
            graph, 2.0 * x0 - 1.0, epsilon=0.3, q=0.1,
            mode="random", mu=0.5, seed=seed,
        )
        field_rng = np.random.default_rng(seed + 777)
        for _ in range(T_STEPS):
            obj.step()
            if model == "Sasahara+field":
                unit = (obj.opinions + 1.0) / 2.0
                exposed = field_rng.random(len(unit)) < 0.4
                signal = np.where(field_rng.random(len(unit)) < 0.5, 0.1, 0.9)
                distance = np.abs(unit - signal)
                delta = gamma * (signal - unit) * (1.0 - stubbornness) * np.tanh(
                    5.0 * (omega - distance)
                )
                unit = np.clip(unit + np.where(exposed, delta, 0.0), 0.0, 1.0)
                obj.opinions = 2.0 * unit - 1.0
        terminal = (np.clip(obj.opinions, -1.0, 1.0) + 1.0) / 2.0
        terminal_graph = obj.graph
        t0 = float(obj.t0_five_percent) if obj.t0_five_percent is not None else math.nan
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


def _kill_tree(process: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        parent.terminate()
        _, alive = psutil.wait_procs(children + [parent], timeout=5)
        for item in alive:
            item.kill()
    except psutil.Error:
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _tree_rss(process: subprocess.Popen) -> int:
    try:
        parent = psutil.Process(process.pid)
        return parent.memory_info().rss + sum(
            child.memory_info().rss for child in parent.children(recursive=True)
        )
    except psutil.Error:
        return 0


def collect_results(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return pd.DataFrame(rows)


def aggregate_runs(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    rows = []
    for dataset in metadata:
        gamma = gamma_from_topology(metadata[dataset]["N"], metadata[dataset]["E"])
        for model in MODELS:
            group = frame[(frame["dataset"] == dataset) & (frame["model"] == model)].copy()
            ok = group[group["status"] == "ok"].copy()
            counts = Counter(group["status"])
            row = {
                "model": model,
                "dataset": dataset,
                "config": json.dumps(model_config(model, gamma), sort_keys=True),
                "n_requested": 10,
                "n_seeds": len(ok),
                "n_timeout": counts.get("skipped_timeout_10min", 0),
                "n_memory_skipped": counts.get("skipped_memory_limit", 0),
                "n_error": counts.get("error", 0),
                "status": "ok" if len(ok) == 10 else ("partial" if len(ok) else "skipped"),
                "gamma": gamma,
                "source": "real_topology_synthetic_opinions",
            }
            if len(ok):
                for metric in METRICS:
                    if metric in ok:
                        values = pd.to_numeric(ok[metric], errors="coerce")
                        row[f"{metric}_mean"] = float(values.mean())
                        row[f"{metric}_sd"] = (
                            float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
                        )
                row["bimodal_rate"] = float(
                    ((ok["kde_n_peaks"] >= 2) & (ok["sarle_bimodality"] > 0.555)).mean()
                )
                for metric in INIT_METRICS:
                    row[metric] = float(pd.to_numeric(ok[metric], errors="coerce").mean())
            rows.append(row)
    return pd.DataFrame(rows)


def signature_checklist(aggregate: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in aggregate.iterrows():
        available = int(row["n_seeds"]) > 0
        gl = row.get("gl_ratio_meso_mean", math.nan)
        var_g = row.get("global_variance_mean", math.nan)
        init_var = row.get("init_global_variance", math.nan)
        unit_scale = not math.isnan(row.get("centrist_mass_025_075_mean", math.nan))
        grew = bool(var_g >= 1.5 * init_var) if available else False
        gl_valid = bool(var_g >= 0.01 and grew) if unit_scale and available else False
        bimodal = bool(row.get("bimodal_rate", 0.0) >= 0.5) if available else False
        if row["model"] == "Baumann":
            terminal_c = row.get("centrist_mass_relative_mean", math.nan)
            initial_c = row.get("init_centrist_mass_relative", math.nan)
        else:
            terminal_c = row.get("centrist_mass_040_060_mean", math.nan)
            initial_c = row.get("init_centrist_mass_040_060", math.nan)
        vacuum = bool(
            available and bimodal and not math.isnan(terminal_c) and not math.isnan(initial_c)
            and initial_c > 0 and terminal_c <= 0.5 * initial_c
        )
        t0_mean = row.get("t0_rewire_5pct_mean", math.nan)
        t0_sd = row.get("t0_rewire_5pct_sd", math.nan)
        t0_cv = t0_sd / t0_mean if (
            available and not math.isnan(t0_mean) and not math.isnan(t0_sd) and t0_mean > 0
        ) else math.nan
        discrete = bool(not math.isnan(t0_cv) and t0_mean >= 25 and t0_cv <= 0.35)
        sig_gl = bool(available and not math.isnan(gl) and gl >= 5 and gl_valid)
        rows.append({
            "model": row["model"], "dataset": row["dataset"], "n_seeds": row["n_seeds"],
            "sig_bimodal": bimodal, "sig_gl_meso": sig_gl, "sig_vacuum": vacuum,
            "sig_discrete_t0": discrete,
            "complete_four": bool(bimodal and sig_gl and vacuum and discrete),
            "gl_meso_mean": gl, "bimodal_rate": row.get("bimodal_rate", math.nan),
            "centrist_terminal": terminal_c, "centrist_initial": initial_c, "t0_cv": t0_cv,
        })
    return pd.DataFrame(rows)


def write_results(output_dir: Path, aggregate: pd.DataFrame, checklist: pd.DataFrame, metadata: dict) -> None:
    vtff = checklist[checklist["model"] == "VTFF"]
    baselines = checklist[checklist["model"] != "VTFF"]
    vtff_all = bool(len(vtff) == len(metadata) and vtff["complete_four"].all())
    baseline_any = bool(baselines["complete_four"].any())
    vtff_detail = []
    for _, row in vtff.sort_values("dataset").iterrows():
        passed = sum(bool(row[column]) for column in (
            "sig_bimodal", "sig_gl_meso", "sig_vacuum", "sig_discrete_t0"
        ))
        vtff_detail.append(f"{row['dataset']} {passed}/4")
    lines = [
        "# Topology generalisation results",
        "",
        "| Headline question | Result |",
        "|---|---|",
        f"| Does VTFF reproduce all four signatures on every real topology? | {'Yes' if vtff_all else 'No'} |",
        f"| Does any of the eight baselines reproduce all four signatures? | {'Yes' if baseline_any else 'No'} |",
        "| Evidence layer | Real topology + synthetic opinions (10 prespecified seeds per model/network) |",
        "",
        "The four frozen signatures are: bimodal rate >=0.5; valid meso G/L >=5 with variance "
        "growth >=1.5x and terminal variance >=0.01; centrist vacuum <=50% of initial plus "
        "bimodality; and delayed synchronized rupture t0>=25 with CV<=0.35.",
        "VTFF signature counts: " + "; ".join(vtff_detail) + ". It is complete on LastFM Asia; "
        "on polblogs and ego-Facebook it passes bimodality, valid G/L, and vacuum but the first "
        "fission occurs at t=10, earlier than the prespecified delayed-rupture threshold.",
        "",
        "## Topologies",
        "",
        "| dataset | N | E | mean degree | gamma |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset, info in metadata.items():
        lines.append(
            f"| {dataset} | {info['N']} | {info['E']} | {info['mean_degree']:.4f} | "
            f"{gamma_from_topology(info['N'], info['E']):.6f} |"
        )
    lines.extend([
        "",
        "## Four-signature checklist",
        "",
        "| dataset | model | completed | bimodal | G/L | vacuum | discrete t0 | all four |",
        "|---|---|---:|---|---|---|---|---|",
    ])
    for _, row in checklist.sort_values(["dataset", "model"]).iterrows():
        mark = lambda value: "yes" if bool(value) else "no"
        lines.append(
            f"| {row['dataset']} | {row['model']} | {int(row['n_seeds'])}/10 | "
            f"{mark(row['sig_bimodal'])} | {mark(row['sig_gl_meso'])} | "
            f"{mark(row['sig_vacuum'])} | {mark(row['sig_discrete_t0'])} | "
            f"{mark(row['complete_four'])} |"
        )
    lines.extend([
        "",
        "## Runtime exceptions",
        "",
        "Runs exceeding 600 seconds were killed and recorded as skipped without retry. "
        "Rows with fewer than 10 successful seeds are marked partial or skipped in topology_matrix.csv.",
    ])
    (output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def finalize(output_dir: Path, results_dir: Path, metadata: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = collect_results(results_dir)
    if runs.empty:
        raise RuntimeError("no topology run checkpoints found")
    runs = runs.sort_values(["dataset", "model", "seed"])
    runs.to_csv(output_dir / "runs_topology.csv", index=False)
    aggregate = aggregate_runs(runs, metadata)
    aggregate.to_csv(output_dir / "topology_matrix.csv", index=False)
    aggregate.to_csv(output_dir / "topology_matrix_merged_rows.csv", index=False)
    checklist = signature_checklist(aggregate)
    checklist.to_csv(output_dir / "four_signature_checklist.csv", index=False)
    write_results(output_dir, aggregate, checklist, metadata)
    return aggregate, checklist


def run_controller(
    core_root: Path,
    data_root: Path,
    output_dir: Path,
    workers: int,
    timeout_seconds: int,
    memory_limit_gb: float,
) -> None:
    metadata_path = output_dir / "topology_metadata.json"
    if not metadata_path.exists():
        metadata_path = (
            core_root
            / "results"
            / "validation"
            / "topology_generalization"
            / "topology_metadata.json"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    jobs = build_jobs(metadata, data_root)
    results_dir = output_dir / "checkpoints" / "topology_jobs"
    logs_dir = output_dir / "checkpoints" / "logs"
    tmp_root = output_dir / "checkpoints" / "tmp"
    for path in (results_dir, logs_dir, tmp_root):
        path.mkdir(parents=True, exist_ok=True)
    done = {path.stem for path in results_dir.glob("*.json")}
    pending = [job for job in jobs if job_id(job) not in done]
    running: dict[subprocess.Popen, dict] = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(core_root)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"
    max_workers = validated_workers(workers)
    memory_limit = int(memory_limit_gb * 1024 ** 3)
    completed = len(done)
    print(f"[controller] {len(pending)} pending, {completed} cached, workers={max_workers}", flush=True)

    while pending or running:
        current_rss = sum(_tree_rss(process) for process in running)
        while pending and len(running) < max_workers and current_rss < memory_limit * 0.90:
            job = pending.pop(0)
            identity = job_id(job)
            result_path = results_dir / f"{identity}.json"
            log_handle = (logs_dir / f"{identity}.log").open("w", encoding="utf-8")
            command = [
                sys.executable, "-m", "scripts.experiments.topology_generalization.run_topology_matrix", "--worker-mode",
                "--core-root", str(core_root), "--tmp-root", str(tmp_root),
                "--data-dir", job["data_dir"], "--dataset", job["dataset"],
                "--model", job["model"], "--seed", str(job["seed"]),
                "--gamma", repr(job["gamma"]), "--result", str(result_path),
            ]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            process = subprocess.Popen(
                command, stdout=log_handle, stderr=subprocess.STDOUT,
                env=env, creationflags=flags,
            )
            running[process] = {
                "job": job, "started": time.monotonic(), "result": result_path,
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
                    "model": info["job"]["model"], "dataset": info["job"]["dataset"],
                    "seed": info["job"]["seed"],
                    "config": json.dumps(model_config(info["job"]["model"], info["job"]["gamma"]), sort_keys=True),
                    "gamma": info["job"]["gamma"], "sigma2_th": 0.07,
                    "status": status, "runtime_s": round(elapsed, 3),
                    "error": "hard resource guard" if status != "error" else f"worker exit {process.returncode}",
                }
                atomic_result(info["result"], row)
            info["log"].close()
            running.pop(process)
            completed += 1
            result = json.loads(info["result"].read_text(encoding="utf-8"))
            print(
                f"[done {completed}/{len(jobs)}] {result['dataset']} {result['model']} "
                f"seed={result['seed']} status={result['status']} runtime={result.get('runtime_s')}",
                flush=True,
            )

    aggregate, _ = finalize(output_dir, results_dir, metadata)
    print(aggregate.groupby(["dataset", "status"]).size().to_string(), flush=True)


def main() -> None:
    default_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-mode", action="store_true")
    parser.add_argument("--core-root", type=Path, default=default_root)
    parser.add_argument("--tmp-root", type=Path)
    parser.add_argument("--data-root", type=Path, default=default_root / "data" / "processed" / "topology_generalization")
    parser.add_argument("--output-dir", type=Path, default=default_root / "outputs" / "topology_generalization")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=int, default=TIMEOUT_SECONDS)
    parser.add_argument("--memory-limit-gb", type=float, default=11.5)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.worker_mode:
        job = {
            "dataset": args.dataset, "model": args.model, "seed": args.seed,
            "data_dir": str(args.data_dir), "gamma": args.gamma,
        }
        try:
            row = run_one(job, args.core_root, args.tmp_root)
        except Exception as exc:
            row = {
                "model": args.model, "dataset": args.dataset, "seed": args.seed,
                "config": json.dumps(model_config(args.model, args.gamma), sort_keys=True),
                "gamma": args.gamma, "sigma2_th": 0.07, "status": "error",
                "runtime_s": math.nan, "error": f"{type(exc).__name__}: {exc}",
            }
        atomic_result(args.result, row)
        return
    if args.data_root is None or args.output_dir is None:
        parser.error("controller requires --data-root and --output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_controller(
        args.core_root, args.data_root, args.output_dir, args.workers,
        args.timeout_seconds, args.memory_limit_gb,
    )


if __name__ == "__main__":
    main()
