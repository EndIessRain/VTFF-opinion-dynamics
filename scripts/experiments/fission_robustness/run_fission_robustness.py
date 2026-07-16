"""Run the VTFF fission-robustness experiments.

The script leaves the existing matrix outputs untouched.  It writes only to a
output directory selected at the command line and uses seeds 0--19.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


CORE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def _configure_imports(repo_root: Path) -> None:
    search_paths = (Path(__file__).resolve().parent, CORE_ROOT, repo_root, repo_root / "src")
    for path in reversed(search_paths):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)


_configure_imports(DEFAULT_REPO_ROOT)
from fission_robustness import RobustFissionOpinionNetwork, centrist_mass, selected_k_values  # noqa: E402
from scripts.experiments.run_experiment_matrix import generate_synthetic_data  # noqa: E402


DATASETS = ("synthetic_hk", "reddit2016")
P_CUT_VALUES = (0.25, 0.5, 0.75, 1.0)
MODEL_PARAMS = {
    "synthetic_hk": {
        "gamma": 0.30,
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
    "reddit2016": {
        "gamma": 0.55,
        "sigma_th": 0.07,
        "lambda_tanh": 5.0,
        "p_media": 0.4,
        "tau_struct": 10,
        "G_signal": [0.1, 0.9],
    },
}

EVENT_COLUMNS = [
    "experiment", "dataset", "p_cut", "adaptive_k", "seed", "event_index",
    "step", "selected_k", "silhouette", "removed_cross_edges",
]


def event_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Create an event table with its schema even when no fission occurred."""
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def build_tasks(seeds: Iterable[int]) -> list[dict[str, Any]]:
    """Build every prespecified configuration without sampling or omission."""
    seed_values = [int(seed) for seed in seeds]
    tasks: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for p_cut in P_CUT_VALUES:
            for seed in seed_values:
                tasks.append(
                    {
                        "experiment": "partial_cut",
                        "dataset": dataset,
                        "p_cut": float(p_cut),
                        "adaptive_k": False,
                        "seed": seed,
                    }
                )
        for seed in seed_values:
            tasks.append(
                {
                    "experiment": "adaptive_k",
                    "dataset": dataset,
                    "p_cut": 1.0,
                    "adaptive_k": True,
                    "seed": seed,
                }
            )
    return tasks


def _dataset_frames(repo_root: Path, dataset: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if dataset == "synthetic_hk":
        nodes, edges, _ = generate_synthetic_data(
            n=1000, m=4, p=0.3, init_type="default", seed=seed
        )
        return nodes, edges
    if dataset == "reddit2016":
        data_dir = repo_root / "data" / "processed" / "reddit2016"
        return pd.read_csv(data_dir / "nodes.csv"), pd.read_csv(data_dir / "edges.csv")
    raise ValueError(f"Unsupported dataset: {dataset}")


def _edge_opinion_assortativity(graph: nx.Graph, opinions: np.ndarray) -> float:
    if graph.number_of_edges() < 2:
        return np.nan
    left = np.asarray([opinions[int(u)] for u, _ in graph.edges()], dtype=float)
    right = np.asarray([opinions[int(v)] for _, v in graph.edges()], dtype=float)
    if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def _cross_opinion_edge_ratio(graph: nx.Graph, opinions: np.ndarray) -> float:
    if graph.number_of_edges() == 0:
        return np.nan
    count = sum(
        int((opinions[int(u)] >= 0.5) != (opinions[int(v)] >= 0.5))
        for u, v in graph.edges()
    )
    return float(count / graph.number_of_edges())


def _make_model(
    repo_root: Path, dataset: str, seed: int, p_cut: float, adaptive_k: bool, temp_dir: Path
) -> RobustFissionOpinionNetwork:
    nodes_df, edges_df = _dataset_frames(repo_root, dataset, seed)
    nodes_path = temp_dir / "nodes.csv"
    edges_path = temp_dir / "edges.csv"
    nodes_df.to_csv(nodes_path, index=False)
    edges_df.to_csv(edges_path, index=False)
    params = MODEL_PARAMS[dataset]
    model = RobustFissionOpinionNetwork.from_real_data(
        edges_csv=str(edges_path),
        nodes_csv=str(nodes_path),
        epsilon=0.5,
        mu=0.3,
        fission_interval=params["tau_struct"],
        min_cluster_size=15,
        refractory_steps=0,
        reconnect=True,
        auto_correct=False,
        verbose=False,
        seed=seed,
    )
    model.p_cut = float(p_cut)
    model.adaptive_k = bool(adaptive_k)
    model.initial_component_count = nx.number_connected_components(model.G)
    return model


def run_one(task: dict[str, Any], repo_root: str, steps: int, temp_parent: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one seed and return one terminal row plus its adaptive-k events."""
    started = time.perf_counter()
    dataset = str(task["dataset"])
    seed = int(task["seed"])
    np.random.seed(seed)
    random.seed(seed)
    temp_root = Path(temp_parent)
    try:
        with tempfile.TemporaryDirectory(prefix=f"{dataset}_{seed}_", dir=temp_root) as path:
            model = _make_model(
                Path(repo_root), dataset, seed, float(task["p_cut"]), bool(task["adaptive_k"]), Path(path)
            )
            initial_centrist = centrist_mass(model.opinions)
            params = MODEL_PARAMS[dataset]
            for _ in range(steps):
                model.step(
                    gamma=params["gamma"],
                    p_media=params["p_media"],
                    G_signal=params["G_signal"],
                    sigma_th=params["sigma_th"],
                    lambda_tanh=params["lambda_tanh"],
                )
            metrics = model.get_metrics()
            local_variance = float(metrics["local_variance"])
            events = [dict(event) for event in model.fission_event_history]
            values = selected_k_values(events)
            row = {
                **task,
                "steps": int(steps),
                "status": "ok",
                "error": "",
                "global_variance": float(metrics["global_variance"]),
                "local_variance": local_variance,
                "gl_ratio": float(metrics["global_variance"] / max(local_variance, 1e-6)),
                "n_communities": int(metrics["n_communities"]),
                "t0_structural_fragmentation": model.first_fission_t,
                "t0_first_triggered_cut": events[0]["step"] if events else np.nan,
                "opinion_assortativity": _edge_opinion_assortativity(model.G, model.opinions),
                "cross_opinion_edge_ratio": _cross_opinion_edge_ratio(model.G, model.opinions),
                "initial_centrist_mass_025_075": initial_centrist,
                "terminal_centrist_mass_025_075": centrist_mass(model.opinions),
                "n_fission_events": int(len(events)),
                "selected_k_counts": json.dumps(pd.Series(values).value_counts().sort_index().to_dict()),
                "runtime_seconds": time.perf_counter() - started,
            }
            event_rows = [{**task, "event_index": i + 1, **event} for i, event in enumerate(events)]
            return row, event_rows
    except Exception as exc:  # keep every failure visible in the final table
        return (
            {
                **task,
                "steps": int(steps),
                "status": "error",
                "error": repr(exc),
                "runtime_seconds": time.perf_counter() - started,
            },
            [],
        )


def _summarize(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    metrics = [
        "gl_ratio",
        "global_variance",
        "local_variance",
        "n_communities",
        "t0_structural_fragmentation",
        "t0_first_triggered_cut",
        "opinion_assortativity",
        "cross_opinion_edge_ratio",
        "terminal_centrist_mass_025_075",
        "n_fission_events",
    ]
    rows = []
    for keys, group in df[df["status"] == "ok"].groupby(group_columns, dropna=False, sort=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, key_values))
        row["n_ok"] = int(len(group))
        for metric in metrics:
            numeric = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(numeric.mean()) if not numeric.empty else np.nan
            row[f"{metric}_sd"] = float(numeric.std(ddof=0)) if not numeric.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _savefig(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_partial_cut(summary: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for dataset, group in summary.groupby("dataset"):
        ordered = group.sort_values("p_cut")
        axes[0].errorbar(
            ordered["p_cut"], ordered["gl_ratio_mean"], yerr=ordered["gl_ratio_sd"],
            marker="o", capsize=3, label=dataset,
        )
        axes[1].errorbar(
            ordered["p_cut"], ordered["terminal_centrist_mass_025_075_mean"],
            yerr=ordered["terminal_centrist_mass_025_075_sd"], marker="o", capsize=3, label=dataset,
        )
    axes[0].set_title("Partial-cut robustness")
    axes[0].set_xlabel("p_cut")
    axes[0].set_ylabel("Terminal G/L")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.25)
    axes[1].set_title("Centrist mass after fission")
    axes[1].set_xlabel("p_cut")
    axes[1].set_ylabel("P(0.25 <= x <= 0.75)")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[0].legend(frameon=False)
    _savefig(fig, out_dir / "fig_partial_cut")


def plot_adaptive_k(adaptive_summary: pd.DataFrame, events: pd.DataFrame, fixed_summary: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for dataset in DATASETS:
        data = events[events["dataset"] == dataset]
        counts = data["selected_k"].value_counts().reindex([2, 3, 4, 5], fill_value=0)
        total = counts.sum()
        axes[0].bar(np.asarray([2, 3, 4, 5]) + (-0.16 if dataset == "synthetic_hk" else 0.16),
                    counts / total if total else counts, width=0.32, label=dataset)
    axes[0].set_title("Adaptive-k selections")
    axes[0].set_xlabel("Selected k")
    axes[0].set_ylabel("Event proportion")
    axes[0].set_xticks([2, 3, 4, 5])
    axes[0].legend(frameon=False)
    for dataset in DATASETS:
        fixed = fixed_summary[(fixed_summary["dataset"] == dataset) & (fixed_summary["p_cut"] == 1.0)]
        adaptive = adaptive_summary[adaptive_summary["dataset"] == dataset]
        labels = ["fixed k=2", "adaptive k"]
        gl_values = [fixed["gl_ratio_mean"].iloc[0], adaptive["gl_ratio_mean"].iloc[0]]
        cm_values = [fixed["terminal_centrist_mass_025_075_mean"].iloc[0], adaptive["terminal_centrist_mass_025_075_mean"].iloc[0]]
        offset = -0.18 if dataset == "synthetic_hk" else 0.18
        axes[1].bar(np.arange(2) + offset, gl_values, width=0.36, label=dataset)
        axes[2].bar(np.arange(2) + offset, cm_values, width=0.36, label=dataset)
    axes[1].set_title("G/L: fixed versus adaptive")
    axes[1].set_ylabel("Terminal G/L")
    axes[1].set_yscale("log")
    axes[1].set_xticks([0, 1], ["fixed k=2", "adaptive k"])
    axes[2].set_title("Centrist mass: fixed versus adaptive")
    axes[2].set_ylabel("P(0.25 <= x <= 0.75)")
    axes[2].set_ylim(0, 1)
    axes[2].set_xticks([0, 1], ["fixed k=2", "adaptive k"])
    axes[1].legend(frameon=False)
    _savefig(fig, out_dir / "fig_adaptive_k")


def _markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    if frame.empty:
        return "No successful rows."
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.{digits}f}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_results(
    output_dir: Path,
    partial_summary: pd.DataFrame,
    adaptive_summary: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    event_share = (
        events.groupby(["dataset", "selected_k"]).size().rename("count").reset_index()
        if not events.empty else pd.DataFrame(columns=["dataset", "selected_k", "count"])
    )
    if not event_share.empty:
        event_share["share"] = event_share["count"] / event_share.groupby("dataset")["count"].transform("sum")
    lines = [
        "# Fission-rule robustness results",
        "",
        "All conditions use the prespecified parameters, T=500, and seeds 0--19. Existing main-matrix files were not modified.",
        "",
        "## Key results",
        "",
        "### B1: partial cross-group edge cutting",
        "",
        _markdown_table(partial_summary, ["dataset", "p_cut", "n_ok", "gl_ratio_mean", "terminal_centrist_mass_025_075_mean", "n_communities_mean", "t0_structural_fragmentation_mean"]),
        "",
        "### B2: adaptive cluster number",
        "",
        _markdown_table(adaptive_summary, ["dataset", "n_ok", "gl_ratio_mean", "terminal_centrist_mass_025_075_mean", "n_communities_mean", "t0_structural_fragmentation_mean"]),
        "",
        "### Adaptive-k event distribution",
        "",
        _markdown_table(event_share, ["dataset", "selected_k", "count", "share"]) if not event_share.empty else "No adaptive fission events were observed.",
        "",
        "## Outputs",
        "",
        "- `partial_cut_sweep.csv`: B1 seed-level results; `partial_cut_summary.csv`: its aggregate statistics.",
        "- `adaptive_k_results.csv`: B2 seed-level results; `adaptive_k_summary.csv` and `adaptive_k_events.csv`: aggregate and event-level k records.",
        "- `fig_partial_cut.pdf/.png` and `fig_adaptive_k.pdf/.png` are the corresponding figures.",
        "- Source code is provided under `scripts/experiments/fission_robustness/`.",
        "",
        "## Notes and anomalies",
        "",
        "- `t0_structural_fragmentation` follows the manuscript definition: first time the observed connected-component count exceeds its initial value.",
        "- `t0_first_triggered_cut` records the first successful partial-cut event. With p_cut < 1, a cut can occur without fully disconnecting the graph, so the two timings can differ; both are reported rather than substituting one for the other.",
        "- For adaptive k>2, indivisible compensatory-edge remainders are assigned deterministically across groups so the total added-edge target equals the number of removed cross-group edges.",
        "",
        "## Reproducibility configuration",
        "",
        "```json",
        json.dumps(config, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fission-robustness experiments")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPO_ROOT / "outputs" / "fission_robustness")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    _configure_imports(repo_root)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_parent = output_dir / "tmp"
    temp_parent.mkdir(exist_ok=True)
    log_path = output_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("fission_robustness")
    np.random.seed(42)
    random.seed(42)
    seeds = list(range(args.seeds))
    tasks = build_tasks(seeds)
    workers = min(max(1, args.workers), 16)
    config = {
        "global_seed": 42,
        "seed_values": seeds,
        "steps": args.steps,
        "workers": workers,
        "partial_cut_values": list(P_CUT_VALUES),
        "model_parameters": MODEL_PARAMS,
        "n_tasks": len(tasks),
    }
    logger.info("Starting %s fission-robustness runs with %s processes", len(tasks), workers)
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_one, task, str(repo_root), args.steps, str(temp_parent)): task
            for task in tasks
        }
        for index, future in enumerate(as_completed(futures), start=1):
            row, events = future.result()
            rows.append(row)
            event_rows.extend(events)
            logger.info("%s/%s %s %s seed=%s status=%s", index, len(tasks), row["experiment"], row["dataset"], row["seed"], row["status"])
    results = pd.DataFrame(rows).sort_values(["experiment", "dataset", "p_cut", "seed"])
    events = event_frame(event_rows)
    partial = results[results["experiment"] == "partial_cut"].copy()
    adaptive = results[results["experiment"] == "adaptive_k"].copy()
    partial_summary = _summarize(partial, ["dataset", "p_cut"])
    adaptive_summary = _summarize(adaptive, ["dataset"])
    partial.to_csv(output_dir / "partial_cut_sweep.csv", index=False)
    adaptive.to_csv(output_dir / "adaptive_k_results.csv", index=False)
    partial_summary.to_csv(output_dir / "partial_cut_summary.csv", index=False)
    adaptive_summary.to_csv(output_dir / "adaptive_k_summary.csv", index=False)
    events.to_csv(output_dir / "adaptive_k_events.csv", index=False)
    plot_partial_cut(partial_summary, output_dir)
    plot_adaptive_k(adaptive_summary, events, partial_summary, output_dir)
    config["runtime_seconds"] = time.perf_counter() - started
    config["successful_runs"] = int((results["status"] == "ok").sum())
    config["failed_runs"] = int((results["status"] != "ok").sum())
    write_results(output_dir, partial_summary, adaptive_summary, events, config)
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    logger.info("Completed fission robustness: %s successful, %s failed", config["successful_runs"], config["failed_runs"])


if __name__ == "__main__":
    main()
