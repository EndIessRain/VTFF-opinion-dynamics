# -*- coding: utf-8 -*-
"""Run split-rule negative controls for VTFF.

This runner is intentionally separate from the main experiment matrix. It
exercises only VTFF split rules under the existing variance-triggered fission
framework and writes reproducible CSV, figure, log, and Markdown outputs.
"""

import argparse
import json
import math
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

from vtff.model_v3_realdata import OpinionNetwork as VTFFModel
from scripts.experiments.run_experiment_matrix import (
    BASE_DIR,
    DATASET_PATHS,
    VTFF_PARAMS_BY_DATASET,
    generate_synthetic_data,
    get_vtff_params,
    load_real_data,
)
from vtff.vtff_split_strategies import apply_split_strategy


DEFAULT_SPLITS = ["kmeans", "median", "random", "degree", "louvain"]
DEFAULT_DATASETS = ["synthetic_hk", "reddit2016", "covid"]
SEED_BASE = 42
VACUUM_FINAL_CENTRIST_MAX = 0.25
VACUUM_CENTRIST_DROP_MIN = 0.10


def package_versions() -> Dict[str, str]:
    import matplotlib
    import networkx
    import numpy
    import pandas
    import sklearn

    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "networkx": networkx.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def format_float(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{value:.{digits}f}"


def mean_std(values: Iterable[float]) -> Tuple[float, float, int]:
    arr = np.array([v for v in values if pd.notna(v)], dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan, 0
    return float(np.mean(arr)), float(np.std(arr, ddof=0)), int(len(arr))


def mean_std_text(values: Iterable[float], digits: int = 4) -> str:
    mean, std, n = mean_std(values)
    if n == 0:
        return "NA"
    return f"{mean:.{digits}f} +/- {std:.{digits}f} (n={n})"


def centrist_mass(opinions: np.ndarray) -> float:
    return float(np.mean((opinions >= 0.4) & (opinions <= 0.6)))


def bimodality_coefficient(opinions: np.ndarray) -> float:
    x = np.asarray(opinions, dtype=float)
    if len(x) < 4:
        return np.nan
    std = float(np.std(x, ddof=1))
    if std <= 1e-12:
        return np.nan
    z = (x - float(np.mean(x))) / std
    skewness = float(np.mean(z ** 3))
    excess_kurtosis = float(np.mean(z ** 4) - 3.0)
    denom = excess_kurtosis + 3.0
    if abs(denom) <= 1e-12:
        return np.nan
    return float((skewness ** 2 + 1.0) / denom)


def opinion_assortativity_pearson(G: nx.Graph, opinions: np.ndarray) -> float:
    if G.number_of_edges() == 0:
        return np.nan
    left = []
    right = []
    for u, v in G.edges():
        left.append(float(opinions[int(u)]))
        right.append(float(opinions[int(v)]))
    if len(left) < 2:
        return np.nan
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def cross_opinion_edge_ratio(G: nx.Graph, opinions: np.ndarray) -> float:
    if G.number_of_edges() == 0:
        return np.nan
    crossing = 0
    total = 0
    for u, v in G.edges():
        u_side = float(opinions[int(u)]) >= 0.5
        v_side = float(opinions[int(v)]) >= 0.5
        crossing += int(u_side != v_side)
        total += 1
    return float(crossing / total) if total > 0 else np.nan


def final_metrics(model: VTFFModel, initial_centrist: float) -> Dict[str, float]:
    metrics = model.get_metrics()
    opinions = model.opinions.copy()
    global_var = float(metrics["global_variance"])
    local_var = float(metrics["local_variance"])
    terminal_gl = float(global_var / local_var) if local_var > 1e-10 else np.nan
    terminal_centrist = centrist_mass(opinions)
    return {
        "terminal_gl": terminal_gl,
        "global_variance": global_var,
        "local_variance": local_var,
        "n_communities": int(metrics["n_communities"]),
        "n_edges": int(metrics["n_edges"]),
        "first_fission_time": model.first_fission_t if model.first_fission_t is not None else np.nan,
        "initial_centrist_mass_ratio": initial_centrist,
        "terminal_centrist_mass_ratio": terminal_centrist,
        "bimodality_coefficient": bimodality_coefficient(opinions),
        "opinion_assortativity": opinion_assortativity_pearson(model.G, opinions),
        "cross_opinion_edge_ratio": cross_opinion_edge_ratio(model.G, opinions),
        "vacuum_effect_appears": bool(
            terminal_centrist <= VACUUM_FINAL_CENTRIST_MAX
            and (initial_centrist - terminal_centrist) >= VACUUM_CENTRIST_DROP_MIN
        ),
    }


def strategy_toy_smoke_test() -> None:
    G = nx.Graph()
    G.add_edges_from(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (3, 5), (2, 4)]
    )
    opinions = np.array([0.05, 0.12, 0.18, 0.82, 0.88, 0.95], dtype=float)
    rng = np.random.default_rng(123)
    for method in DEFAULT_SPLITS:
        split = apply_split_strategy(
            G=G,
            nodes=list(G.nodes()),
            opinions=opinions,
            method=method,
            rng=rng,
            seed=123,
        )
        if split is None:
            raise AssertionError(f"{method} returned None on toy graph")
        a, b = split
        if len(a) == 0 or len(b) == 0:
            raise AssertionError(f"{method} returned an empty group")
        if set(a).intersection(b):
            raise AssertionError(f"{method} returned overlapping groups")

    no_split = apply_split_strategy(
        G=nx.Graph([(0, 1)]),
        nodes=[0],
        opinions=np.array([0.5], dtype=float),
        method="random",
        rng=np.random.default_rng(1),
        seed=1,
    )
    if no_split is not None:
        raise AssertionError("single-node random split should return None")


def build_model(
    dataset: str,
    split_method: str,
    seed: int,
    tmp_dir: Path,
) -> Tuple[VTFFModel, Dict[str, object], Dict[str, str]]:
    if dataset == "synthetic_hk":
        nodes_df, edges_df, _ = generate_synthetic_data(
            n=1000, m=4, p=0.3, init_type="default", seed=seed
        )
        nodes_path = tmp_dir / f"nodes_{dataset}_{split_method}_{seed}_{os.getpid()}.csv"
        edges_path = tmp_dir / f"edges_{dataset}_{split_method}_{seed}_{os.getpid()}.csv"
        nodes_df.to_csv(nodes_path, index=False)
        edges_df.to_csv(edges_path, index=False)
        data_paths = {"nodes": str(nodes_path), "edges": str(edges_path)}
    else:
        nodes_df, edges_df = load_real_data(dataset)
        paths = DATASET_PATHS[dataset]
        nodes_path = Path(paths["nodes"])
        edges_path = Path(paths["edges"])
        data_paths = {"nodes": str(nodes_path), "edges": str(edges_path)}

    params = get_vtff_params(dataset, nodes_df, edges_df)
    model = VTFFModel.from_real_data(
        edges_csv=str(edges_path),
        nodes_csv=str(nodes_path),
        epsilon=0.5,
        mu=0.3,
        fission_interval=params["tau_struct"],
        min_cluster_size=15,
        refractory_steps=0,
        split_method=split_method,
        auto_correct=False,
        verbose=False,
        seed=seed,
    )
    model._vtff_params = params
    return model, params, data_paths


def run_one_task(task: Dict[str, object]) -> Dict[str, object]:
    dataset = str(task["dataset"])
    split_method = str(task["split_method"])
    seed = int(task["seed"])
    steps = int(task["steps"])
    tmp_dir = Path(str(task["tmp_dir"]))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    tmp_files_before = set(tmp_dir.glob(f"*_{dataset}_{split_method}_{seed}_{os.getpid()}.csv"))
    try:
        model, params, data_paths = build_model(dataset, split_method, seed, tmp_dir)
        initial_components = nx.number_connected_components(model.G)
        model.initial_component_count = initial_components
        initial_centrist = centrist_mass(model.opinions)

        for _ in range(steps):
            model.step(
                gamma=params["gamma"],
                p_media=params["p_media"],
                G_signal=params["G_signal"],
                sigma_th=params["sigma_th"],
                lambda_tanh=params["lambda_tanh"],
            )

        row = final_metrics(model, initial_centrist)
        row.update(
            {
                "dataset": dataset,
                "split_method": split_method,
                "seed": seed,
                "steps": steps,
                "status": "ok",
                "error": "",
                "runtime_seconds": float(time.time() - started),
                "initial_n_components": int(initial_components),
                "gamma": float(params["gamma"]),
                "sigma_th": float(params["sigma_th"]),
                "lambda_tanh": float(params["lambda_tanh"]),
                "p_media": float(params["p_media"]),
                "tau_struct": int(params["tau_struct"]),
                "G_signal": json.dumps(params["G_signal"]),
                "nodes_path": data_paths["nodes"],
                "edges_path": data_paths["edges"],
            }
        )
        return row
    except Exception as exc:
        return {
            "dataset": dataset,
            "split_method": split_method,
            "seed": seed,
            "steps": steps,
            "status": "error",
            "error": repr(exc),
            "runtime_seconds": float(time.time() - started),
        }
    finally:
        tmp_files_after = set(tmp_dir.glob(f"*_{dataset}_{split_method}_{seed}_{os.getpid()}.csv"))
        for path in tmp_files_after - tmp_files_before:
            try:
                path.unlink()
            except OSError:
                pass


def _run_tasks_parallel(tasks: List[Dict[str, object]], workers: int, executor_cls) -> pd.DataFrame:
    rows = []
    with executor_cls(max_workers=workers) as executor:
        future_to_task = {executor.submit(run_one_task, task): task for task in tasks}
        with tqdm(total=len(tasks), desc="split controls", unit="task") as pbar:
            for future in as_completed(future_to_task):
                rows.append(future.result())
                pbar.update(1)
    return pd.DataFrame(rows)


def run_tasks(tasks: List[Dict[str, object]], workers: int) -> Tuple[pd.DataFrame, str]:
    rows = []
    if workers <= 1:
        for task in tqdm(tasks, desc="split controls", unit="task"):
            rows.append(run_one_task(task))
        return pd.DataFrame(rows), "serial"

    try:
        return _run_tasks_parallel(tasks, workers, ProcessPoolExecutor), "process"
    except PermissionError as exc:
        print(f"Process pool unavailable ({exc}); falling back to thread pool.")
        return _run_tasks_parallel(tasks, workers, ThreadPoolExecutor), "thread_fallback"


def run_synthetic_smoke(split_methods: Sequence[str], tmp_dir: Path) -> pd.DataFrame:
    tasks = [
        {
            "dataset": "synthetic_hk",
            "split_method": method,
            "seed": SEED_BASE,
            "steps": 30,
            "tmp_dir": str(tmp_dir),
        }
        for method in split_methods
    ]
    df, _ = run_tasks(tasks, workers=1)
    return df


def make_plot(summary: pd.DataFrame, out_fig: Path) -> None:
    ok = summary[summary["status"] == "ok"].copy()
    if ok.empty:
        raise ValueError("No successful rows available for plotting")

    metrics = [
        ("terminal_gl", "Terminal G/L"),
        ("terminal_centrist_mass_ratio", "Centrist mass"),
        ("cross_opinion_edge_ratio", "Cross-opinion edges"),
        ("first_fission_time", "First fission time"),
    ]
    split_order = DEFAULT_SPLITS
    datasets = list(dict.fromkeys(ok["dataset"].tolist()))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes = axes.ravel()
    x = np.arange(len(split_order))
    width = 0.8 / max(len(datasets), 1)

    for ax, (metric, title) in zip(axes, metrics):
        for d_idx, dataset in enumerate(datasets):
            means = []
            stds = []
            for method in split_order:
                vals = ok[(ok["dataset"] == dataset) & (ok["split_method"] == method)][metric]
                mean, std, _ = mean_std(vals)
                means.append(mean)
                stds.append(std if pd.notna(std) else 0.0)
            offsets = x - 0.4 + width / 2 + d_idx * width
            ax.bar(offsets, means, width=width, yerr=stds, capsize=2, label=dataset)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(split_order, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.25)
        if metric == "terminal_gl":
            ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9)
    ensure_parent(out_fig)
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)


def aggregate_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ok = df[df["status"] == "ok"].copy()
    for (dataset, method), group in ok.groupby(["dataset", "split_method"], sort=True):
        rows.append(
            {
                "dataset": dataset,
                "split_method": method,
                "n_ok": len(group),
                "terminal_gl": mean_std_text(group["terminal_gl"]),
                "global_variance": mean_std_text(group["global_variance"]),
                "local_variance": mean_std_text(group["local_variance"]),
                "n_communities": mean_std_text(group["n_communities"], digits=2),
                "first_fission_time": mean_std_text(group["first_fission_time"], digits=2),
                "centrist_final": mean_std_text(group["terminal_centrist_mass_ratio"]),
                "bimodality_coefficient": mean_std_text(group["bimodality_coefficient"]),
                "opinion_assortativity": mean_std_text(group["opinion_assortativity"]),
                "cross_opinion_edge_ratio": mean_std_text(group["cross_opinion_edge_ratio"]),
                "vacuum_rate": mean_std_text(group["vacuum_effect_appears"].astype(float), digits=2),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    df: pd.DataFrame,
    out_md: Path,
    out_csv: Path,
    out_fig: Path,
    log_path: Path,
    command_line: str,
    versions: Dict[str, str],
    smoke_df: pd.DataFrame,
    worker_mode: str,
) -> None:
    agg = aggregate_table(df)
    errors = df[df["status"] != "ok"].copy()
    core = df[df["dataset"].isin(["synthetic_hk", "reddit2016"])]
    core_ok = core[core["status"] == "ok"]
    expected_core = 2 * len(DEFAULT_SPLITS) * len(set(core["seed"].dropna()))
    covid_status = "completed" if "covid" in set(df[df["status"] == "ok"]["dataset"]) else "not completed"

    lines = [
        "# Split-rule negative controls",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## What was checked",
        "",
        "VTFF variance-triggered fission was run with five split rules: kmeans, median, random, degree, and Louvain/community. The controls test whether arbitrary or topology-only fission reproduces the same terminal vacuum and G/L decoupling as opinion-aligned fission.",
        "",
        "## Code and command",
        "",
        f"- Command: `{command_line}`",
        f"- CSV: `{out_csv}`",
        f"- Figure: `{out_fig}`",
        f"- Log: `{log_path}`",
        f"- COVID status: `{covid_status}`",
        f"- Worker mode: `{worker_mode}`",
        "",
        "## Runtime environment",
        "",
    ]
    for key, value in versions.items():
        lines.append(f"- {key}: `{value}`")

    lines.extend(
        [
            "",
            "## Smoke tests",
            "",
            "Toy split-strategy tests passed before simulation. The 30-step synthetic smoke test produced:",
            "",
            smoke_df[["dataset", "split_method", "seed", "steps", "status", "error"]].to_markdown(index=False),
            "",
            "## Aggregate results",
            "",
            agg.to_markdown(index=False) if not agg.empty else "No successful aggregate rows.",
            "",
            "Vacuum effect rule used here: terminal centrist mass <= "
            f"{VACUUM_FINAL_CENTRIST_MAX:.2f} and initial-to-terminal centrist drop >= "
            f"{VACUUM_CENTRIST_DROP_MIN:.2f}. This is a diagnostic threshold, not a manuscript claim.",
            "",
            "## Result meaning",
            "",
            "Interpretation should follow the measured rows above. If kmeans and median show stronger vacuum/G-L decoupling than random, degree, or Louvain controls, the result supports the narrower claim that structural rupture must be opinion-aligned rather than arbitrary. If topology-only controls also reproduce the effect, the manuscript should describe that broader mechanism explicitly.",
            "",
            "## Manuscript claims needing revision",
            "",
            "- Do not state that split-rule controls were limited to kmeans/median once these outputs are used.",
            "- Any claim that non-opinion-aligned fission fails or succeeds must be based on this table, not assumed in advance.",
            "- Methods or Appendix should state the exact split rules, seeds, Python environment, and the hand-coded edge-level opinion assortativity definition.",
            "",
            "## Completeness and failures",
            "",
            f"- Successful core rows: {len(core_ok)}",
            f"- Expected full rows if all datasets completed: {3 * len(DEFAULT_SPLITS) * len(set(df['seed'].dropna()))}",
            f"- Actual successful rows: {len(df[df['status'] == 'ok'])}",
        ]
    )
    if not errors.empty:
        lines.extend(["", "Failed rows:", "", errors[["dataset", "split_method", "seed", "error"]].to_markdown(index=False)])
    ensure_parent(out_md)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_log(log_path: Path, payload: Dict[str, object]) -> None:
    ensure_parent(log_path)
    log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def mirror_file(src: Path, dst: Path) -> None:
    ensure_parent(dst)
    shutil.copyfile(src, dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VTFF split-rule negative controls")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--split-methods", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/split_negative_controls.csv"))
    parser.add_argument("--out-md", type=Path, default=Path("outputs/split_negative_controls.md"))
    parser.add_argument("--out-fig", type=Path, default=Path("figures/split_negative_controls_compact.png"))
    parser.add_argument("--log", type=Path, default=Path("outputs/split_negative_controls.log"))
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command_line = " ".join([Path(sys.executable).name] + sys.argv)
    versions = package_versions()
    started = time.time()

    Path("outputs").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    tmp_dir = Path("outputs") / "split_rule_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Running toy split-strategy smoke tests...")
    strategy_toy_smoke_test()
    print("Toy split-strategy smoke tests passed.")

    print("Running 30-step synthetic smoke test...")
    smoke_df = run_synthetic_smoke(args.split_methods, tmp_dir)
    if (smoke_df["status"] != "ok").any():
        print(smoke_df[["dataset", "split_method", "status", "error"]])
        raise RuntimeError("Synthetic smoke test failed")
    print("Synthetic smoke test passed.")

    if args.smoke_only:
        smoke_df.to_csv(args.out_csv, index=False)
        write_log(
            args.log,
            {
                "command": command_line,
                "versions": versions,
                "smoke_only": True,
                "rows": len(smoke_df),
                "runtime_seconds": time.time() - started,
            },
        )
        return

    seeds = [SEED_BASE + i for i in range(args.seeds)]
    tasks = [
        {
            "dataset": dataset,
            "split_method": method,
            "seed": seed,
            "steps": args.steps,
            "tmp_dir": str(tmp_dir),
        }
        for dataset in args.datasets
        for method in args.split_methods
        for seed in seeds
    ]

    print(
        f"Running {len(tasks)} split-control tasks "
        f"({len(args.datasets)} datasets x {len(args.split_methods)} splits x {len(seeds)} seeds)"
    )
    actual_workers = max(1, min(args.workers, 16))
    df, worker_mode = run_tasks(tasks, workers=actual_workers)
    df = df.sort_values(["dataset", "split_method", "seed"]).reset_index(drop=True)

    ensure_parent(args.out_csv)
    df.to_csv(args.out_csv, index=False)
    reloaded = pd.read_csv(args.out_csv)
    if len(reloaded) != len(df):
        raise RuntimeError("CSV reload row count mismatch")

    make_plot(df, args.out_fig)
    if not args.out_fig.exists() or args.out_fig.stat().st_size == 0:
        raise RuntimeError("Figure was not created")

    write_report(
        df,
        args.out_md,
        args.out_csv,
        args.out_fig,
        args.log,
        command_line,
        versions,
        smoke_df,
        worker_mode,
    )
    write_log(
        args.log,
        {
            "command": command_line,
            "versions": versions,
            "datasets": args.datasets,
            "split_methods": args.split_methods,
            "seeds": seeds,
            "steps": args.steps,
            "workers": actual_workers,
            "worker_mode": worker_mode,
            "rows": len(df),
            "successful_rows": int((df["status"] == "ok").sum()),
            "failed_rows": int((df["status"] != "ok").sum()),
            "runtime_seconds": time.time() - started,
            "outputs": {
                "csv": str(args.out_csv),
                "md": str(args.out_md),
                "fig": str(args.out_fig),
            },
        },
    )

    mirror_file(args.out_csv, Path("outputs/split_rule_controls.csv"))
    mirror_file(args.out_md, Path("outputs/split_rule_controls_summary.md"))
    mirror_file(args.out_fig, Path("figures/split_rule_controls_summary.png"))

    print("Completed split-rule negative controls.")
    print(f"CSV: {args.out_csv}")
    print(f"Report: {args.out_md}")
    print(f"Figure: {args.out_fig}")
    print(f"Log: {args.log}")


if __name__ == "__main__":
    main()
