# -*- coding: utf-8 -*-
"""
run_fission_phase_diagram.py
----------------------------
Task 4: Fission Phase Diagram

Two-stage workflow:
1) Run experiments and save raw + summary CSV
2) Plot phase diagram from summary CSV

Data stage output:
- outputs/matrix/phase_diagram/phase_diagram_results.csv
- outputs/matrix/phase_diagram/phase_diagram_summary.csv

Plot stage output:
- outputs/matrix/phase_diagram/fission_phase_diagram.png
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

from vtff.model_v3_realdata import OpinionNetwork as VTFFModel


# =============================================================================
# Configuration
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT
OUTPUT_DIR = REPO_ROOT / "outputs" / "matrix" / "phase_diagram"
RESULTS_CSV = OUTPUT_DIR / "phase_diagram_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "phase_diagram_summary.csv"
FIG_PATH = OUTPUT_DIR / "fission_phase_diagram.png"

N = 1000
P_TRIAD = 0.3
M_VALUES = [2, 4, 6, 8, 10]
M_VALUES_ADAPTIVE = [2, 4, 6, 8, 10, 12, 14, 16]
GAMMA_VALUES = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
GAMMA_VALUES_COARSE_ADAPTIVE = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
N_SEEDS = 10
STEPS = 500
SEED_OFFSET = 42

VTFF_PARAMS = {
    "sigma_th": 0.07,
    "lambda_tanh": 5.0,
    "p_media": 0.3,
    "G_signal": [0.1, 0.9],
    "tau_struct": 10,
}


# =============================================================================
# Helpers
# =============================================================================

def generate_synthetic_data(
    n: int,
    m: int,
    p: float,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Generate Holme-Kim graph and node parameters; return nodes, edges, avg_degree."""
    rng = np.random.default_rng(seed)
    g = nx.powerlaw_cluster_graph(n=n, m=m, p=p, seed=seed)

    x0 = np.clip(rng.normal(0.5, 0.15, n), 0.0, 1.0)
    s = rng.uniform(0, 1, n)
    omega = rng.beta(2, 2, n)

    nodes_df = pd.DataFrame(
        {
            "node": [f"n{i}" for i in range(n)],
            "x0": x0,
            "S": s,
            "Omega": omega,
        }
    )

    edge_tuples = list(g.edges())
    edges_df = pd.DataFrame(
        {
            "source": [f"n{u}" for u, _ in edge_tuples],
            "target": [f"n{v}" for _, v in edge_tuples],
            "weight": 1,
            "neg_cnt": 0,
        }
    )

    avg_degree = 2.0 * len(edge_tuples) / float(n)
    return nodes_df, edges_df, avg_degree


def create_vtff_model(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    m: int,
    gamma: float,
    seed: int,
) -> VTFFModel:
    """Create model from temporary CSV snapshots in real-data mode."""
    tmp_dir = OUTPUT_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    gamma_tag = f"{gamma:.2f}".replace(".", "p")
    tmp_nodes = tmp_dir / f"nodes_m{m}_g{gamma_tag}_seed{seed}.csv"
    tmp_edges = tmp_dir / f"edges_m{m}_g{gamma_tag}_seed{seed}.csv"

    nodes_df.to_csv(tmp_nodes, index=False)
    edges_df.to_csv(tmp_edges, index=False)

    try:
        model = VTFFModel.from_real_data(
            edges_csv=str(tmp_edges),
            nodes_csv=str(tmp_nodes),
            epsilon=0.5,
            mu=0.3,
            fission_interval=VTFF_PARAMS["tau_struct"],
            min_cluster_size=15,
            refractory_steps=0,
            split_method="kmeans",
            auto_correct=False,
            verbose=False,
            seed=seed,
        )
    finally:
        if tmp_nodes.exists():
            os.remove(tmp_nodes)
        if tmp_edges.exists():
            os.remove(tmp_edges)

    return model


def run_single(m: int, gamma: float, seed: int, steps: int) -> Dict:
    """Run one (m, gamma, seed) experiment and return row record."""
    nodes_df, edges_df, avg_degree = generate_synthetic_data(
        n=N,
        m=m,
        p=P_TRIAD,
        seed=seed,
    )

    model = create_vtff_model(nodes_df, edges_df, m=m, gamma=gamma, seed=seed)

    for _ in range(steps):
        model.step(
            gamma=gamma,
            p_media=VTFF_PARAMS["p_media"],
            G_signal=VTFF_PARAMS["G_signal"],
            sigma_th=VTFF_PARAMS["sigma_th"],
            lambda_tanh=VTFF_PARAMS["lambda_tanh"],
        )

    metrics = model.get_metrics()
    local_var = metrics["local_variance"]
    gl_ratio = metrics["global_variance"] / local_var if local_var > 1e-12 else float("inf")
    n_communities = int(metrics["n_communities"])

    return {
        "m": int(m),
        "gamma": float(gamma),
        "avg_degree": float(avg_degree),
        "seed": int(seed),
        "fission_occurred": int(n_communities > 1),
        "gl_ratio": float(gl_ratio),
        "n_communities": n_communities,
        "first_fission_t": metrics["first_fission_t"],
        "global_variance": float(metrics["global_variance"]),
    }


def run_single_task(task: Tuple[int, float, int, int]) -> Dict:
    """Multiprocessing wrapper: (m, gamma, seed, steps)."""
    m, gamma, seed, steps = task
    return run_single(m=m, gamma=gamma, seed=seed, steps=steps)


def run_tasks(tasks: List[Tuple[int, float, int, int]], jobs: int, desc: str) -> List[Dict]:
    """Execute tasks with optional multiprocessing and return result rows."""
    out: List[Dict] = []
    if len(tasks) == 0:
        return out

    if jobs == 1:
        bar = tqdm(tasks, total=len(tasks), desc=desc)
        for task in bar:
            out.append(run_single_task(task))
        return out

    bar = tqdm(total=len(tasks), desc=desc)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futures = [ex.submit(run_single_task, t) for t in tasks]
        for fut in as_completed(futures):
            out.append(fut.result())
            bar.update(1)
    bar.close()
    return out


def _gamma_key(gamma: float) -> float:
    return float(round(float(gamma), 4))


def _wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for Bernoulli proportion."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / den
    half = (z / den) * np.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _existing_seed_set(results_df: pd.DataFrame, m: int, gamma: float) -> set:
    if results_df.empty:
        return set()
    gamma = _gamma_key(gamma)
    sub = results_df[(results_df["m"] == int(m)) & (np.isclose(results_df["gamma"], gamma))]
    if sub.empty:
        return set()
    return set(sub["seed"].astype(int).tolist())


def build_tasks_for_target(
    results_df: pd.DataFrame,
    points: Sequence[Tuple[int, float]],
    target_seeds: int,
    seed_offset: int,
    steps: int,
) -> List[Tuple[int, float, int, int]]:
    """Build tasks to top-up each (m, gamma) point to target seed count."""
    tasks: List[Tuple[int, float, int, int]] = []
    for m, gamma in points:
        gamma = _gamma_key(gamma)
        existing = _existing_seed_set(results_df, int(m), gamma)
        for s_idx in range(target_seeds):
            seed = int(seed_offset + s_idx)
            if seed not in existing:
                tasks.append((int(m), gamma, seed, int(steps)))
    return tasks


def gamma_at_rate(sub: pd.DataFrame, target: float) -> float:
    """Linear interpolation of gamma at target fission rate within one m-row."""
    sub = sub.sort_values("gamma")
    g = sub["gamma"].to_numpy(dtype=float)
    fr = sub["fission_rate"].to_numpy(dtype=float)

    idx = np.where(np.isclose(fr, target))[0]
    if len(idx) > 0:
        return float(g[idx[0]])

    for i in range(len(fr) - 1):
        if np.isnan(fr[i]) or np.isnan(fr[i + 1]):
            continue
        if (fr[i] - target) * (fr[i + 1] - target) < 0:
            return float(g[i] + (target - fr[i]) * (g[i + 1] - g[i]) / (fr[i + 1] - fr[i]))

    return float("nan")


def detect_upper_saturation_gamma(
    sub: pd.DataFrame,
    saturation_count: int,
    threshold: float = 0.999,
) -> float:
    """Return first gamma where consecutive high-saturation starts, else nan."""
    if saturation_count <= 1:
        return float("nan")
    sub = sub.sort_values("gamma")
    g = sub["gamma"].to_numpy(dtype=float)
    fr = sub["fission_rate"].to_numpy(dtype=float)
    for i in range(0, len(fr) - saturation_count + 1):
        chunk = fr[i : i + saturation_count]
        if np.all(chunk >= threshold):
            return float(g[i])
    return float("nan")


def build_fine_gamma_grid(
    sub: pd.DataFrame,
    gamma_min: float,
    gamma_max: float,
    fine_step: float,
    low_rate: float,
    high_rate: float,
    margin: float,
    saturation_count: int,
) -> List[float]:
    """Build adaptive fine gamma grid per m around transition region."""
    sub = sub.sort_values("gamma")
    g20 = gamma_at_rate(sub, low_rate)
    g80 = gamma_at_rate(sub, high_rate)

    if np.isfinite(g20) and np.isfinite(g80):
        lo = min(g20, g80) - margin
        hi = max(g20, g80) + margin
    elif np.isfinite(g20):
        lo = g20 - margin
        hi = gamma_max
    elif np.isfinite(g80):
        lo = gamma_min
        hi = g80 + margin
    else:
        fr = sub["fission_rate"].to_numpy(dtype=float)
        gvals = sub["gamma"].to_numpy(dtype=float)
        if np.all(fr >= high_rate):
            lo = gamma_min
            hi = min(gamma_max, float(np.min(gvals) + 0.12))
        elif np.all(fr <= low_rate):
            lo = max(gamma_min, float(np.max(gvals) - 0.12))
            hi = gamma_max
        else:
            lo = gamma_min
            hi = gamma_max

    hi_sat = detect_upper_saturation_gamma(sub, saturation_count=saturation_count)
    if np.isfinite(hi_sat):
        hi = min(hi, hi_sat)

    lo = max(gamma_min, lo)
    hi = min(gamma_max, hi)
    if hi < lo:
        hi = lo

    grid = np.arange(lo, hi + fine_step * 0.5, fine_step)
    return sorted({_gamma_key(x) for x in grid})


def aggregate_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw results to per-(m, gamma) summary."""
    rows: List[Dict] = []

    for m in sorted(results_df["m"].unique()):
        for gamma in sorted(results_df[results_df["m"] == m]["gamma"].unique()):
            sub = results_df[(results_df["m"] == m) & (results_df["gamma"] == gamma)]
            fission_sub = sub[sub["fission_occurred"] == 1]

            fission_rate = float(sub["fission_occurred"].mean()) if len(sub) > 0 else np.nan
            mean_t0 = float(fission_sub["first_fission_t"].mean()) if len(fission_sub) > 0 else np.nan
            mean_gl = float(fission_sub["gl_ratio"].mean()) if len(fission_sub) > 0 else np.nan
            avg_degree = float(sub["avg_degree"].mean()) if len(sub) > 0 else np.nan
            n_done = int(len(sub))
            n_fission = int(sub["fission_occurred"].sum()) if len(sub) > 0 else 0
            ci_low, ci_high = _wilson_interval(n_fission, n_done)

            rows.append(
                {
                    "m": int(m),
                    "gamma": float(gamma),
                    "avg_degree": avg_degree,
                    "fission_rate": fission_rate,
                    "n_done": n_done,
                    "n_fission": n_fission,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "mean_t0": mean_t0,
                    "mean_gl_ratio": mean_gl,
                }
            )

    summary_df = pd.DataFrame(rows).sort_values(["m", "gamma"])
    return summary_df


def print_fission_rate_matrix(summary_df: pd.DataFrame) -> None:
    """Print matrix of fission rates (rows=m, cols=gamma)."""
    pivot = summary_df.pivot(index="m", columns="gamma", values="fission_rate")
    pivot = pivot.reindex(index=sorted(summary_df["m"].unique()), columns=sorted(summary_df["gamma"].unique()))

    print("\n" + "=" * 88)
    print("Fission Rate Matrix (rows=m, cols=gamma)")
    print("=" * 88)
    print(pivot.to_string(float_format=lambda x: f"{x:0.2f}"))
    print("=" * 88)


def estimate_boundary_constant(summary_df: pd.DataFrame) -> float:
    """Estimate C in gamma * 2m = C using points closest to fission_rate=0.5."""
    valid = summary_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["fission_rate", "m", "gamma"])
    if valid.empty:
        return float(2 * np.mean(M_VALUES) * np.mean(GAMMA_VALUES))

    valid = valid.copy()
    valid["dist_to_boundary"] = np.abs(valid["fission_rate"] - 0.5)

    per_m_rows = []
    for m in sorted(valid["m"].unique()):
        row = valid[valid["m"] == m].sort_values("dist_to_boundary").head(1)
        if len(row) > 0:
            per_m_rows.append(row.iloc[0])

    if not per_m_rows:
        candidate = valid.sort_values("dist_to_boundary").head(3)
        c_vals = 2.0 * candidate["m"] * candidate["gamma"]
        return float(np.nanmedian(c_vals))

    selected = pd.DataFrame(per_m_rows)
    c_vals = 2.0 * selected["m"] * selected["gamma"]
    return float(np.nanmedian(c_vals))


def plot_phase_diagram(summary_csv: Path, figure_path: Path) -> None:
    """Plot phase diagram from summary CSV."""
    summary_df = pd.read_csv(summary_csv)

    x_vals = sorted(summary_df["gamma"].unique())
    y_vals = sorted(summary_df["m"].unique())
    pivot = summary_df.pivot(index="m", columns="gamma", values="fission_rate")
    pivot = pivot.reindex(index=y_vals, columns=x_vals)

    x = np.array(x_vals)
    y = np.array(y_vals)
    z = pivot.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)

    cmap = plt.get_cmap("viridis")
    mesh = ax.pcolormesh(x, y, z, shading="auto", cmap=cmap, vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Fission Rate", fontsize=12)

    # 0.5 contour as phase boundary
    try:
        cs = ax.contour(x, y, z, levels=[0.5], colors="white", linewidths=2.0)
        ax.clabel(cs, fmt={0.5: "fission_rate=0.5"}, inline=True, fontsize=9)
    except Exception:
        pass

    # Theory line gamma * 2m = C (C estimated from data)
    c_hat = estimate_boundary_constant(summary_df)
    m_dense = np.linspace(min(y_vals), max(y_vals), 200)
    gamma_line = c_hat / (2.0 * m_dense)
    mask = (gamma_line >= min(x_vals)) & (gamma_line <= max(x_vals))
    ax.plot(
        gamma_line[mask],
        m_dense[mask],
        linestyle="--",
        linewidth=2.0,
        color="#ff7f0e",
        label=f"Theory fit: gamma*2m=C, C={c_hat:.2f}",
    )

    ax.set_xlabel("gamma", fontsize=12)
    ax.set_ylabel("m (approx avg degree/2)", fontsize=12)
    ax.set_title("VTFF Fission Phase Diagram", fontsize=14)
    if len(x_vals) > 16:
        x_ticks = [g for g in x_vals if abs((g * 100) % 5) < 1e-9]
    else:
        x_ticks = x_vals
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_vals)
    ax.grid(alpha=0.2, linestyle=":")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Commands
# =============================================================================

def cmd_run(args: argparse.Namespace) -> None:
    """Run data collection and save raw + summary CSV."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_csv = output_dir / "phase_diagram_results.csv"
    summary_csv = output_dir / "phase_diagram_summary.csv"

    m_values = args.m_values
    gamma_values = args.gamma_values
    seeds = args.seeds
    steps = args.steps
    jobs = args.jobs
    seed_offset = args.seed_offset
    resume = args.resume
    overwrite = args.overwrite

    total_tasks = len(m_values) * len(gamma_values) * seeds

    existing_df = pd.DataFrame()
    if results_csv.exists() and not overwrite:
        existing_df = pd.read_csv(results_csv)

    all_results = existing_df.to_dict(orient="records") if (resume and not overwrite) else []

    completed_pairs = set()
    if resume and not existing_df.empty:
        completed_pairs = set(
            (int(r.m), float(r.gamma), int(r.seed))
            for r in existing_df[["m", "gamma", "seed"]].itertuples(index=False)
        )

    tasks: List[Tuple[int, float, int, int]] = []
    for m in m_values:
        for gamma in gamma_values:
            for s_idx in range(seeds):
                seed = s_idx + seed_offset
                key = (int(m), float(gamma), int(seed))
                if key in completed_pairs:
                    continue
                tasks.append((int(m), float(gamma), int(seed), int(steps)))

    print("=" * 88)
    print("VTFF Fission Phase Diagram - Data Collection")
    print(f"  N={N}, p_triad={P_TRIAD}")
    print(f"  m_values={m_values}")
    print(f"  gamma_values={gamma_values}")
    print(
        f"  sigma_th={VTFF_PARAMS['sigma_th']}, lambda_tanh={VTFF_PARAMS['lambda_tanh']}, "
        f"p_media={VTFF_PARAMS['p_media']}, G_signal={VTFF_PARAMS['G_signal']}"
    )
    print(
        "  model init: from_real_data, auto_correct=False, refractory_steps=0, split_method=kmeans"
    )
    print(f"  seeds={seeds}, steps={steps}, seed_offset={seed_offset}")
    print(f"  jobs={jobs}, resume={resume}, overwrite={overwrite}")
    print(f"  total_tasks={total_tasks}, pending_tasks={len(tasks)}")
    print("=" * 88)

    if len(tasks) == 0:
        print("No pending tasks. Rebuilding summary from existing raw CSV.")
    else:
        if jobs == 1:
            bar = tqdm(tasks, total=len(tasks), desc="phase-diagram tasks")
            for task in bar:
                all_results.append(run_single_task(task))
        else:
            bar = tqdm(total=len(tasks), desc="phase-diagram tasks")
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                futures = [ex.submit(run_single_task, t) for t in tasks]
                for fut in as_completed(futures):
                    all_results.append(fut.result())
                    bar.update(1)
            bar.close()

    results_df = pd.DataFrame(all_results)
    if results_df.empty:
        raise RuntimeError("No results were produced.")

    results_df = results_df.sort_values(["m", "gamma", "seed"]).drop_duplicates(
        subset=["m", "gamma", "seed"], keep="last"
    )
    results_df.to_csv(results_csv, index=False)

    summary_df = aggregate_summary(results_df)
    summary_df.to_csv(summary_csv, index=False)

    print_fission_rate_matrix(summary_df)

    print(f"Raw results saved to: {results_csv}")
    print(f"Summary saved to: {summary_csv}")


def cmd_run_adaptive(args: argparse.Namespace) -> None:
    """Adaptive transition-focused sweep with stage C top-up to target seeds."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_csv = output_dir / "phase_diagram_results.csv"
    summary_csv = output_dir / "phase_diagram_summary.csv"

    m_values = [int(m) for m in args.m_values]
    gamma_coarse = sorted({_gamma_key(g) for g in args.gamma_coarse_values})
    seeds_a = int(args.seeds_stage_a)
    seeds_c = int(args.seeds_stage_c)
    steps = int(args.steps)
    jobs = int(args.jobs)
    seed_offset = int(args.seed_offset)
    resume = bool(args.resume)
    overwrite = bool(args.overwrite)

    gamma_min = float(args.gamma_min)
    gamma_max = float(args.gamma_max)
    fine_step = float(args.fine_step)
    low_rate = float(args.transition_low)
    high_rate = float(args.transition_high)
    margin = float(args.window_margin)
    saturation_count = int(args.saturation_count)

    if not (0.0 <= low_rate < high_rate <= 1.0):
        raise ValueError("transition_low/high must satisfy 0 <= low < high <= 1")
    if seeds_c < seeds_a:
        raise ValueError("seeds_stage_c must be >= seeds_stage_a")

    existing_df = pd.DataFrame()
    if results_csv.exists() and not overwrite:
        existing_df = pd.read_csv(results_csv)

    if not existing_df.empty and "stage" not in existing_df.columns:
        existing_df = existing_df.copy()
        existing_df["stage"] = "legacy"

    all_results = existing_df.to_dict(orient="records") if (resume and not overwrite) else []
    current_df = pd.DataFrame(all_results)

    print("=" * 96)
    print("VTFF Fission Phase Diagram - Adaptive Sweep")
    print(f"  N={N}, p_triad={P_TRIAD}")
    print(f"  m_values={m_values}")
    print(f"  coarse_gamma_values={gamma_coarse}")
    print(
        f"  sigma_th={VTFF_PARAMS['sigma_th']}, lambda_tanh={VTFF_PARAMS['lambda_tanh']}, "
        f"p_media={VTFF_PARAMS['p_media']}, G_signal={VTFF_PARAMS['G_signal']}"
    )
    print("  model init: from_real_data, auto_correct=False, refractory_steps=0, split_method=kmeans")
    print(f"  stageA target seeds={seeds_a}, stageC target seeds={seeds_c}")
    print(
        f"  adaptive window: gamma in [{gamma_min:.2f}, {gamma_max:.2f}], step={fine_step:.3f}, "
        f"transition=[{low_rate:.2f}, {high_rate:.2f}], margin={margin:.2f}, sat_count={saturation_count}"
    )
    print(f"  jobs={jobs}, resume={resume}, overwrite={overwrite}")
    print("=" * 96)

    # Stage A: coarse sweep to target seeds
    coarse_points = [(m, g) for m in m_values for g in gamma_coarse]
    tasks_a = build_tasks_for_target(
        results_df=current_df,
        points=coarse_points,
        target_seeds=seeds_a,
        seed_offset=seed_offset,
        steps=steps,
    )

    new_rows = run_tasks(tasks_a, jobs=jobs, desc="stage A (coarse)")
    for r in new_rows:
        r["stage"] = "A"
    all_results.extend(new_rows)
    current_df = pd.DataFrame(all_results)
    if current_df.empty:
        raise RuntimeError("No results produced in stage A.")

    current_df = current_df.sort_values(["m", "gamma", "seed"]).drop_duplicates(
        subset=["m", "gamma", "seed"], keep="last"
    )
    current_df.to_csv(results_csv, index=False)

    summary_df = aggregate_summary(current_df)
    summary_df.to_csv(summary_csv, index=False)

    # Build stage-B fine gamma grids per m
    fine_points: List[Tuple[int, float]] = []
    for m in m_values:
        sub = summary_df[(summary_df["m"] == m) & (summary_df["gamma"].isin(gamma_coarse))]
        if sub.empty:
            continue
        fine_gammas = build_fine_gamma_grid(
            sub=sub,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
            fine_step=fine_step,
            low_rate=low_rate,
            high_rate=high_rate,
            margin=margin,
            saturation_count=saturation_count,
        )
        fine_points.extend((m, g) for g in fine_gammas)

    # Stage B: run fine grid to stage-A seed count
    tasks_b = build_tasks_for_target(
        results_df=current_df,
        points=fine_points,
        target_seeds=seeds_a,
        seed_offset=seed_offset,
        steps=steps,
    )
    new_rows = run_tasks(tasks_b, jobs=jobs, desc="stage B (fine)")
    for r in new_rows:
        r["stage"] = "B"
    all_results.extend(new_rows)
    current_df = pd.DataFrame(all_results)
    current_df = current_df.sort_values(["m", "gamma", "seed"]).drop_duplicates(
        subset=["m", "gamma", "seed"], keep="last"
    )
    current_df.to_csv(results_csv, index=False)

    summary_df = aggregate_summary(current_df)
    summary_df.to_csv(summary_csv, index=False)

    # Stage C: only transition band points -> top-up to seeds_c
    transition_summary = summary_df[
        (summary_df["fission_rate"] >= low_rate) & (summary_df["fission_rate"] <= high_rate)
    ]
    points_c = [(int(r.m), _gamma_key(r.gamma)) for r in transition_summary.itertuples(index=False)]
    tasks_c = build_tasks_for_target(
        results_df=current_df,
        points=points_c,
        target_seeds=seeds_c,
        seed_offset=seed_offset,
        steps=steps,
    )
    new_rows = run_tasks(tasks_c, jobs=jobs, desc="stage C (top-up)")
    for r in new_rows:
        r["stage"] = "C"
    all_results.extend(new_rows)

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(["m", "gamma", "seed"]).drop_duplicates(
        subset=["m", "gamma", "seed"], keep="last"
    )
    results_df.to_csv(results_csv, index=False)

    summary_df = aggregate_summary(results_df)
    summary_df.to_csv(summary_csv, index=False)

    print_fission_rate_matrix(summary_df)
    print(f"Raw results saved to: {results_csv}")
    print(f"Summary saved to: {summary_csv}")


def cmd_plot(args: argparse.Namespace) -> None:
    """Plot phase diagram from summary CSV."""
    summary_csv = Path(args.summary_csv)
    figure_path = Path(args.figure_path)

    if not summary_csv.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_csv}")

    plot_phase_diagram(summary_csv=summary_csv, figure_path=figure_path)
    print(f"Figure saved to: {figure_path}")


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VTFF Fission Phase Diagram")

    sub = parser.add_subparsers(dest="command", required=True)

    # run: data stage
    p_run = sub.add_parser("run", help="Run experiments and save raw + summary CSV")
    p_run.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    p_run.add_argument("--m-values", type=int, nargs="+", default=M_VALUES)
    p_run.add_argument("--gamma-values", type=float, nargs="+", default=GAMMA_VALUES)
    p_run.add_argument("--seeds", type=int, default=N_SEEDS)
    p_run.add_argument("--steps", type=int, default=STEPS)
    p_run.add_argument("--seed-offset", type=int, default=SEED_OFFSET)
    p_run.add_argument(
        "--jobs",
        type=int,
        default=16,
        help="Parallel workers. For 7945HX, 16 is a good default.",
    )
    p_run.add_argument("--resume", action="store_true", help="Skip completed (m,gamma,seed) rows")
    p_run.add_argument("--overwrite", action="store_true", help="Start from scratch")
    p_run.set_defaults(func=cmd_run)

    # run-adaptive: data stage with transition-focused refinement
    p_ad = sub.add_parser("run-adaptive", help="Adaptive sweep with coarse->fine->top-up stages")
    p_ad.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    p_ad.add_argument("--m-values", type=int, nargs="+", default=M_VALUES_ADAPTIVE)
    p_ad.add_argument(
        "--gamma-coarse-values",
        type=float,
        nargs="+",
        default=GAMMA_VALUES_COARSE_ADAPTIVE,
        help="Coarse gamma grid for stage A",
    )
    p_ad.add_argument("--gamma-min", type=float, default=0.05)
    p_ad.add_argument("--gamma-max", type=float, default=0.50)
    p_ad.add_argument("--fine-step", type=float, default=0.01)
    p_ad.add_argument("--transition-low", type=float, default=0.20)
    p_ad.add_argument("--transition-high", type=float, default=0.80)
    p_ad.add_argument("--window-margin", type=float, default=0.03)
    p_ad.add_argument("--saturation-count", type=int, default=3)
    p_ad.add_argument("--seeds-stage-a", type=int, default=10)
    p_ad.add_argument("--seeds-stage-c", type=int, default=20)
    p_ad.add_argument("--steps", type=int, default=STEPS)
    p_ad.add_argument("--seed-offset", type=int, default=SEED_OFFSET)
    p_ad.add_argument("--jobs", type=int, default=16)
    p_ad.add_argument("--resume", action="store_true", help="Skip completed (m,gamma,seed) rows")
    p_ad.add_argument("--overwrite", action="store_true", help="Start from scratch")
    p_ad.set_defaults(func=cmd_run_adaptive)

    # plot: figure stage
    p_plot = sub.add_parser("plot", help="Plot phase diagram from summary CSV")
    p_plot.add_argument("--summary-csv", type=str, default=str(SUMMARY_CSV))
    p_plot.add_argument("--figure-path", type=str, default=str(FIG_PATH))
    p_plot.set_defaults(func=cmd_plot)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
