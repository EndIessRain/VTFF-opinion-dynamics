"""Nine-model comparison on four synthetic network generators (HK, BA, ER, WS).

Why this script exists
----------------------
The earlier BA/ER/WS check (``results/legacy/topology_gamma025``) was one
legacy run per network, with p_media and sigma_th not recorded.  This script
repeats the check with the protocol of the main nine-model comparison so the
result can be reported in the main text:

* every network has N = 1000 nodes and mean degree about 8, and is regenerated
  for every seed;
* initial opinions, stubbornness and tolerance are drawn exactly as for the
  ``synthetic_hk`` benchmark (``run_experiment_matrix.generate_synthetic_data``):
  x0 ~ clip(N(0.5, 0.15)), S ~ U(0, 1), Omega ~ Beta(2, 2), in that order;
* all nine models use the parameters of the main comparison; the field strength
  is gamma = 0.30 for every network, the value of the Holme-Kim benchmark, so
  only the network generator changes;
* the four signatures are judged with the same code as the real-topology
  matrix (``run_topology_matrix.signature_checklist``);
* for VTFF the global variance, local variance (connected components) and the
  number of components are recorded at every step, for the scissors-effect
  figure.

With the ``hk`` generator and seeds 42-61 the VTFF runs reproduce
``results/matrix/synthetic_hk_VTFF/seed{0..19}.csv``, whose random seeds are 42-61
(run_experiment_matrix uses seed = 42 + file index);
``--check-hk`` compares them.

Usage (from the repository root)
--------------------------------
    python -m scripts.experiments.topology_generalization.run_synthetic_topology_matrix --dry-run
    python -m scripts.experiments.topology_generalization.run_synthetic_topology_matrix --workers 16
    python -m scripts.experiments.topology_generalization.run_synthetic_topology_matrix --finalize-only

Finished runs are stored as one JSON checkpoint each, so an interrupted run can
simply be restarted; finished jobs are skipped.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
# same as the README's PYTHONPATH="$PWD;$PWD/src", so no environment variable is needed
for _path in (REPO_ROOT / "src", REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.experiments.topology_generalization import run_topology_matrix as rtm  # noqa: E402

N_NODES = 1000
MEAN_DEGREE = 8
GAMMA = 0.30                      # field strength of the synthetic_hk benchmark
T_STEPS = rtm.T_STEPS             # 500
MODELS = rtm.MODELS               # the nine models, same order as the paper
GENERATORS = ("hk", "ba", "er", "ws")
GENERATOR_LABELS = {
    "hk": "Holme-Kim (m=4, p_triad=0.3)",
    "ba": "Barabasi-Albert (m=4)",
    "er": "Erdos-Renyi (p=8/(N-1), small components attached to the largest)",
    "ws": "Watts-Strogatz (k=8, p_rewire=0.1, connected)",
}
DEFAULT_SEEDS = tuple(range(42, 62))  # seeds 42-61, as in results/matrix/synthetic_hk_* (file seed{k} = seed 42+k)
DEFAULT_OUTPUT = REPO_ROOT / "results" / "validation" / "topology_synthetic"


# ---------------------------------------------------------------------------
# Networks and initial conditions
# ---------------------------------------------------------------------------

def make_graph(generator: str, n: int, seed: int) -> nx.Graph:
    """Network with mean degree about 8; same generators as the gamma_critical scan."""
    if generator == "hk":
        # identical call to run_experiment_matrix.generate_synthetic_data
        return nx.powerlaw_cluster_graph(n=n, m=MEAN_DEGREE // 2, p=0.3, seed=seed)
    if generator == "ba":
        return nx.barabasi_albert_graph(n, MEAN_DEGREE // 2, seed=seed)
    if generator == "er":
        # same as gamma_critical/run_gamma_critical.make_graph("er_k8")
        graph = nx.gnp_random_graph(n, MEAN_DEGREE / (n - 1), seed=seed)
        components = sorted(nx.connected_components(graph), key=len, reverse=True)
        rng = np.random.default_rng(seed)
        main = list(components[0])
        for component in components[1:]:
            graph.add_edge(next(iter(component)), int(rng.choice(main)))
        return graph
    if generator == "ws":
        # same as gamma_critical/run_gamma_critical.make_graph("ws_k8")
        return nx.connected_watts_strogatz_graph(n, MEAN_DEGREE, 0.1, seed=seed)
    raise ValueError(f"unknown generator {generator!r}")


def make_inputs(generator: str, seed: int, n: int = N_NODES):
    """Return nodes/edges DataFrames, the graph and the latent attributes."""
    graph = make_graph(generator, n, seed)
    if not nx.is_connected(graph):
        raise RuntimeError(f"{generator} seed {seed}: network is not connected")
    x0, stubbornness, omega = rtm.initialize_latents(n, seed)
    nodes = pd.DataFrame({
        "node": [f"n{i}" for i in range(n)],
        "x0": x0, "S": stubbornness, "Omega": omega,
    })
    edges = pd.DataFrame(
        [{"source": f"n{u}", "target": f"n{v}", "weight": 1, "neg_cnt": 0}
         for u, v in graph.edges()]
    )
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1.0
    return nodes, edges, graph, x0, stubbornness, omega


def network_stats(generator: str, seed: int) -> dict:
    graph = make_graph(generator, N_NODES, seed)
    return {
        "generator": generator, "seed": seed,
        "n_nodes": graph.number_of_nodes(), "n_edges": graph.number_of_edges(),
        "mean_degree": 2.0 * graph.number_of_edges() / graph.number_of_nodes(),
        "clustering": nx.average_clustering(graph),
        "connected": nx.is_connected(graph),
    }


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def job_id(generator: str, model: str, seed: int) -> str:
    return f"{generator}__{model.replace('+', '_plus_')}__seed{seed:02d}"


def _local_variance(graph: nx.Graph, opinions: np.ndarray) -> tuple[float, int]:
    """Size-weighted mean variance within connected components (as VTFFModel.get_metrics)."""
    components = list(nx.connected_components(graph))
    total = 0.0
    for component in components:
        nodes = list(component)
        if len(nodes) > 1:
            total += float(np.var(opinions[nodes])) * len(nodes)
    return total / len(opinions), len(components)


def run_vtff(job: dict, tmp_root: Path, trajectory_dir: Path) -> dict:
    """VTFF run that mirrors run_topology_matrix.run_one and also records trajectories."""
    started = time.perf_counter()
    for sub in ("", "scripts/experiments", "scripts/experiments/extended_baselines",
                "scripts/experiments/bluesky"):
        path = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
        if path not in sys.path:
            sys.path.insert(0, path)
    import metrics as mx
    from dip_patch import dip_metrics
    import run_experiment_matrix as rem

    generator, seed = job["generator"], int(job["seed"])
    dataset = f"synthetic_{generator}"
    nodes, edges, graph, x0, _, _ = make_inputs(generator, seed)
    config = rtm.model_config("VTFF", GAMMA)
    rem.VTFF_PARAMS_BY_DATASET[dataset] = config
    rem.OUTPUT_DIR = tmp_root / job_id(generator, "VTFF", seed)
    rem.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = rem.create_vtff_model(dataset, nodes, edges, seed, "kmeans")

    rows = []
    local, n_comp = _local_variance(model.G, model.opinions)
    rows.append((0, float(np.var(model.opinions)), local, n_comp, model.G.number_of_edges()))
    for _ in range(T_STEPS):
        model.step(gamma=config["gamma"], p_media=config["p_media"],
                   G_signal=config["G_signal"], sigma_th=config["sigma_th"],
                   lambda_tanh=config["lambda_tanh"])
        local, n_comp = _local_variance(model.G, model.opinions)
        rows.append((model.t, float(np.var(model.opinions)), local, n_comp,
                     model.G.number_of_edges()))
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["step", "global_variance", "local_variance",
                                "n_components", "n_edges"]).to_csv(
        trajectory_dir / f"{job_id(generator, 'VTFF', seed)}.csv", index=False)

    terminal = np.asarray(model.opinions, dtype=float)
    t0 = float(model.first_fission_t) if model.first_fission_t is not None else math.nan
    row = {
        "model": "VTFF", "dataset": dataset, "generator": generator, "seed": seed,
        "config": json.dumps(config, sort_keys=True), "gamma": GAMMA, "sigma2_th": 0.07,
        "status": "ok", "t0_rewire_5pct": t0, "first_fission_t": t0,
        "cumulative_rewires": math.nan, "n_fission_events": len(model.fission_history),
    }
    row.update(mx.terminal_metrics(model.G, x_unit=terminal))
    row.update(mx.initial_metrics(graph, x0))
    row.update(dip_metrics(terminal))
    row["runtime_s"] = round(time.perf_counter() - started, 3)
    return row


def run_baseline(job: dict, tmp_root: Path) -> dict:
    """Baselines go through run_topology_matrix.run_one with the generated network."""
    generator, seed = job["generator"], int(job["seed"])

    def loader(_data_dir, seed_arg):  # replaces rtm._load_topology in this worker only
        nodes, edges, graph, x0, stubbornness, omega = make_inputs(generator, int(seed_arg))
        return nodes, edges, graph, x0, stubbornness, omega

    rtm._load_topology = loader
    row = rtm.run_one(
        {"dataset": f"synthetic_{generator}", "model": job["model"], "seed": seed,
         "data_dir": str(tmp_root), "gamma": GAMMA},
        REPO_ROOT, tmp_root,
    )
    row["generator"] = generator
    return row


def worker(job: dict, results_dir: str, tmp_root: str, trajectory_dir: str) -> dict:
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.chdir(REPO_ROOT)
    identity = job_id(job["generator"], job["model"], job["seed"])
    try:
        if job["model"] == "VTFF":
            row = run_vtff(job, Path(tmp_root), Path(trajectory_dir))
        else:
            row = run_baseline(job, Path(tmp_root))
    except Exception as exc:  # recorded, not retried silently
        row = {
            "model": job["model"], "dataset": f"synthetic_{job['generator']}",
            "generator": job["generator"], "seed": job["seed"],
            "config": json.dumps(rtm.model_config(job["model"], GAMMA), sort_keys=True),
            "gamma": GAMMA, "sigma2_th": 0.07, "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    rtm.atomic_result(Path(results_dir) / f"{identity}.json", row)
    return row


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_runs(runs: pd.DataFrame, n_requested: int) -> pd.DataFrame:
    """Same statistics as run_topology_matrix.aggregate_runs, for any number of seeds."""
    rows = []
    for generator in GENERATORS:
        for model in MODELS:
            group = runs[(runs["generator"] == generator) & (runs["model"] == model)]
            ok = group[group["status"] == "ok"]
            row = {
                "model": model, "dataset": f"synthetic_{generator}", "generator": generator,
                "config": json.dumps(rtm.model_config(model, GAMMA), sort_keys=True),
                "n_requested": n_requested, "n_seeds": len(ok),
                "n_error": int((group["status"] == "error").sum()),
                "status": "ok" if len(ok) == n_requested else ("partial" if len(ok) else "missing"),
                "gamma": GAMMA,
            }
            if len(ok):
                for metric in rtm.METRICS + ("first_fission_t", "n_fission_events"):
                    if metric in ok:
                        values = pd.to_numeric(ok[metric], errors="coerce")
                        row[f"{metric}_mean"] = float(values.mean())
                        row[f"{metric}_sd"] = (float(values.std(ddof=1))
                                               if values.notna().sum() > 1 else 0.0)
                row["bimodal_rate"] = float(
                    ((ok["kde_n_peaks"] >= 2) & (ok["sarle_bimodality"] > 0.555)).mean())
                if "first_fission_t" in ok:
                    row["n_fission_runs"] = int(
                        pd.to_numeric(ok["first_fission_t"], errors="coerce").notna().sum())
                for metric in rtm.INIT_METRICS:
                    row[metric] = float(pd.to_numeric(ok[metric], errors="coerce").mean())
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_trajectories(trajectory_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(trajectory_dir.glob("*__VTFF__seed*.csv")):
        frame = pd.read_csv(path)
        frame["generator"] = path.name.split("__")[0]
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    summary = data.groupby(["generator", "step"]).agg(
        global_variance_mean=("global_variance", "mean"),
        global_variance_sd=("global_variance", "std"),
        local_variance_mean=("local_variance", "mean"),
        local_variance_sd=("local_variance", "std"),
        n_components_mean=("n_components", "mean"),
        n_runs=("global_variance", "size"),
    ).reset_index()
    return summary


def write_results_md(output_dir: Path, aggregate: pd.DataFrame,
                     checklist: pd.DataFrame, stats: pd.DataFrame) -> None:
    mark = lambda value: "yes" if bool(value) else "no"
    lines = [
        "# Synthetic-topology nine-model comparison",
        "",
        f"N = {N_NODES}, mean degree about {MEAN_DEGREE}, gamma = {GAMMA} for every network "
        "(value of the Holme-Kim benchmark); other parameters as in the main comparison. "
        "Networks and initial conditions are regenerated for every seed.",
        "Signatures are judged with run_topology_matrix.signature_checklist "
        "(G/L on Louvain communities, as for the real topologies).",
        "",
        "## Networks (mean over seeds)",
        "",
        "| generator | description | mean degree | clustering |",
        "|---|---|---:|---:|",
    ]
    for generator in GENERATORS:
        part = stats[stats["generator"] == generator]
        lines.append(f"| {generator} | {GENERATOR_LABELS[generator]} | "
                     f"{part['mean_degree'].mean():.2f} | {part['clustering'].mean():.3f} |")
    lines += [
        "",
        "## VTFF",
        "",
        "| generator | runs | fission runs | first fission t0 | G/L (components) | G/L (Louvain) | components |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for generator in GENERATORS:
        row = aggregate[(aggregate["generator"] == generator) & (aggregate["model"] == "VTFF")]
        if row.empty or row.iloc[0]["n_seeds"] == 0:
            continue
        r = row.iloc[0]
        lines.append(
            f"| {generator} | {int(r['n_seeds'])} | {int(r.get('n_fission_runs', 0))} | "
            f"{r.get('first_fission_t_mean', math.nan):.1f} +/- {r.get('first_fission_t_sd', math.nan):.1f} | "
            f"{r.get('gl_ratio_components_mean', math.nan):.2f} +/- {r.get('gl_ratio_components_sd', math.nan):.2f} | "
            f"{r.get('gl_ratio_meso_mean', math.nan):.2f} +/- {r.get('gl_ratio_meso_sd', math.nan):.2f} | "
            f"{r.get('n_communities_mean', math.nan):.1f} |")
    lines += [
        "",
        "## Four-signature checklist",
        "",
        "| generator | model | runs | B | C | V | D | all four |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for _, row in checklist.iterrows():
        lines.append(
            f"| {row['dataset'].replace('synthetic_', '')} | {row['model']} | {int(row['n_seeds'])} | "
            f"{mark(row['sig_bimodal'])} | {mark(row['sig_gl_meso'])} | {mark(row['sig_vacuum'])} | "
            f"{mark(row['sig_discrete_t0'])} | {mark(row['complete_four'])} |")
    (output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def finalize(output_dir: Path, seeds: tuple[int, ...]) -> None:
    results_dir = output_dir / "checkpoints" / "jobs"
    runs = rtm.collect_results(results_dir)
    if runs.empty:
        raise RuntimeError(f"no checkpoints in {results_dir}")
    runs = runs[runs["seed"].isin(seeds)].sort_values(["generator", "model", "seed"])
    runs.to_csv(output_dir / "runs_synthetic_topology.csv", index=False)
    aggregate = aggregate_runs(runs, len(seeds))
    aggregate.to_csv(output_dir / "synthetic_topology_matrix.csv", index=False)
    checklist = rtm.signature_checklist(aggregate)
    checklist.to_csv(output_dir / "four_signature_checklist.csv", index=False)
    stats = pd.DataFrame([network_stats(g, s) for g in GENERATORS for s in seeds])
    stats.to_csv(output_dir / "network_stats.csv", index=False)
    summarize_trajectories(output_dir / "trajectories").to_csv(
        output_dir / "vtff_trajectories_summary.csv", index=False)
    write_results_md(output_dir, aggregate, checklist, stats)
    print(f"[finalize] {len(runs)} runs -> {output_dir}")
    print(checklist[["dataset", "model", "n_seeds", "sig_bimodal", "sig_gl_meso",
                     "sig_vacuum", "sig_discrete_t0", "complete_four"]].to_string(index=False))


def check_hk(output_dir: Path) -> None:
    """Compare the HK VTFF trajectories with results/matrix/synthetic_hk_VTFF."""
    reference_dir = REPO_ROOT / "results" / "matrix" / "synthetic_hk_VTFF"
    worst = 0.0
    compared = 0
    for path in sorted((output_dir / "trajectories").glob("hk__VTFF__seed*.csv")):
        seed = int(path.stem.split("seed")[-1])
        reference = reference_dir / f"seed{seed - 42}.csv"  # file index = seed - 42
        if not reference.exists():
            continue
        new = pd.read_csv(path)
        old = pd.read_csv(reference, usecols=["step", "global_variance", "local_variance",
                                              "n_communities"])
        merged = new.merge(old, on="step", suffixes=("", "_ref"))
        diff = float(np.max(np.abs(merged["global_variance"] - merged["global_variance_ref"])))
        same_components = bool((merged["n_components"] == merged["n_communities"]).all())
        worst = max(worst, diff)
        compared += 1
        print(f"seed {seed:2d}: max |global variance difference| = {diff:.2e}; "
              f"components identical: {same_components}")
    print(f"[check-hk] {compared} seeds compared; largest difference {worst:.2e}")


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

def parse_list(text: str | None, allowed: tuple[str, ...]) -> tuple[str, ...]:
    if not text:
        return allowed
    items = tuple(item.strip() for item in text.split(",") if item.strip())
    unknown = [item for item in items if item not in allowed]
    if unknown:
        raise SystemExit(f"unknown values {unknown}; allowed: {allowed}")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seeds", type=str, default="42-61",
                        help="seed range a-b or comma list (default 42-61)")
    parser.add_argument("--generators", type=str, help="comma list of hk,ba,er,ws")
    parser.add_argument("--models", type=str, help="comma list of models (default: all nine)")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and exit")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--no-finalize", action="store_true",
                        help="skip aggregation (useful for pilot runs)")
    parser.add_argument("--check-hk", action="store_true",
                        help="compare HK VTFF runs with results/matrix/synthetic_hk_VTFF")
    args = parser.parse_args()

    if "-" in args.seeds:
        low, high = (int(part) for part in args.seeds.split("-"))
        seeds = tuple(range(low, high + 1))
    else:
        seeds = tuple(int(part) for part in args.seeds.split(","))
    generators = parse_list(args.generators, GENERATORS)
    models = parse_list(args.models, MODELS)
    output_dir = args.output_dir
    results_dir = output_dir / "checkpoints" / "jobs"
    tmp_root = output_dir / "checkpoints" / "tmp"
    trajectory_dir = output_dir / "trajectories"

    if args.check_hk:
        check_hk(output_dir)
        return
    if args.finalize_only:
        finalize(output_dir, seeds)
        return

    jobs = [{"generator": g, "model": m, "seed": s}
            for g in generators for m in models for s in seeds]
    done = {path.stem for path in results_dir.glob("*.json")} if results_dir.exists() else set()
    pending = [job for job in jobs if job_id(job["generator"], job["model"], job["seed"]) not in done]
    print(f"[controller] {len(jobs)} jobs, {len(jobs) - len(pending)} already done, "
          f"{len(pending)} to run, workers={args.workers}")
    if args.dry_run:
        for generator in generators:
            stats = network_stats(generator, seeds[0])
            print(f"  {generator}: mean degree {stats['mean_degree']:.2f}, clustering "
                  f"{stats['clustering']:.3f}, connected {stats['connected']} (seed {seeds[0]})")
        return

    for path in (results_dir, tmp_root, trajectory_dir):
        path.mkdir(parents=True, exist_ok=True)
    # VTFF runs first: they are the slowest and the ones the figure needs
    pending.sort(key=lambda job: (job["model"] != "VTFF", job["generator"], job["seed"]))
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(worker, job, str(results_dir), str(tmp_root),
                               str(trajectory_dir)): job for job in pending}
        for count, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                row = future.result()
                status = row.get("status")
                extra = (f" t0={row.get('first_fission_t')}" if job["model"] == "VTFF" else "")
            except Exception as exc:  # worker crashed outside its own try block
                status, extra = "crashed", f" {type(exc).__name__}: {exc}"
            elapsed = (time.monotonic() - started) / 60
            print(f"[{count}/{len(pending)} | {elapsed:.1f} min] {job['generator']} "
                  f"{job['model']} seed={job['seed']} {status}{extra}", flush=True)
    if not args.no_finalize:
        finalize(output_dir, seeds)


if __name__ == "__main__":
    main()
