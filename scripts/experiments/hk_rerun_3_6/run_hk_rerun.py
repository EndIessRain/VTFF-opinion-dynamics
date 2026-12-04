# -*- coding: utf-8 -*-
"""
Section 3.6 reruns on Holme-Kim networks with the main-experiment model
======================================================================
The bifurcation (Fig. 5) and no-fission control (Fig. 6) of Section 3.6 were
run with the earlier model (src/vtff_legacy/model_refactored.py), whose default
network is Barabasi-Albert and whose minimum community size is 10. The text says
Holme-Kim. This script reruns them with the current model
(src/vtff/model_v3_realdata.py) and the main-experiment settings:

  Holme-Kim, N = 1000, m = 4 (mean degree 8), p_triad = 0.3
  epsilon = 0.5, mu = 0.3, N_min = 15, check every 10 steps, refractory 0,
  k-means split, 500 steps
  initial opinions clip(N(0.5, 0.15^2), 0, 1), S ~ U[0,1], Omega ~ Beta(2,2)
  signals 0.1 / 0.9 with equal probability, lambda = 5
  Section 3.6 values: p_media = 0.3, sigma_th = 0.06

Network, opinions and dynamics are all fixed by the seed (the network is built
with networkx's own seed argument), so every run can be repeated exactly.

Subcommands
  gamma50       gamma grid x seeds; a run stops at its first fission.
                gamma50 = gamma at which P(fission within 500 steps) = 0.5
                (logistic maximum likelihood + bootstrap, same estimator as
                scripts/experiments/gamma_critical/analyze_gamma_critical.py)
  bifurcation   one gamma, many seeds, full 500 steps, trajectory every 10 steps
  valve         gamma = 0.25, fission allowed vs disabled, same seeds in both
                conditions, trajectory every 5 steps
  phase         gamma x sigma_th grid (lambda = 5) and gamma x lambda grid
                (sigma_th = 0.06); final state of every run

Every finished run is appended to CSV at once, so an interrupted job resumes
when the same command is run again.

Usage (repository root):
  python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py gamma50 --seeds 40
  python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py bifurcation --gamma 0.19 --n-runs 1000
  python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py valve
  python scripts/experiments/hk_rerun_3_6/run_hk_rerun.py phase --repeats 20
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
OUT_DIR = REPO_ROOT / "results" / "validation" / "hk_rerun_3_6"

N, M, P_TRIAD, T_STEPS = 1000, 4, 0.3, 500
X0_MEAN, X0_SD = 0.5, 0.15
STEP_KW = dict(p_media=0.3, G_signal=[0.1, 0.9], lambda_tanh=5.0, sigma_th=0.06)
MODEL_KW = dict(epsilon=0.5, mu=0.3, fission_interval=10, min_cluster_size=15,
                refractory_steps=0, split_method="kmeans")


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
def build_model(seed: int):
    from vtff.model_v3_realdata import OpinionNetwork
    g = nx.powerlaw_cluster_graph(N, M, P_TRIAD, seed=seed)
    rng = np.random.default_rng(seed + 12345)
    x = np.clip(rng.normal(X0_MEAN, X0_SD, N), 0, 1)
    S = rng.uniform(0, 1, N)
    Om = rng.beta(2, 2, N)
    m = OpinionNetwork(N=1, seed=seed, _from_real_data=True, **MODEL_KW)
    names = [f"n{i}" for i in range(N)]
    e = np.asarray(list(g.edges()), dtype=int)
    m._load_network_from_dataframes(
        pd.DataFrame({"source": [names[i] for i in e[:, 0]], "target": [names[j] for j in e[:, 1]]}),
        pd.DataFrame({"node": names, "x0": x, "S": S, "Omega": Om}), auto_correct=False)
    return m


def run_one(task: dict):
    """Returns (summary_row, trajectory_rows)."""
    t_start = time.perf_counter()
    seed, gamma = int(task["seed"]), float(task["gamma"])
    kw = dict(STEP_KW, sigma_th=task.get("sigma_th", STEP_KW["sigma_th"]),
              lambda_tanh=task.get("lambda_tanh", STEP_KW["lambda_tanh"]))
    fission = bool(task.get("fission", True))
    every = int(task.get("sample_every", 0))
    m = build_model(seed)
    if not fission:
        m._fission_mechanism = lambda sigma_th: None   # same dynamics, no structural change
    traj = []

    def record(t):
        gm = m.get_metrics()
        traj.append(dict(seed=seed, gamma=gamma, condition=task.get("condition", ""), step=t,
                         global_variance=gm["global_variance"], local_variance=gm["local_variance"],
                         n_communities=gm["n_communities"]))

    v0 = float(np.var(m.opinions))
    if every:
        record(0)
    for t in range(1, T_STEPS + 1):
        m.step(gamma=gamma, **kw)
        if every and t % every == 0:
            record(t)
        if task.get("stop_at_first") and m.first_fission_t is not None:
            break
    gm = m.get_metrics()
    row = dict(seed=seed, gamma=gamma, sigma_th=kw["sigma_th"], lambda_tanh=kw["lambda_tanh"],
               condition=task.get("condition", ""), var0=v0,
               fission=int(m.first_fission_t is not None),
               t0=m.first_fission_t if m.first_fission_t is not None else math.nan,
               steps_run=m.t, n_communities=gm["n_communities"],
               final_global_variance=gm["global_variance"], final_local_variance=gm["local_variance"],
               polarization=gm["polarization"], runtime_s=round(time.perf_counter() - t_start, 2))
    return row, traj


# ----------------------------------------------------------------------------
# Runner with resume
# ----------------------------------------------------------------------------
def _key(r):
    return (round(float(r["gamma"]), 4), round(float(r["sigma_th"]), 5),
            round(float(r["lambda_tanh"]), 4), str(r.get("condition", "")), int(r["seed"]))


def run_tasks(tasks, out_csv: Path, traj_csv: Path | None, workers: int, label: str):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        t.setdefault("sigma_th", STEP_KW["sigma_th"])
        t.setdefault("lambda_tanh", STEP_KW["lambda_tanh"])
    done = set()
    if out_csv.exists() and out_csv.stat().st_size > 0:   # an empty file is left if a job is stopped before its first run
        done = {_key(r) for r in pd.read_csv(out_csv, keep_default_na=False).to_dict("records")}
    todo = [t for t in tasks if _key(t) not in done]
    print(f"[{label}] {len(tasks)} runs, {len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return
    t_start, n_done, n_fis = time.time(), 0, 0
    f_out = open(out_csv, "a", newline="", encoding="utf-8")
    w_out = None
    f_tr = open(traj_csv, "a", newline="", encoding="utf-8") if traj_csv else None
    w_tr = None
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, t) for t in todo]
            for f in as_completed(futs):
                row, traj = f.result()
                if w_out is None:
                    w_out = csv.DictWriter(f_out, fieldnames=list(row))
                    if f_out.tell() == 0:
                        w_out.writeheader()
                w_out.writerow(row); f_out.flush()
                if f_tr is not None and traj:
                    if w_tr is None:
                        w_tr = csv.DictWriter(f_tr, fieldnames=list(traj[0]))
                        if f_tr.tell() == 0:
                            w_tr.writeheader()
                    w_tr.writerows(traj); f_tr.flush()
                n_done += 1; n_fis += row["fission"]
                if n_done % max(1, len(todo) // 40) == 0 or n_done == len(todo):
                    el = time.time() - t_start
                    print(f"[{label}] {n_done}/{len(todo)}  fission {n_fis}  "
                          f"{el:.0f}s elapsed, ~{el / n_done * (len(todo) - n_done):.0f}s left", flush=True)
    finally:
        f_out.close()
        if f_tr is not None:
            f_tr.close()


def save_config(name: str, extra: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = dict(model="src/vtff/model_v3_realdata.py", network="Holme-Kim (networkx powerlaw_cluster_graph)",
               N=N, M=M, p_triad=P_TRIAD, steps=T_STEPS, x0=f"clip(N({X0_MEAN}, {X0_SD}^2), 0, 1)",
               S="U[0,1]", Omega="Beta(2,2)", step_kw=STEP_KW, model_kw=MODEL_KW,
               seeding="network: networkx seed=seed; opinions/S/Omega: default_rng(seed+12345); dynamics: model rng(seed)")
    cfg.update(extra)
    with open(OUT_DIR / f"{name}_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------
def grid(lo, hi, step):
    return [round(x, 4) for x in np.arange(lo, hi + step / 2, step)]


def cmd_gamma50(a):
    gammas = grid(a.gmin, a.gmax, a.gstep)
    tasks = [dict(gamma=g, seed=s, stop_at_first=True) for g in gammas for s in range(a.seeds)]
    save_config("gamma50", dict(gammas=gammas, seeds=[0, a.seeds - 1],
                                rule="fission = first structural fission within 500 steps; run stops there"))
    run_tasks(tasks, OUT_DIR / "gamma50_runs.csv", None, a.workers, "gamma50")
    analyze_gamma50()


def analyze_gamma50(n_boot: int = 2000):
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "experiments" / "gamma_critical"))
    from analyze_gamma_critical import gamma50_with_ci
    d = pd.read_csv(OUT_DIR / "gamma50_runs.csv")
    d = d[np.isclose(d.sigma_th, STEP_KW["sigma_th"]) & np.isclose(d.lambda_tanh, STEP_KW["lambda_tanh"])]
    tab = d.groupby("gamma").agg(n=("fission", "size"), k=("fission", "sum")).reset_index()
    tab["p"] = tab.k / tab.n
    r = gamma50_with_ci(d.rename(columns={"fission": "fis"}), n_boot, np.random.default_rng(0))
    lines = ["gamma50 on Holme-Kim (current model), p_media 0.3, sigma_th 0.06, lambda 5",
             tab.to_string(index=False), "", json.dumps(r, indent=2, default=float)]
    (OUT_DIR / "gamma50_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def cmd_bifurcation(a):
    seeds = list(range(a.seed_start, a.seed_start + a.n_runs))
    tasks = [dict(gamma=a.gamma, seed=s, sample_every=10) for s in seeds]
    save_config("bifurcation", dict(gamma=a.gamma, seeds=[seeds[0], seeds[-1]], sample_every=10))
    run_tasks(tasks, OUT_DIR / "bifurcation_summary.csv", OUT_DIR / "bifurcation_trajectories.csv",
              a.workers, "bifurcation")
    d = pd.read_csv(OUT_DIR / "bifurcation_summary.csv")
    d = d[np.isclose(d.gamma, a.gamma)]
    frag = (d.n_communities > 1)
    print(f"gamma={a.gamma}: {len(d)} runs, fragmented (final components > 1) {int(frag.sum())} "
          f"({frag.mean():.3f}); first fission within 500 steps {int(d.fission.sum())}")


def cmd_valve(a):
    seeds = list(range(a.seed_start, a.seed_start + a.n_runs))
    tasks = [dict(gamma=a.gamma, seed=s, sample_every=5, fission=f, condition=c)
             for s in seeds for f, c in [(True, "VTFF"), (False, "No-Fission")]]
    save_config("valve", dict(gamma=a.gamma, seeds=[seeds[0], seeds[-1]], sample_every=5,
                              note="same seeds (same network and initial state) in both conditions"))
    run_tasks(tasks, OUT_DIR / "valve_summary.csv", OUT_DIR / "valve_trajectories.csv", a.workers, "valve")
    d = pd.read_csv(OUT_DIR / "valve_summary.csv")
    print(d.groupby("condition")[["fission", "final_global_variance", "final_local_variance",
                                  "n_communities"]].mean().to_string())


def cmd_phase(a):
    gammas = list(np.round(np.linspace(0, 0.4, a.n_gamma), 6))
    sigmas = list(np.round(np.linspace(0.02, 0.20, a.n_sigma), 6))
    lambdas = list(np.round(np.linspace(0, 10, a.n_lambda), 6))
    tasks = []
    if "sigma" in a.blocks:
        tasks += [dict(gamma=g, sigma_th=s, lambda_tanh=5.0, seed=r, condition="sigma")
                  for s in sigmas for g in gammas for r in range(a.repeats)]
    if "lambda" in a.blocks:
        tasks += [dict(gamma=g, sigma_th=0.06, lambda_tanh=l, seed=r, condition="lambda")
                  for l in lambdas for g in gammas for r in range(a.repeats)]
    save_config("phase", dict(gammas=gammas, sigmas=sigmas, lambdas=lambdas, repeats=a.repeats))
    run_tasks(tasks, OUT_DIR / "phase_runs.csv", None, a.workers, "phase")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gamma50"); p.add_argument("--gmin", type=float, default=0.10)
    p.add_argument("--gmax", type=float, default=0.30); p.add_argument("--gstep", type=float, default=0.01)
    p.add_argument("--seeds", type=int, default=40)
    sub.add_parser("analyze-gamma50")
    p = sub.add_parser("bifurcation"); p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--n-runs", type=int, default=1000); p.add_argument("--seed-start", type=int, default=1000)
    p = sub.add_parser("valve"); p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--n-runs", type=int, default=20); p.add_argument("--seed-start", type=int, default=2000)
    p = sub.add_parser("phase"); p.add_argument("--blocks", default="sigma,lambda")
    p.add_argument("--n-gamma", type=int, default=40); p.add_argument("--n-sigma", type=int, default=60)
    p.add_argument("--n-lambda", type=int, default=50); p.add_argument("--repeats", type=int, default=20)
    for sp in sub.choices.values():
        sp.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    a = ap.parse_args()
    {"gamma50": cmd_gamma50, "analyze-gamma50": lambda a: analyze_gamma50(),
     "bifurcation": cmd_bifurcation, "valve": cmd_valve, "phase": cmd_phase}[a.cmd](a)


if __name__ == "__main__":
    main()
