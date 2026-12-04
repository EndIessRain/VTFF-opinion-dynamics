"""Critical external-field strength gamma_c: how much outside pressure is needed
to split a network, as a function of the initial opinion variance V0, network
structure, opinion-distribution shape, homophily, threshold, and size.

Model: the repository VTFF model (src/vtff/model_v3_realdata.py), same settings
as the main matrix: epsilon=0.5, mu=0.3, alpha=1, tau_struct=10, N_min=15,
refractory=0, k-means split, p_media=0.4, signals 0.1/0.9, lambda=5,
sigma_th=0.07 (varied only in the threshold block), 500 steps.

A run counts as "fission" if the first structural fission happens within the
horizon. Runs stop right after the first fission (nothing after it is needed
for gamma_c), which saves most of the time above gamma_c.

Two stages:
  stage 1  coarse gamma grid for every condition
  stage 2  fine gamma grid around each condition's transition (from stage 1)

Results are appended row by row to CSV, so an interrupted run can be resumed by
running the same command again.

Usage (from the repository root):
  python scripts/experiments/gamma_critical/run_gamma_critical.py --workers 20
  python scripts/experiments/gamma_critical/run_gamma_critical.py --workers 20 --dry-run
  python scripts/experiments/gamma_critical/run_gamma_critical.py --workers 20 --blocks E,T --quick
Then:
  python scripts/experiments/gamma_critical/analyze_gamma_critical.py
"""
from __future__ import annotations

import os

# One thread per worker process (numpy / sklearn k-means); must be set before imports.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import math
import random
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
DATA = REPO_ROOT / "data" / "processed"

T_STEPS = 500
BASE = dict(p_media=0.4, G_signal=[0.1, 0.9], lambda_tanh=5.0, sigma_th=0.07)
MODEL_KW = dict(epsilon=0.5, mu=0.3, fission_interval=10, min_cluster_size=15,
                refractory_steps=0, split_method="kmeans")

# Common opinion mapping lr_skew -> x0, fitted once on the published reddit2016
# nodes and applied unchanged to reddit2015 (see 0926 report).
REMAP_A, REMAP_B, REMAP_SD, REMAP_SEED = 0.4897, 0.1933, 0.0639, 20260926

V0_LEVELS = [0.005, 0.01, 0.015, 0.0225, 0.03, 0.04, 0.05]
V0_LEVELS_HEAVY = [0.005, 0.01, 0.0225, 0.04]   # large real networks: fewer levels
LIGHT_NETS = {"hk_k4", "hk_k8", "hk_k16", "hk_k32", "er_k8", "ws_k8", "polblogs"}


# ----------------------------------------------------------------------------
# Condition registry
# ----------------------------------------------------------------------------
def build_conditions(blocks: set[str], networks_filter: set[str] | None) -> list[dict]:
    conds: list[dict] = []

    def add(block, net, init, **kw):
        if networks_filter and net not in networks_filter:
            return
        c = dict(block=block, net=net, init=init)
        c.update(kw)
        c.setdefault("sigma_th", 0.07)
        c.setdefault("N", 1000)
        tag = "|".join(f"{k}={c[k]}" for k in sorted(c) if k != "block")
        c["cond_id"] = f"{block}:{tag}"
        conds.append(c)

    if "E" in blocks:  # empirical inputs exactly as they are
        for net in ["reddit2015R", "reddit2016", "reddit2015_orig", "covid", "bluesky_bb"]:
            add("E", net, "data")
    if "T" in blocks:  # network structure x V0, normal opinions placed at random
        for net in ["hk_k4", "hk_k8", "hk_k16", "hk_k32", "er_k8", "ws_k8",
                    "reddit2016_net", "covid_net", "polblogs", "ego_facebook",
                    "lastfm_asia", "bluesky_bb_net"]:
            levels = V0_LEVELS if net in LIGHT_NETS else V0_LEVELS_HEAVY
            for v in levels:
                add("T", net, "normal", V0=v)
    if "D" in blocks:  # distribution shape at equal V0
        for v in [0.01, 0.02, 0.03, 0.04]:
            for shape in ["twocamp50", "twocamp80", "normal_mean035"]:
                add("D", "hk_k8", shape, V0=v)
    if "H" in blocks:  # homophily: like-minded agents sit next to each other
        for v in [0.01, 0.0225, 0.04]:
            for h in [0.5, 0.8, 1.0]:
                add("H", "hk_k8", "normal", V0=v, homophily=h)
    if "S" in blocks:  # fission threshold
        for s in [0.05, 0.09, 0.11]:
            for v in [0.005, 0.01, 0.02, 0.03, 0.04]:
                if v < 0.8 * s:
                    add("S", "hk_k8", "normal", V0=v, sigma_th=s)
    if "N" in blocks:  # system size
        for n in [500, 2000]:
            for v in [0.01, 0.0225, 0.04]:
                add("N", "hk_k8", "normal", V0=v, N=n)
    return conds


# Rough relative cost per 500 steps (N=1000 synthetic = 1) for ETA ordering only.
NET_COST = {"reddit2015R": 4.5, "reddit2016": 4.5, "reddit2015_orig": 4.5, "covid": 2.8,
            "bluesky_bb": 9.0, "reddit2016_net": 4.5, "covid_net": 2.8, "polblogs": 1.4,
            "ego_facebook": 5.0, "lastfm_asia": 7.6, "bluesky_bb_net": 9.0}


# ----------------------------------------------------------------------------
# Networks and initial opinions (worker side, cached per process)
# ----------------------------------------------------------------------------
_CACHE: dict = {}


def _read_graph(folder: Path, nodes_df: pd.DataFrame | None = None):
    edges = pd.read_csv(folder / "edges.csv")
    nodes = nodes_df if nodes_df is not None else pd.read_csv(folder / "nodes.csv")
    names = nodes["node"].astype(str).tolist()
    idx = {n: i for i, n in enumerate(names)}
    g = nx.Graph()
    g.add_nodes_from(range(len(names)))
    for s, t in zip(edges["source"].astype(str), edges["target"].astype(str)):
        u, v = idx.get(s), idx.get(t)
        if u is not None and v is not None and u != v:
            g.add_edge(u, v)
    return g, nodes


def _real(name: str):
    """Return (graph, nodes_df) for a real input; nodes_df carries x0,S,Omega when available."""
    if name in _CACHE:
        return _CACHE[name]
    if name in ("reddit2015R", "reddit2015_orig", "reddit2015_net"):
        nodes = pd.read_csv(DATA / "reddit2015" / "nodes.csv")
        if name == "reddit2015R":
            rng = np.random.default_rng(REMAP_SEED)
            nodes = nodes.copy()
            nodes["x0"] = np.clip(REMAP_A + REMAP_B * nodes["lr_skew"]
                                  + rng.normal(0, REMAP_SD, len(nodes)), 0, 1)
        out = _read_graph(DATA / "reddit2015", nodes)
    elif name in ("reddit2016", "reddit2016_net"):
        out = _read_graph(DATA / "reddit2016")
    elif name in ("covid", "covid_net"):
        out = _read_graph(DATA / "covid")
    elif name in ("bluesky_bb", "bluesky_bb_net"):
        out = _read_graph(DATA / "bluesky2024_backbone")
    elif name in ("polblogs", "ego_facebook", "lastfm_asia"):
        out = _read_graph(DATA / "topology_generalization" / name)
    else:
        raise KeyError(name)
    _CACHE[name] = out
    return out


def make_graph(net: str, N: int, seed: int) -> nx.Graph:
    if net.startswith("hk_k"):
        k = int(net[4:])
        return nx.powerlaw_cluster_graph(N, max(1, k // 2), 0.3, seed=seed)
    if net == "er_k8":
        g = nx.gnp_random_graph(N, 8.0 / (N - 1), seed=seed)
        # attach isolated / small pieces to keep one component, as in the other inputs
        comps = sorted(nx.connected_components(g), key=len, reverse=True)
        rng = np.random.default_rng(seed)
        main = list(comps[0])
        for c in comps[1:]:
            g.add_edge(next(iter(c)), int(rng.choice(main)))
        return g
    if net == "ws_k8":
        return nx.connected_watts_strogatz_graph(N, 8, 0.1, seed=seed)
    return _real(net)[0].copy()


_SD_CACHE: dict = {}


def _sd_for_variance(v: float, mean: float = 0.5) -> float:
    """sd of a normal, clipped to [0,1], whose clipped variance equals v."""
    key = (round(v, 6), round(mean, 4))
    if key in _SD_CACHE:
        return _SD_CACHE[key]
    z = np.random.default_rng(0).standard_normal(400_000)
    lo, hi = math.sqrt(v) * 0.9, math.sqrt(v) * 1.6
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if np.var(np.clip(mean + mid * z, 0, 1)) < v:
            lo = mid
        else:
            hi = mid
    _SD_CACHE[key] = 0.5 * (lo + hi)
    return _SD_CACHE[key]


def _twocamp(n: int, v: float, frac_low: float, rng) -> np.ndarray:
    """Two camps, overall mean 0.5, small within-camp noise, total variance v."""
    noise = 0.03
    b = frac_low
    # positions 0.5-da (share b) and 0.5+dc (share 1-b), b*da=(1-b)*dc
    # variance = b*da^2+(1-b)*dc^2 + noise^2 = da^2 * b/(1-b) + noise^2
    between = max(v - noise ** 2, 1e-6)
    da = math.sqrt(between * (1 - b) / b)
    dc = b * da / (1 - b)
    low = rng.random(n) < b
    x = np.where(low, 0.5 - da, 0.5 + dc) + rng.normal(0, noise, n)
    return np.clip(x, 0, 1)


def _fiedler_order(g: nx.Graph, seed: int) -> np.ndarray:
    """A smooth coordinate on the graph (Fiedler vector) used to place similar opinions nearby."""
    n = g.number_of_nodes()
    L = nx.normalized_laplacian_matrix(g, nodelist=range(n)).astype(float)
    if n <= 4000:
        vals, vecs = np.linalg.eigh(L.toarray())
        f = vecs[:, 1]
    else:
        from scipy.sparse.linalg import eigsh
        vals, vecs = eigsh(L, k=2, sigma=-1e-3, which="LM",
                           v0=np.random.default_rng(seed).random(n))
        f = vecs[:, np.argsort(vals)[1]]
    return (f - f.mean()) / (f.std() + 1e-12)


def make_init(cond: dict, g: nx.Graph, seed: int):
    n = g.number_of_nodes()
    rng = np.random.default_rng(seed + 12345)
    init = cond["init"]
    if init == "data":
        nodes = _real(cond["net"])[1]
        return (nodes["x0"].to_numpy(float), nodes["S"].to_numpy(float),
                nodes["Omega"].to_numpy(float))
    v = cond["V0"]
    if init == "normal":
        x = np.clip(0.5 + _sd_for_variance(v) * rng.standard_normal(n), 0, 1)
    elif init == "normal_mean035":
        x = np.clip(0.35 + _sd_for_variance(v, 0.35) * rng.standard_normal(n), 0, 1)
    elif init == "twocamp50":
        x = _twocamp(n, v, 0.5, rng)
    elif init == "twocamp80":
        x = _twocamp(n, v, 0.8, rng)
    else:
        raise KeyError(init)
    S = rng.uniform(0, 1, n)
    Om = rng.beta(2, 2, n)
    h = cond.get("homophily", 0.0)
    if h > 0:
        f = _fiedler_order(g, seed)
        score = h * f + math.sqrt(max(1 - h * h, 0)) * rng.standard_normal(n)
        order = np.argsort(score)
        xs = np.sort(x)
        x = np.empty(n)
        x[order] = xs
    return x, S, Om


def build_model(g: nx.Graph, x, S, Om, seed: int):
    from vtff.model_v3_realdata import OpinionNetwork
    m = OpinionNetwork(N=1, seed=seed, _from_real_data=True, **MODEL_KW)
    names = [f"n{i}" for i in range(g.number_of_nodes())]
    nodes_df = pd.DataFrame({"node": names, "x0": x, "S": S, "Omega": Om})
    e = np.asarray(list(g.edges()), dtype=int)
    edges_df = pd.DataFrame({"source": [names[i] for i in e[:, 0]],
                             "target": [names[j] for j in e[:, 1]]})
    m._load_network_from_dataframes(edges_df, nodes_df, auto_correct=False)
    return m


def run_task(task: dict) -> dict:
    t_start = time.perf_counter()
    cond, gamma, seed = task["cond"], task["gamma"], task["seed"]
    row = dict(stage=task["stage"], cond_id=cond["cond_id"], block=cond["block"],
               net=cond["net"], init=cond["init"], V0_target=cond.get("V0", math.nan),
               homophily=cond.get("homophily", 0.0), sigma_th=cond["sigma_th"],
               N_target=cond["N"], gamma=gamma, seed=seed)
    try:
        g = make_graph(cond["net"], cond["N"], seed)
        x, S, Om = make_init(cond, g, seed)
        m = build_model(g, x, S, Om, seed)
        params = dict(BASE, sigma_th=cond["sigma_th"])
        v0 = float(np.var(m.opinions))
        vmax, tail = v0, []
        steps = int(task.get("steps", T_STEPS))
        for t in range(1, steps + 1):
            m.step(gamma=gamma, **params)
            if m.first_fission_t is not None:
                break
            v = float(np.var(m.opinions))
            vmax = max(vmax, v)
            if t > steps - 100:
                tail.append(v)
        row.update(status="ok", var0=v0, fission=int(m.first_fission_t is not None),
                   t0=m.first_fission_t if m.first_fission_t is not None else math.nan,
                   var_max_prefission=vmax,
                   var_plateau=float(np.mean(tail)) if tail else math.nan,
                   runtime_s=round(time.perf_counter() - t_start, 2))
    except Exception as exc:  # keep going; the error is written to the CSV
        row.update(status="error", error=repr(exc)[:300],
                   runtime_s=round(time.perf_counter() - t_start, 2))
    return row


# ----------------------------------------------------------------------------
# Condition features (computed once, main process)
# ----------------------------------------------------------------------------
_NETFEAT: dict = {}


def _network_features(net: str, N: int, g: nx.Graph) -> dict:
    """Structure-only features, computed once per network (cached)."""
    key = (net, N)
    if key not in _NETFEAT:
        deg = np.array([d for _, d in g.degree()], float)
        _NETFEAT[key] = dict(
            N=g.number_of_nodes(), E=g.number_of_edges(), mean_degree=float(deg.mean()),
            degree_cv=float(deg.std() / deg.mean()),
            clustering=float(nx.average_clustering(g)),
            degree_assortativity=float(nx.degree_assortativity_coefficient(g)))
    return _NETFEAT[key]


def condition_features(cond: dict) -> dict:
    g = make_graph(cond["net"], cond["N"], 0)
    x, S, Om = make_init(cond, g, 0)
    from scipy import stats
    netf = _network_features(cond["net"], cond["N"], g)
    e = np.asarray(list(g.edges()), int)
    xa, xb = x[e[:, 0]], x[e[:, 1]]
    op_assort = float(np.corrcoef(np.r_[xa, xb], np.r_[xb, xa])[0, 1])
    n = len(x)
    g1 = float(stats.skew(x)); g2 = float(stats.kurtosis(x))
    sarle = (g1 ** 2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    return dict(cond_id=cond["cond_id"], **netf,
                V0=float(np.var(x)), x_mean=float(np.mean(x)), x_skew=g1, x_kurtosis=g2,
                x_sarle=float(sarle), center_mass_04_06=float(np.mean((x >= .4) & (x <= .6))),
                extreme_mass=float(np.mean((x < .2) | (x > .8))),
                opinion_assortativity=op_assort, S_mean=float(np.mean(S)),
                Omega_mean=float(np.mean(Om)))


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
FIELDS = ["stage", "cond_id", "block", "net", "init", "V0_target", "homophily", "sigma_th",
          "N_target", "gamma", "seed", "status", "var0", "fission", "t0",
          "var_max_prefission", "var_plateau", "runtime_s", "error"]


def grid(lo, hi, step):
    k = int(round((hi - lo) / step))
    return [round(lo + i * step, 4) for i in range(k + 1)]


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    d = pd.read_csv(path, usecols=["stage", "cond_id", "gamma", "seed", "status"])
    d = d[d["status"] == "ok"]
    return set(zip(d["stage"], d["cond_id"], d["gamma"].round(4), d["seed"]))


def fine_windows(runs: pd.DataFrame, pad: float, gmax: float) -> dict:
    """For each condition: [last gamma with p=0 - pad, first gamma with p=1 + pad]."""
    out = {}
    s1 = runs[(runs["stage"] == 1) & (runs["status"] == "ok")]
    for cid, d in s1.groupby("cond_id"):
        p = d.groupby("gamma")["fission"].mean().sort_index()
        if p.max() == 0:
            continue  # censored: no fission even at the largest gamma
        zero = p[p == 0].index
        one = p[p == 1].index
        first_pos = p[p > 0].index.min()
        lo = max([g for g in zero if g < first_pos], default=p.index.min())
        hi_candidates = [g for g in one if g > lo]
        hi = min(hi_candidates) if hi_candidates else p.index.max()
        out[cid] = (max(0.01, lo - pad), min(gmax, hi + pad))
    return out


def run_tasks(tasks, workers, out_csv: Path, desc: str):
    if not tasks:
        print(f"[{desc}] nothing to do")
        return
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    random.Random(0).shuffle(tasks)  # mixes cheap and expensive runs -> honest ETA
    new = not out_csv.exists()
    fh = open(out_csv, "a", newline="", encoding="utf-8")
    wr = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    n_fis = n_err = 0
    bar = tqdm(total=len(tasks), desc=desc, unit="run", smoothing=0.02,
               dynamic_ncols=True) if tqdm else None
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            wr.writerow(r)
            fh.flush()
            n_fis += int(r.get("fission", 0) or 0)
            n_err += int(r.get("status") == "error")
            if bar:
                bar.update(1)
                bar.set_postfix(fission=n_fis, errors=n_err)
            elif i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"[{desc}] {i}/{len(tasks)}  elapsed {el/60:.1f} min  "
                      f"remaining ~{el/i*(len(tasks)-i)/60:.1f} min  fission={n_fis} errors={n_err}",
                      flush=True)
    if bar:
        bar.close()
    fh.close()
    if n_err:
        print(f"[{desc}] {n_err} runs failed; see the 'error' column in {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--blocks", default="E,T,D,H,S,N",
                    help="E empirical, T topology x V0, D shape, H homophily, S threshold, N size")
    ap.add_argument("--networks", default="", help="optional comma list to restrict networks")
    ap.add_argument("--stage", default="all", choices=["1", "2", "all"])
    ap.add_argument("--gmin", type=float, default=0.05)
    ap.add_argument("--gmax", type=float, default=1.20)
    ap.add_argument("--coarse-step", type=float, default=0.05)
    ap.add_argument("--fine-step", type=float, default=0.01)
    ap.add_argument("--seeds1", type=int, default=4)
    ap.add_argument("--seeds2", type=int, default=12)
    ap.add_argument("--quick", action="store_true", help="seeds1=3, seeds2=6, fine-step 0.02")
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "gamma_critical"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=T_STEPS, help="horizon (paper: 500)")
    a = ap.parse_args()
    if a.quick:
        a.seeds1, a.seeds2, a.fine_step = 3, 6, 0.02

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    conds = build_conditions(set(a.blocks.split(",")),
                             set(a.networks.split(",")) if a.networks else None)
    json.dump(dict(vars(a), BASE=BASE, MODEL_KW=MODEL_KW,
                   remap=[REMAP_A, REMAP_B, REMAP_SD, REMAP_SEED], n_conditions=len(conds)),
              open(out / "run_config.json", "w"), indent=2)
    print(f"{len(conds)} conditions; output -> {out}")

    feat_csv = out / "condition_features.csv"
    have = set(pd.read_csv(feat_csv)["cond_id"]) if feat_csv.exists() else set()
    todo = [c for c in conds if c["cond_id"] not in have]
    if todo and not a.dry_run:
        print(f"computing features for {len(todo)} conditions "
              f"(clustering of the large real networks takes a few minutes; done once) ...")
        feats = []
        try:
            from tqdm import tqdm as _tq
            it = _tq(todo, desc="features", unit="cond", dynamic_ncols=True)
        except ImportError:
            it = todo
        for c in it:
            f = condition_features(c)
            f.update(block=c["block"], net=c["net"], init=c["init"],
                     V0_target=c.get("V0", math.nan), homophily=c.get("homophily", 0.0),
                     sigma_th=c["sigma_th"])
            feats.append(f)
        fd = pd.DataFrame(feats)
        fd.to_csv(feat_csv, mode="a", header=not feat_csv.exists(), index=False)

    done = done_keys(runs_csv)
    g1 = grid(a.gmin, a.gmax, a.coarse_step)
    if a.stage in ("1", "all"):
        tasks = [dict(stage=1, cond=c, gamma=g, seed=s, steps=a.steps) for c in conds for g in g1
                 for s in range(a.seeds1) if (1, c["cond_id"], round(g, 4), s) not in done]
        cost = sum(NET_COST.get(t["cond"]["net"], t["cond"]["N"] / 1000) for t in tasks)
        print(f"stage 1: {len(g1)} gamma values x {a.seeds1} seeds -> {len(tasks)} runs to do "
              f"(~{cost * 15 / 3600 / max(a.workers,1):.1f} h upper bound on {a.workers} cores; "
              f"early stopping usually halves it)")
        if not a.dry_run:
            run_tasks(tasks, a.workers, runs_csv, "stage 1")
    if a.stage in ("2", "all"):
        if not runs_csv.exists():
            print("stage 2 needs stage 1 results"); return
        runs = pd.read_csv(runs_csv)
        win = fine_windows(runs, pad=a.coarse_step * 0.5, gmax=a.gmax)
        done = done_keys(runs_csv)
        tasks = []
        for c in conds:
            if c["cond_id"] not in win:
                continue
            lo, hi = win[c["cond_id"]]
            for g in grid(math.floor(lo / a.fine_step) * a.fine_step,
                          math.ceil(hi / a.fine_step) * a.fine_step, a.fine_step):
                for s in range(1000, 1000 + a.seeds2):
                    if (2, c["cond_id"], round(g, 4), s) not in done:
                        tasks.append(dict(stage=2, cond=c, gamma=g, seed=s, steps=a.steps))
        print(f"stage 2: {len(win)} conditions with a transition -> {len(tasks)} runs to do")
        if not a.dry_run:
            run_tasks(tasks, a.workers, runs_csv, "stage 2")
    print("done. next: python scripts/experiments/gamma_critical/analyze_gamma_critical.py")


if __name__ == "__main__":
    main()
