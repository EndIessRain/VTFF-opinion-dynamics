"""Reddit 2015 vs 2016 with one common opinion mapping and identical model settings.

Runs all nine models at gamma = 0.55 on
  reddit2015_remap  (2015 network, x0 from the common lr_skew mapping)
  reddit2016_remap  (2016 network, same mapping)
and VTFF alone on the original reddit2016 input as a reference.
Seeds: 20 per model (HN: 10, as in the other matrices). 500 steps.
Each run uses the repository runner `run_one` from
scripts/experiments/topology_generalization/run_bluesky_backbone_matrix.py,
so the metrics and the four-signature checklist are exactly the paper's.

Before the first run, create the remapped inputs:
  python scripts/data/remap_reddit_opinions.py
Then (repository root):
  python scripts/experiments/reddit_remap/run_reddit_remap_formal.py --workers 20
Resumable: rerun the same command after an interruption.

Outputs in outputs/reddit_remap/:
  runs.jsonl      one line per run
  aggregate.csv   mean/sd per dataset x model
  checklist.csv   four-signature checklist per dataset x model
  summary.txt     the 2015 vs 2016 comparison in plain text
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for p in [ROOT, ROOT / "src", ROOT / "scripts" / "experiments",
          ROOT / "scripts" / "experiments" / "topology_generalization",
          ROOT / "scripts" / "experiments" / "extended_baselines",
          ROOT / "scripts" / "experiments" / "bluesky"]:
    sys.path.insert(0, str(p))

# Hartigan's dip test is only a supplementary column; it is not used by the
# four-signature checklist. If the package is missing, record NaN instead of failing.
try:
    import diptest  # noqa: F401
    HAVE_DIPTEST = True
except ImportError:
    import math as _math
    import types as _types
    _stub = _types.ModuleType("diptest")
    _stub.diptest = lambda x: (_math.nan, _math.nan)
    sys.modules["diptest"] = _stub
    HAVE_DIPTEST = False

GAMMA = 0.55
MODELS = ["VTFF", "HN", "KB", "DW", "HK", "FJ", "Baumann", "Sasahara", "Sasahara+field"]
DATASETS = {"reddit2015_remap": ROOT / "data" / "processed" / "reddit2015_remap",
            "reddit2016_remap": ROOT / "data" / "processed" / "reddit2016_remap",
            "reddit2016": ROOT / "data" / "processed" / "reddit2016"}
# rough seconds per run, only to start slow jobs early
COST = {"Sasahara": 36, "Sasahara+field": 36, "HN": 42, "VTFF": 28, "HK": 17, "DW": 7,
        "KB": 2, "FJ": 1, "Baumann": 2}


def jobs(seeds: int, only: list[str] | None = None) -> list[dict]:
    out = []
    for ds, folder in DATASETS.items():
        models = ["VTFF"] if ds == "reddit2016" else MODELS
        if only:
            models = [m for m in models if m in only]
        for m in models:
            for s in range(10 if m == "HN" else seeds):
                out.append(dict(dataset=ds, model=m, seed=s, gamma=GAMMA, data_dir=str(folder)))
    return out


def work(job: dict) -> dict:
    import run_bluesky_backbone_matrix as rb
    t = time.perf_counter()
    try:
        row = rb.run_one(job, ROOT, ROOT / "outputs" / "reddit_remap" / "_tmp")
    except Exception as exc:
        row = dict(dataset=job["dataset"], model=job["model"], seed=job["seed"],
                   gamma=job["gamma"], status="error", error=repr(exc)[:300])
    row["runtime_s"] = round(time.perf_counter() - t, 2)
    return row


def summarize(out: Path, all_jobs: list[dict]) -> None:
    import run_bluesky_backbone_matrix as rb
    runs = pd.read_json(out / "runs.jsonl", lines=True)
    runs = runs.sort_values("status", key=lambda c: c.eq("ok")).drop_duplicates(
        ["dataset", "model", "seed"], keep="last")  # an ok row wins over an earlier error row
    n_err = int((runs["status"] != "ok").sum())
    if n_err:
        print(f"WARNING: {n_err} runs still failed. First error: "
              f"{runs.loc[runs['status'] != 'ok', 'error'].iloc[0]}")
        if n_err == len(runs):
            print("All runs failed; no summary written. Fix the error above and rerun.")
            return
    agg = rb.aggregate_runs(runs, all_jobs)
    chk = rb.signature_checklist(agg)
    agg.to_csv(out / "aggregate.csv", index=False)
    chk.to_csv(out / "checklist.csv", index=False)
    ok = runs[runs["status"] == "ok"]
    lines = [f"Reddit 2015 vs 2016, common opinion mapping, gamma = {GAMMA}, 500 steps", ""]
    lines.append("VTFF fission per dataset (fission = t0 recorded):")
    for ds in DATASETS:
        v = ok[(ok["dataset"] == ds) & (ok["model"] == "VTFF")]
        if len(v):
            nf = int(v["t0_rewire_5pct"].notna().sum())
            lines.append(f"  {ds:>18s}: {nf}/{len(v)} split   init var {v['init_global_variance'].mean():.4f}   "
                         f"t0 {v['t0_rewire_5pct'].mean():.1f}   G/L(comp) {v['gl_ratio_components'].mean():.2f}   "
                         f"G/L(meso) {v['gl_ratio_meso'].mean():.2f}   communities {v['n_communities'].mean():.2f}")
    lines += ["", "Four-signature checklist (count of passed signatures):"]
    for _, r in chk.iterrows():
        if not r.get("n_seeds", 0):
            lines.append(f"  {r['dataset']:>18s} {r['model']:>15s}: no successful runs")
            continue
        n = int(r["sig_delayed_t0"]) + int(r["sig_gl_meso"]) + int(r["sig_bimodal"]) + int(r["sig_vacuum"])
        lines.append(f"  {r['dataset']:>18s} {r['model']:>15s}: {n}/4   "
                     f"(t0 {r['sig_delayed_t0']}, G/L {r['sig_gl_meso']}, bimodal {r['sig_bimodal']}, "
                     f"vacuum {r['sig_vacuum']})   G/L meso {r['gl_meso_mean']:.2f}")
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--models", default="", help="optional comma list, e.g. VTFF")
    a = ap.parse_args()
    for ds, folder in DATASETS.items():
        if not (folder / "nodes.csv").exists():
            sys.exit(f"missing {folder}; run: python scripts/data/remap_reddit_opinions.py")
    if not HAVE_DIPTEST:
        print("note: package 'diptest' not installed -> dip columns will be NaN "
              "(the checklist does not use them). Optional: pip install diptest")
    out = ROOT / "outputs" / "reddit_remap"
    out.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs(a.seeds, a.models.split(",") if a.models else None)
    runs_csv = out / "runs.jsonl"
    if not a.summary_only:
        done = set()
        if runs_csv.exists():
            d = pd.read_json(runs_csv, lines=True)
            d = d[d["status"] == "ok"]
            done = set(zip(d["dataset"], d["model"], d["seed"]))
        todo = [j for j in all_jobs if (j["dataset"], j["model"], j["seed"]) not in done]
        random.Random(0).shuffle(todo)
        todo.sort(key=lambda j: -COST.get(j["model"], 10))  # slow jobs first
        est = sum(COST.get(j["model"], 10) for j in todo) / max(a.workers, 1) / 60
        print(f"{len(todo)} runs to do (of {len(all_jobs)}); rough estimate {est:.0f} min on {a.workers} cores")
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(todo), unit="run", dynamic_ncols=True, smoothing=0.05)
        except ImportError:
            bar = None
        rows, t0 = [], time.time()
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(work, j) for j in todo]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                with open(runs_csv, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, default=float) + "\n")
                if bar:
                    bar.update(1)
                    bar.set_postfix(last=f"{r['dataset'][:10]}/{r['model']}", status=r.get("status"))
                elif i % 10 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"{i}/{len(todo)}  elapsed {el/60:.1f} min  remaining ~{el/i*(len(todo)-i)/60:.1f} min",
                          flush=True)
        if bar:
            bar.close()
    summarize(out, all_jobs)


if __name__ == "__main__":
    main()
