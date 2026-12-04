"""Top up HN from 10 to 20 seeds on Reddit 2015/2016 (common mapping) and the Bluesky backbone.

Why: HN was run with 10 seeds on these three inputs (every other model has 20).
This script runs only the missing seeds 10-19 with the same runner as the original
runs (run_bluesky_backbone_matrix.run_one), then merges them into the existing
result files. Seeds 0-9 are not rerun.

Each part must run in the Python that produced its existing seeds 0-9, because HN's
rewiring order differs between the two environments (checked 2026-11-17: seed 0 reproduces
bit for bit only in its original environment; DW reproduces in both):
  Reddit 2015/2016 (outputs/reddit_remap, 2026-09-26): system Python 3.11, F:\Python\python.exe
                                                      (no diptest; the dip column is NaN as before)
  Bluesky backbone (results/validation/bluesky):      vtff_env, Python 3.9
"run" refuses to start in the wrong interpreter.

Usage (repository root):
  vtff_env:   python scripts/experiments/hn_topup/run_hn_topup.py check
  system 3.11: python scripts/experiments/hn_topup/run_hn_topup.py run --part reddit --workers 20
  vtff_env:   python scripts/experiments/hn_topup/run_hn_topup.py run --part bluesky --workers 10
  vtff_env:   python scripts/experiments/hn_topup/run_hn_topup.py merge

Files updated by "merge" (copies of the old versions go to outputs/hn_topup/backup_before_merge/):
  outputs/reddit_remap/{runs.jsonl, aggregate.csv, checklist.csv, summary.txt}
  results/validation/reddit_remap/{runs.jsonl, aggregate.csv, checklist.csv, summary.txt}
  results/validation/bluesky/{runs_bluesky_backbone.csv, bluesky_backbone_matrix.csv,
                              backbone_signature_checklist.csv, merged_master_table.csv}
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for p in [ROOT, ROOT / "src", ROOT / "scripts" / "experiments",
          ROOT / "scripts" / "experiments" / "topology_generalization",
          ROOT / "scripts" / "experiments" / "extended_baselines",
          ROOT / "scripts" / "experiments" / "bluesky",
          ROOT / "scripts" / "experiments" / "reddit_remap"]:
    sys.path.insert(0, str(p))

import run_bluesky_backbone_matrix as rb  # noqa: E402
import run_reddit_remap_formal as rr  # noqa: E402
from assemble_bluesky_results import update_master_with_backbone_results  # noqa: E402

NEW_SEEDS = range(10, 20)
OUT = ROOT / "outputs" / "hn_topup"
RUNS = OUT / "runs.jsonl"
BACKUP = OUT / "backup_before_merge"

REMAP_OUT = ROOT / "outputs" / "reddit_remap"
REMAP_VAL = ROOT / "results" / "validation" / "reddit_remap"
BS = ROOT / "results" / "validation" / "bluesky"
BS_RUNS = BS / "runs_bluesky_backbone.csv"
BS_MATRIX = BS / "bluesky_backbone_matrix.csv"
BS_CHECK = BS / "backbone_signature_checklist.csv"
BS_MASTER = BS / "merged_master_table.csv"
BS_META = BS / "backbone_construction_metadata.json"
BS_DATASET = "bluesky2024_backbone"
REDDIT = ("reddit2015_remap", "reddit2016_remap")
PYTHON_FOR_PART = {"reddit": (3, 11), "bluesky": (3, 9)}


def bluesky_gamma() -> float:
    return float(json.loads(BS_META.read_text(encoding="utf-8"))[BS_DATASET]["gamma"])


def topup_jobs() -> list[dict]:
    jobs = []
    for ds in ("reddit2015_remap", "reddit2016_remap"):
        jobs += [dict(dataset=ds, model="HN", seed=s, gamma=rr.GAMMA, data_dir=str(rr.DATASETS[ds]))
                 for s in NEW_SEEDS]
    jobs += [dict(dataset=BS_DATASET, model="HN", seed=s, gamma=bluesky_gamma(),
                  data_dir=str(ROOT / "data" / "processed" / BS_DATASET)) for s in NEW_SEEDS]
    return jobs


def remap_jobs(hn_seeds: int) -> list[dict]:
    """Job list of run_reddit_remap_formal.py with HN at hn_seeds seeds."""
    jobs = rr.jobs(20)
    jobs = [j for j in jobs if j["model"] != "HN"]
    for ds in ("reddit2015_remap", "reddit2016_remap"):
        jobs += [dict(dataset=ds, model="HN", seed=s, gamma=rr.GAMMA, data_dir=str(rr.DATASETS[ds]))
                 for s in range(hn_seeds)]
    return jobs


def bluesky_main_jobs(hn_seeds: int) -> list[dict]:
    jobs = [j for j in rb.build_main_jobs(BS_DATASET, ROOT / "data" / "processed" / BS_DATASET, bluesky_gamma())
            if j["model"] != "HN"]
    jobs += [rb._job(BS_DATASET, ROOT / "data" / "processed" / BS_DATASET, bluesky_gamma(), "HN", s)
             for s in range(hn_seeds)]
    return jobs


def work(job: dict) -> dict:
    t = time.perf_counter()
    try:
        row = rb.run_one(job, ROOT, OUT / "_tmp")
    except Exception as exc:  # keep going; the error is recorded and the run can be repeated
        row = dict(dataset=job["dataset"], model=job["model"], seed=job["seed"],
                   gamma=job["gamma"], status="error", error=repr(exc)[:300])
    row["runtime_s"] = round(time.perf_counter() - t, 2)
    return row


def load_topup() -> pd.DataFrame:
    if not RUNS.exists():
        return pd.DataFrame(columns=["dataset", "model", "seed", "status"])
    d = pd.read_json(RUNS, lines=True)
    d = d.sort_values("status", key=lambda c: c.eq("ok")).drop_duplicates(
        ["dataset", "model", "seed"], keep="last")
    return d


# ---------------------------------------------------------------- tables
def remap_tables(runs: pd.DataFrame, hn_seeds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = runs.sort_values("status", key=lambda c: c.eq("ok")).drop_duplicates(
        ["dataset", "model", "seed"], keep="last")
    agg = rb.aggregate_runs(runs, remap_jobs(hn_seeds))
    return agg, rb.signature_checklist(agg)


def bluesky_tables(runs: pd.DataFrame, hn_seeds: int, old_matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = rb.aggregate_runs(runs, bluesky_main_jobs(hn_seeds))
    # keep the "source" label of the stored table (the stored file was relabelled after the run)
    src = old_matrix[old_matrix["dataset"].eq(BS_DATASET)].set_index("model")["source"]
    main["source"] = main["model"].map(src).fillna(main["source"])
    like = old_matrix[~old_matrix["dataset"].eq(BS_DATASET)]
    matrix = pd.concat([main, like], ignore_index=True, sort=False)
    matrix = matrix[old_matrix.columns.tolist() + [c for c in matrix.columns if c not in old_matrix.columns]]
    matrix = matrix.sort_values(["dataset", "model"]).reset_index(drop=True)
    return matrix, rb.signature_checklist(matrix)


def same(a: pd.DataFrame, b: pd.DataFrame, keys=("dataset", "model")) -> list[str]:
    a = a.set_index(list(keys)).sort_index()
    b = b.set_index(list(keys)).sort_index()
    out = []
    if list(a.index) != list(b.index):
        return [f"rows differ: {sorted(set(a.index) ^ set(b.index))}"]
    for c in a.columns:
        if c not in b.columns:
            out.append(f"column {c} missing in stored file")
            continue
        for k in a.index:
            x, y = a.at[k, c], b.at[k, c]
            if pd.isna(x) and pd.isna(y):
                continue
            try:
                if abs(float(x) - float(y)) <= 1e-9 * max(1.0, abs(float(y))):
                    continue
            except (TypeError, ValueError):
                if str(x) == str(y):
                    continue
            out.append(f"{k} {c}: recomputed {x} vs stored {y}")
    return out


# ---------------------------------------------------------------- commands
def cmd_check() -> None:
    ok = True
    runs = pd.read_json(REMAP_OUT / "runs.jsonl", lines=True)
    agg, chk = remap_tables(runs, hn_seeds=10)
    for name, new, old in (("reddit aggregate", agg, pd.read_csv(REMAP_OUT / "aggregate.csv")),
                           ("reddit checklist", chk, pd.read_csv(REMAP_OUT / "checklist.csv"))):
        diff = same(new, old)
        ok &= not diff
        print(f"{name}: {'IDENTICAL' if not diff else 'DIFFERENT'}", *diff[:5], sep="\n  ")
    old_m = pd.read_csv(BS_MATRIX)
    matrix, check = bluesky_tables(pd.read_csv(BS_RUNS), 10, old_m)
    for name, new, old in (("bluesky matrix", matrix, old_m),
                           ("bluesky checklist", check, pd.read_csv(BS_CHECK))):
        diff = same(new, old)
        ok &= not diff
        print(f"{name}: {'IDENTICAL' if not diff else 'DIFFERENT'}", *diff[:5], sep="\n  ")
    master = update_master_with_backbone_results(pd.read_csv(BS_MASTER), matrix)
    diff = same(master, pd.read_csv(BS_MASTER))
    ok &= not diff
    print(f"merged master: {'IDENTICAL' if not diff else 'DIFFERENT'}", *diff[:5], sep="\n  ")
    print("CHECK PASSED: the merge step reproduces the stored files." if ok else "CHECK FAILED: do not merge.")


def cmd_run(workers: int, part: str) -> None:
    need = PYTHON_FOR_PART[part]
    if sys.version_info[:2] != need:
        sys.exit(f"part '{part}' must run in Python {need[0]}.{need[1]} (this is {sys.version.split()[0]}, "
                 f"{sys.executable}); see the top of this file")
    OUT.mkdir(parents=True, exist_ok=True)
    done = load_topup()
    done = set(zip(*[done.loc[done["status"].eq("ok"), k] for k in ("dataset", "model", "seed")]))
    mine = [j for j in topup_jobs() if (j["dataset"] in REDDIT) == (part == "reddit")]
    todo = [j for j in mine if (j["dataset"], j["model"], j["seed"]) not in done]
    todo.sort(key=lambda j: j["dataset"] != BS_DATASET)  # slow Bluesky runs first
    print(f"{len(todo)} runs to do (of {len(mine)} in part '{part}') on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            r["python"] = sys.version.split()[0]
            with open(RUNS, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            print(f"[{i}/{len(todo)}] {r['dataset']} seed {r['seed']}: {r.get('status')} "
                  f"({r['runtime_s']:.0f} s; elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    d = load_topup()
    d = d[d["dataset"].isin(REDDIT) == (part == "reddit")] if len(d) else d
    n_ok = int(d["status"].eq("ok").sum()) if len(d) else 0
    print(f"finished part '{part}': {n_ok}/{len(mine)} runs ok" +
          ("" if n_ok == len(mine) else "  -> rerun the same command to repeat the failed runs"))


def cmd_merge() -> None:
    new = load_topup()
    new = new[new["status"].eq("ok")]
    if len(new) != len(topup_jobs()):
        sys.exit(f"only {len(new)}/{len(topup_jobs())} top-up runs are ok; run 'run' again first")
    if BACKUP.exists():
        sys.exit(f"{BACKUP} exists: merge was already done. Restore from it before merging again.")
    BACKUP.mkdir(parents=True)
    for f in [*(REMAP_OUT / n for n in ("runs.jsonl", "aggregate.csv", "checklist.csv", "summary.txt")),
              BS_RUNS, BS_MATRIX, BS_CHECK, BS_MASTER]:
        tag = "outputs_reddit_remap" if f.parent == REMAP_OUT else f.parent.name
        shutil.copy2(f, BACKUP / f"{tag}__{f.name}")
    for f in REMAP_VAL.glob("*"):
        if f.is_file():
            shutil.copy2(f, BACKUP / f"validation_reddit_remap__{f.name}")

    # Reddit 2015 / 2016, common mapping
    reddit_new = new[new["dataset"].isin(REDDIT)].drop(columns=["python"], errors="ignore")
    with open(REMAP_OUT / "runs.jsonl", "a", encoding="utf-8") as fh:
        for r in reddit_new.to_dict("records"):
            fh.write(json.dumps({k: v for k, v in r.items() if not (isinstance(v, float) and pd.isna(v))},
                                default=float) + "\n")
    rr.summarize(REMAP_OUT, remap_jobs(hn_seeds=20))
    for n in ("runs.jsonl", "aggregate.csv", "checklist.csv", "summary.txt"):
        shutil.copy2(REMAP_OUT / n, REMAP_VAL / n)

    # Bluesky backbone
    old_runs = pd.read_csv(BS_RUNS)
    bs_new = new[new["dataset"].eq(BS_DATASET)].reindex(columns=old_runs.columns)
    runs = pd.concat([old_runs, bs_new], ignore_index=True).sort_values(["dataset", "model", "seed"])
    runs.to_csv(BS_RUNS, index=False)
    matrix, check = bluesky_tables(runs, 20, pd.read_csv(BS_MATRIX))
    matrix.to_csv(BS_MATRIX, index=False)
    check.to_csv(BS_CHECK, index=False)
    update_master_with_backbone_results(pd.read_csv(BS_MASTER), matrix).to_csv(BS_MASTER, index=False)

    print("\nHN after the top-up:")
    show = ["dataset", "model", "n_seeds", "sig_delayed_t0", "sig_gl_meso", "sig_bimodal", "sig_vacuum",
            "gl_meso_mean", "bimodal_rate"]
    rc = pd.read_csv(REMAP_OUT / "checklist.csv")
    print(pd.concat([rc[rc["model"].eq("HN")], check[check["model"].eq("HN")]])[show].to_string(index=False))
    print(f"\nold files are in {BACKUP}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--part", choices=("reddit", "bluesky"), required=True)
    r.add_argument("--workers", type=int, default=10)
    sub.add_parser("merge")
    a = ap.parse_args()
    {"check": cmd_check, "merge": cmd_merge}.get(a.cmd, lambda: cmd_run(a.workers, a.part))()


if __name__ == "__main__":
    main()
