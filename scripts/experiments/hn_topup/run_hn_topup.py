"""Top up HN from 10 to 20 seeds on the Bluesky backbone.

run_bluesky_backbone_matrix.py runs HN with 10 seeds (every other model has 20).
This script runs seeds 10-19 with the same runner (run_bluesky_backbone_matrix.run_one)
and merges them into the result files. Seeds 0-9 are not rerun.

Usage (repository root):
  python scripts/experiments/hn_topup/run_hn_topup.py run --workers 10
  python scripts/experiments/hn_topup/run_hn_topup.py merge
  python scripts/experiments/hn_topup/run_hn_topup.py check   # recomputes the tables from the run file

Files updated by "merge" (copies of the old versions go to outputs/hn_topup/backup_before_merge/):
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
          ROOT / "scripts" / "experiments" / "bluesky"]:
    sys.path.insert(0, str(p))

import run_bluesky_backbone_matrix as rb  # noqa: E402
from assemble_bluesky_results import update_master_with_backbone_results  # noqa: E402

NEW_SEEDS = range(10, 20)
OUT = ROOT / "outputs" / "hn_topup"
RUNS = OUT / "runs.jsonl"
BACKUP = OUT / "backup_before_merge"

BS = ROOT / "results" / "validation" / "bluesky"
BS_RUNS = BS / "runs_bluesky_backbone.csv"
BS_MATRIX = BS / "bluesky_backbone_matrix.csv"
BS_CHECK = BS / "backbone_signature_checklist.csv"
BS_MASTER = BS / "merged_master_table.csv"
BS_META = BS / "backbone_construction_metadata.json"
BS_DATASET = "bluesky2024_backbone"


def bluesky_gamma() -> float:
    return float(json.loads(BS_META.read_text(encoding="utf-8"))[BS_DATASET]["gamma"])


def topup_jobs() -> list[dict]:
    return [dict(dataset=BS_DATASET, model="HN", seed=s, gamma=bluesky_gamma(),
                 data_dir=str(ROOT / "data" / "processed" / BS_DATASET)) for s in NEW_SEEDS]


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
    old_m = pd.read_csv(BS_MATRIX)
    matrix, check = bluesky_tables(pd.read_csv(BS_RUNS), 20, old_m)
    for name, new, old in (("bluesky matrix", matrix, old_m),
                           ("bluesky checklist", check, pd.read_csv(BS_CHECK))):
        diff = same(new, old)
        ok &= not diff
        print(f"{name}: {'IDENTICAL' if not diff else 'DIFFERENT'}", *diff[:5], sep="\n  ")
    master = update_master_with_backbone_results(pd.read_csv(BS_MASTER), matrix)
    diff = same(master, pd.read_csv(BS_MASTER))
    ok &= not diff
    print(f"merged master: {'IDENTICAL' if not diff else 'DIFFERENT'}", *diff[:5], sep="\n  ")
    print("CHECK PASSED: the stored tables follow from the run file." if ok else "CHECK FAILED.")


def cmd_run(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = load_topup()
    done = set(zip(*[done.loc[done["status"].eq("ok"), k] for k in ("dataset", "model", "seed")]))
    mine = topup_jobs()
    todo = [j for j in mine if (j["dataset"], j["model"], j["seed"]) not in done]
    print(f"{len(todo)} runs to do (of {len(mine)}) on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            with open(RUNS, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            print(f"[{i}/{len(todo)}] {r['dataset']} seed {r['seed']}: {r.get('status')} "
                  f"({r['runtime_s']:.0f} s; elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    d = load_topup()
    n_ok = int(d["status"].eq("ok").sum()) if len(d) else 0
    print(f"finished: {n_ok}/{len(mine)} runs ok" +
          ("" if n_ok == len(mine) else "  -> rerun the same command to repeat the failed runs"))


def cmd_merge() -> None:
    new = load_topup()
    new = new[new["status"].eq("ok") & new["dataset"].eq(BS_DATASET)]
    if len(new) != len(topup_jobs()):
        sys.exit(f"only {len(new)}/{len(topup_jobs())} top-up runs are ok; run 'run' again first")
    if BACKUP.exists():
        sys.exit(f"{BACKUP} exists: merge was already done. Restore from it before merging again.")
    BACKUP.mkdir(parents=True)
    for f in [BS_RUNS, BS_MATRIX, BS_CHECK, BS_MASTER]:
        shutil.copy2(f, BACKUP / f"{f.parent.name}__{f.name}")

    old_runs = pd.read_csv(BS_RUNS)
    bs_new = new.reindex(columns=old_runs.columns)
    runs = pd.concat([old_runs, bs_new], ignore_index=True).sort_values(["dataset", "model", "seed"])
    runs.to_csv(BS_RUNS, index=False)
    matrix, check = bluesky_tables(runs, 20, pd.read_csv(BS_MATRIX))
    matrix.to_csv(BS_MATRIX, index=False)
    check.to_csv(BS_CHECK, index=False)
    update_master_with_backbone_results(pd.read_csv(BS_MASTER), matrix).to_csv(BS_MASTER, index=False)

    print("\nHN after the top-up:")
    show = ["dataset", "model", "n_seeds", "sig_delayed_t0", "sig_gl_meso", "sig_bimodal", "sig_vacuum",
            "gl_meso_mean", "bimodal_rate"]
    print(check[check["model"].eq("HN")][show].to_string(index=False))
    print(f"\nold files are in {BACKUP}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=10)
    sub.add_parser("merge")
    a = ap.parse_args()
    {"check": cmd_check, "merge": cmd_merge}.get(a.cmd, lambda: cmd_run(a.workers))()


if __name__ == "__main__":
    main()
