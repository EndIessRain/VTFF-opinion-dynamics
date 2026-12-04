"""Save terminal opinions (seed 0) of all nine models on Reddit 2015 (unified mapping).

Why: the appendix figure Fig_SI_KDE_grid shows seed-0 terminal opinion
distributions for every model on every calibrated dataset. Its Reddit 2015
column must use the unified mapping (data/processed/reddit2015_remap), but the
formal comparison (run_reddit_remap_formal.py) only stored summary metrics.

This script repeats seed 0 of that comparison with exactly the same runner
(run_bluesky_backbone_matrix.run_one, gamma = 0.55, 500 steps) and stores the
terminal opinion vector of each model. Nothing else is changed.

Usage (repository root, about 3-4 minutes):
  python scripts/experiments/reddit_remap/save_terminal_opinions_2015.py
Output:
  outputs/reddit_remap/terminal_opinions_seed0.npz
      keys: <model> -> terminal opinions (Baumann on its native scale)
            initial -> initial opinions x0
            native  -> list of models stored on their native scale
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for p in [ROOT, ROOT / "src", ROOT / "scripts" / "experiments",
          ROOT / "scripts" / "experiments" / "topology_generalization",
          ROOT / "scripts" / "experiments" / "extended_baselines",
          ROOT / "scripts" / "experiments" / "bluesky"]:
    sys.path.insert(0, str(p))

try:  # the dip test is not needed here
    import diptest  # noqa: F401
except ImportError:
    _stub = types.ModuleType("diptest")
    _stub.diptest = lambda x: (math.nan, math.nan)
    sys.modules["diptest"] = _stub

import metrics  # noqa: E402  (extended_baselines/metrics.py, used by run_one)
import run_bluesky_backbone_matrix as rb  # noqa: E402

MODELS = ["VTFF", "DW", "HK", "HN", "KB", "FJ", "Baumann", "Sasahara", "Sasahara+field"]
DATA_DIR = ROOT / "data" / "processed" / "reddit2015_remap"
OUT = ROOT / "outputs" / "reddit_remap"

_captured: dict = {}
_orig_terminal_metrics = metrics.terminal_metrics


def _capture(*args, **kwargs):
    """Record the terminal opinion vector that run_one passes to the metrics."""
    if kwargs.get("x_native") is not None:
        _captured["x"], _captured["native"] = np.asarray(kwargs["x_native"], float), True
    elif kwargs.get("x_unit") is not None:
        _captured["x"], _captured["native"] = np.asarray(kwargs["x_unit"], float), False
    return _orig_terminal_metrics(*args, **kwargs)


metrics.terminal_metrics = _capture


def main():
    if not (DATA_DIR / "nodes.csv").exists():
        sys.exit("missing data/processed/reddit2015_remap; run scripts/data/remap_reddit_opinions.py")
    OUT.mkdir(parents=True, exist_ok=True)
    store, native, rows = {}, [], []
    store["initial"] = pd.read_csv(DATA_DIR / "nodes.csv")["x0"].to_numpy(float)
    for m in MODELS:
        t = time.perf_counter()
        _captured.clear()
        job = dict(dataset="reddit2015_remap", model=m, seed=0, gamma=0.55, data_dir=str(DATA_DIR))
        row = rb.run_one(job, ROOT, OUT / "_tmp")
        store[m] = _captured["x"]
        if _captured["native"]:
            native.append(m)
        rows.append((m, row.get("gl_ratio_meso"), row.get("n_communities")))
        print(f"{m:15s} done in {time.perf_counter() - t:5.1f} s   "
              f"G/L(meso) {row.get('gl_ratio_meso'):.2f}   communities {row.get('n_communities')}", flush=True)
    store["native"] = np.array(native)
    np.savez_compressed(OUT / "terminal_opinions_seed0.npz", **store)
    print("saved", OUT / "terminal_opinions_seed0.npz")


if __name__ == "__main__":
    main()
