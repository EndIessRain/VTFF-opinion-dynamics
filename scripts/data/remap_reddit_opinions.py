"""Common initial-opinion mapping for the two Reddit networks.

The published reddit2016 x0 is reproduced by a linear map of lr_skew (the
left/right skew of a community's links to political subreddits) plus noise:
    x0 = clip(0.4897 + 0.1933 * lr_skew + N(0, 0.0639^2), 0, 1)
The three constants were fitted once on data/processed/reddit2016/nodes.csv
(least squares on all 4,499 nodes) and then fixed before any model run.
The same map, unchanged, is applied here to reddit2015 (and to reddit2016 as a
check that it reproduces the published input). Edges are copied unchanged.

Why: the original reddit2015 x0 set 93% of nodes to one value (0.5039) and
pushed the 7% politically active nodes to 0.10 / 0.92, so that its variance
matched 2016. That step erased the real difference between the two years.

Usage (repository root):  python scripts/data/remap_reddit_opinions.py
"""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "processed"
A, B, SD, SEED = 0.4897, 0.1933, 0.0639, 20260926

for year in ("2015", "2016"):
    src, dst = D / f"reddit{year}", D / f"reddit{year}_remap"
    dst.mkdir(exist_ok=True)
    n = pd.read_csv(src / "nodes.csv")
    rng = np.random.default_rng(SEED)
    n["x0_original"] = n["x0"]
    n["x0"] = np.clip(A + B * n["lr_skew"] + rng.normal(0, SD, len(n)), 0, 1)
    n.to_csv(dst / "nodes.csv", index=False)
    shutil.copy(src / "edges.csv", dst / "edges.csv")
    x = n["x0"]
    print(f"reddit{year}_remap: N={len(n)}  var={x.var(ddof=0):.4f}  "
          f"share in [0.4,0.6]={((x >= .4) & (x <= .6)).mean():.3f}  "
          f"politically active (lr_skew!=0)={(n['lr_skew'] != 0).mean():.3f}")
