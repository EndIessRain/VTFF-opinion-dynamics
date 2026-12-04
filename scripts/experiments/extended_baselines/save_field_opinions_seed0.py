"""Save seed-0 terminal opinions of the field-augmented Sasahara model on COVID-19 and Synthetic HK.

Why: the appendix figure Fig_SI_KDE_grid has a "Sasahara + field" row for every
calibrated dataset. Terminal opinions were saved only for Reddit 2016
(terminal_opinions_field_augmented.npz, from save_field_augmented_opinions.py)
and, since 2026-09-28, for Reddit 2015 (outputs/reddit_remap/terminal_opinions_seed0.npz).
This script fills in COVID-19 and Synthetic HK.

The update loop is copied unchanged from field_augmented_sasahara.py
(Sasahara eps = 0.3, random rewiring, q = 0.1, mu = 0.5; VTFF dual field with
p_media = 0.4, lambda = 5, signals 0.1 / 0.9; 500 steps; field RNG seed + 777).
gamma follows the paper's dataset values: COVID-19 0.26, Synthetic HK 0.30.

Usage (repository root, well under a minute):
  python scripts/experiments/extended_baselines/save_field_opinions_seed0.py
Output:
  results/validation/extended_baselines/terminal_opinions_field_seed0_extra.npz
      keys: covid__Sasahara+field__seed0, synthetic_hk__Sasahara+field__seed0
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import datasets as ds  # noqa: E402
from sasahara import SasaharaModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("VTFF_DATA_ROOT", REPO_ROOT / "data" / "processed"))
OUT = REPO_ROOT / "results" / "validation" / "extended_baselines" / "terminal_opinions_field_seed0_extra.npz"
GAMMA = {"covid": 0.26, "synthetic_hk": 0.30}
P_MEDIA, LAM, SEED = 0.4, 5.0, 0


def load_SO(name, seed):
    if name == "synthetic_hk":
        g, x0, S = ds.load(name, seed=seed)
        Om = np.random.default_rng(seed + 10_000).beta(2, 2, len(x0))
        return g, x0, S, Om
    nodes = pd.read_csv(DATA_ROOT / name / "nodes.csv")
    g, x0, S = ds.load(name)
    return g, x0, S, nodes["Omega"].to_numpy(float)


def main():
    store = {}
    for name, gam in GAMMA.items():
        g, x0, S, Om = load_SO(name, SEED)
        m = SasaharaModel(g, 2 * x0 - 1, epsilon=0.3, q=0.1, mode="random", mu=0.5, seed=SEED)
        rng = np.random.default_rng(SEED + 777)
        for _ in range(500):
            m.step()
            u = (m.opinions + 1) / 2
            exposed = rng.random(len(u)) < P_MEDIA
            Gk = np.where(rng.random(len(u)) < 0.5, 0.1, 0.9)
            D = np.abs(u - Gk)
            du = gam * (Gk - u) * (1 - S) * np.tanh(LAM * (Om - D))
            u = np.clip(u + np.where(exposed, du, 0.0), 0, 1)
            m.opinions = 2 * u - 1
        xu = (np.clip(m.opinions, -1, 1) + 1) / 2
        store[f"{name}__Sasahara+field__seed{SEED}"] = xu
        print(f"{name}: terminal mean {xu.mean():.3f}, sd {xu.std():.3f}, "
              f"share in [0.4, 0.6] {np.mean((xu >= .4) & (xu <= .6)):.3f}", flush=True)
    np.savez_compressed(OUT, **store)
    print("saved", OUT)


if __name__ == "__main__":
    main()
