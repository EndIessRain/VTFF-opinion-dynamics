# -*- coding: utf-8 -*-
"""
补存 Sasahara+field 的终态意见（供 KDE 图使用）
===============================================
与 field_augmented_sasahara.py 的运行方式、参数、种子完全一致（reddit2016：gamma=0.55，5 个种子），
只是把第 500 步的意见向量存下来。原脚本只存了统计指标，没有存意见。
输出：results/validation/extended_baselines/terminal_opinions_field_augmented.npz
      键名 reddit2016__Sasahara+field__seed{k}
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

REPO_ROOT = HERE.parents[2]
DATA_ROOT = REPO_ROOT / "data" / "processed"
OUT = REPO_ROOT / "results" / "validation" / "extended_baselines" / "terminal_opinions_field_augmented.npz"
GAMMA = {"reddit2016": 0.55, "synthetic_hk": 0.30}
P_MEDIA, LAM = 0.4, 5.0


def run(name, seed):
    if name == "synthetic_hk":
        g, x0, S = ds.load(name, seed=seed)
        Om = np.random.default_rng(seed + 10_000).beta(2, 2, len(x0))
    else:
        g, x0, S = ds.load(name)
        Om = pd.read_csv(DATA_ROOT / name / "nodes.csv")["Omega"].to_numpy(float)
    m = SasaharaModel(g, 2 * x0 - 1, epsilon=0.3, q=0.1, mode="random", mu=0.5, seed=seed)
    rng = np.random.default_rng(seed + 777)
    gam = GAMMA[name]
    for _ in range(500):
        m.step()
        u = (m.opinions + 1) / 2
        exposed = rng.random(len(u)) < P_MEDIA
        Gk = np.where(rng.random(len(u)) < 0.5, 0.1, 0.9)
        D = np.abs(u - Gk)
        du = gam * (Gk - u) * (1 - S) * np.tanh(LAM * (Om - D))
        u = np.clip(u + np.where(exposed, du, 0.0), 0, 1)
        m.opinions = 2 * u - 1
    return (np.clip(m.opinions, -1, 1) + 1) / 2


if __name__ == "__main__":
    store = {}
    for name in sys.argv[1:] or ["reddit2016"]:
        for seed in range(5):
            x = run(name, seed)
            store[f"{name}__Sasahara+field__seed{seed}"] = x
            print(name, seed, "var", round(float(np.var(x)), 4), flush=True)
    np.savez_compressed(OUT, **store)
    print("saved", OUT)
