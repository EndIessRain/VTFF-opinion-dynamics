# -*- coding: utf-8 -*-
"""
附录参数敏感性图（SIFig2）的补跑：把原来没保存的逐次轨迹存下来
==============================================================
原图由 scripts/figures/legacy/generate_SI_sensitivity.py 生成，它把模拟和画图写在一起，
没有保存数据。这里用完全相同的模型、参数和种子重跑一遍，只保存轨迹，画图交给
figures/paper/fig_si_sensitivity.py。

模型：src/vtff_legacy/model_refactored.py
固定参数（与原脚本一致）：Holme-Kim，N=1000，M=4，p_triad=0.3，mu=0.3，alpha=1，
  fission_interval=10，min_cluster_size=10，gamma=0.25，p_media=0.2，G_signal=[0.1, 0.9]，
  等概率接触，lambda_tanh=5.0，500 步。
两组扫描，每个取值 20 次：
  epsilon  in {0.3, 0.5, 0.7}（sigma_th=0.06），种子 = rep*1000 + int(epsilon*100)
  sigma_th in {0.03, 0.06, 0.10}（epsilon=0.5），种子 = rep*2000 + int(sigma_th*1000)
与原脚本相比只多做一件事：同时固定 Python random 的种子（networkx 生成网络时用它），
使结果逐次可重复。

用法（仓库根目录，20 核约 2–3 分钟）：
  python scripts/experiments/legacy_reruns/run_sensitivity_trajectories.py --workers 20
输出：results/validation/legacy_reruns/sensitivity_trajectories.csv
  列：param_name, param_value, repeat, seed, step, global_variance, local_variance, n_communities
  （每 5 步记一次，外加第 500 步）
"""
import argparse
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT_DIR = os.path.join(ROOT, "results", "validation", "legacy_reruns")

REPEATS, STEPS, RECORD_EVERY = 20, 500, 5
INIT = dict(N=1000, M=4, epsilon=0.5, mu=0.3, p_triad=0.3, alpha=1.0,
            fission_interval=10, min_cluster_size=10, network_type="Holme-Kim")
STEP = dict(gamma=0.25, p_media=0.2, G_signal=[0.1, 0.9], signal_weights=[0.5, 0.5],
            sigma_th=0.06, lambda_tanh=5.0)
EPSILON_VALUES = [0.3, 0.5, 0.7]
SIGMA_TH_VALUES = [0.03, 0.06, 0.10]


def tasks():
    out = []
    for v in EPSILON_VALUES:
        for rep in range(REPEATS):
            out.append(("epsilon", v, rep, rep * 1000 + int(v * 100)))
    for v in SIGMA_TH_VALUES:
        for rep in range(REPEATS):
            out.append(("sigma_th", v, rep, rep * 2000 + int(v * 1000)))
    return out


def run_one(task):
    from vtff_legacy.model_refactored import OpinionNetwork
    name, value, rep, seed = task
    random.seed(seed)
    np.random.seed(seed)
    init = dict(INIT, seed=seed)
    step = dict(STEP)
    if name == "epsilon":
        init["epsilon"] = value
    else:
        step["sigma_th"] = value
    net = OpinionNetwork(**init)
    rows = []
    for t in range(1, STEPS + 1):
        net.step(**step)
        if t % RECORD_EVERY == 0 or t == 1:
            m = net.get_metrics()
            rows.append((name, value, rep, seed, t, m["global_variance"], m["local_variance"], m["n_communities"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    tl = tasks()
    print(f"{len(tl)} runs")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(run_one, tl))
    df = pd.DataFrame([r for rows in res for r in rows],
                      columns=["param_name", "param_value", "repeat", "seed", "step",
                               "global_variance", "local_variance", "n_communities"])
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "sensitivity_trajectories.csv")
    df.to_csv(p, index=False)
    fin = df[df.step == STEPS].groupby(["param_name", "param_value"])[
        ["global_variance", "local_variance", "n_communities"]].mean()
    print(fin.to_string())
    print("saved", p)


if __name__ == "__main__":
    main()
