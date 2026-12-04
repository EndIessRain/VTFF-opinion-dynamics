# -*- coding: utf-8 -*-
"""
旧版模型（src/vtff_legacy/model_refactored.py）的两项补跑，把原来没保存的轨迹存下来
====================================================================================
统一参数（与旧的 sweep_config.py、Fig3、Fig5 脚本一致）：
  N=1000 BA 网络，p_media=0.30，G_signal=[0.1, 0.9]，等概率接触，lambda_tanh=5.0，sigma_th=0.06，500 步。

子命令：
  pressure_valve   Fig3：gamma=0.25，允许裂变 20 次（种子 2000–2019）+ 禁止裂变 20 次（种子 2100–2119），
                   每 5 步记一次全局方差、局部方差、群体数。
                   输出 results/validation/legacy_reruns/pressure_valve_trajectories.csv
  heatmap          Fig2_Under 缺的 gamma=0.05 轨迹：每一步记录全部节点意见。
                   输出 results/validation/legacy_reruns/opinions_gamma0.05.csv
                   （列与 results/legacy 里的 Result_Gamma*.csv 对齐：step, global_variance,
                     local_variance, n_communities, opinions[分号分隔]）

两个随机源（numpy 与 Python random）都用种子固定，结果可逐种子重复。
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

PARAMS = dict(p_media=0.30, G_signal=[0.1, 0.9], sigma_th=0.06, lambda_tanh=5.0)
N_AGENTS, T_MAX = 1000, 500


def make_net(seed):
    from vtff_legacy.model_refactored import OpinionNetwork
    random.seed(seed)
    np.random.seed(seed)
    return OpinionNetwork(N=N_AGENTS, seed=seed)


def run_pressure_valve_one(args):
    seed, fission_enabled, gamma = args
    net = make_net(seed)
    rows = []
    for t in range(T_MAX):
        if fission_enabled:
            net.step(gamma=gamma, **PARAMS)
        else:
            # 与旧脚本一致：保留意见更新，跳过结构裂变
            net.t += 1
            net._internal_dynamics()
            net._external_dynamics(gamma, PARAMS["p_media"], PARAMS["G_signal"], None, PARAMS["lambda_tanh"])
            net.opinions = np.clip(net.opinions, 0.0, 1.0)
        if t % 5 == 0:
            m = net.get_metrics()
            rows.append(("VTFF" if fission_enabled else "No-Fission", seed, t,
                         m["global_variance"], m["local_variance"], m["n_communities"]))
    return rows


def cmd_pressure_valve(gamma=0.25, n_runs=20, workers=20):
    tasks = [(2000 + i, True, gamma) for i in range(n_runs)] + [(2100 + i, False, gamma) for i in range(n_runs)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_pressure_valve_one, tasks))
    df = pd.DataFrame([r for rows in results for r in rows],
                      columns=["condition", "seed", "step", "global_variance", "local_variance", "n_communities"])
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, "pressure_valve_trajectories.csv")
    df.to_csv(p, index=False)
    fin = df[df.step == df.step.max()].groupby("condition")[["global_variance", "local_variance", "n_communities"]].mean()
    print(fin.to_string())
    print("saved", p)


def cmd_heatmap(gamma=0.05, seed=3005):
    net = make_net(seed)
    rows = []
    for t in range(T_MAX + 1):
        if t > 0:
            net.step(gamma=gamma, **PARAMS)
        m = net.get_metrics()
        rows.append((t, m["global_variance"], m["local_variance"], m["n_communities"],
                     ";".join(f"{x:.6f}" for x in m["opinions"])))
    df = pd.DataFrame(rows, columns=["step", "global_variance", "local_variance", "n_communities", "opinions"])
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"opinions_gamma{gamma:.2f}.csv")
    df.to_csv(p, index=False)
    print(df[["step", "global_variance", "n_communities"]].iloc[[0, 100, 250, 500]].to_string())
    print("saved", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pressure_valve", "heatmap"])
    ap.add_argument("--gamma", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "pressure_valve":
        cmd_pressure_valve(gamma=a.gamma or 0.25)
    else:
        cmd_heatmap(gamma=a.gamma or 0.05)
