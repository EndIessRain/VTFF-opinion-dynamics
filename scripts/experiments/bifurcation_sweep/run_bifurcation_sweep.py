# -*- coding: utf-8 -*-
"""
临界点分岔实验：大样本重跑
==========================
条件与 scripts/figures/legacy/generate_bifurcation_figure.py 完全一致：
  旧版模型 src/vtff_legacy/model_refactored.py（BA 网络，N=1000）
  gamma=0.20, p_media=0.3, G_signal=[0.1, 0.9], sigma_th=0.06, lambda_tanh=5.0
  T_MAX=500，种子 1000, 1001, ...（前 20 个就是论文原图的种子；但原脚本没有固定 networkx 的
  随机源，所以原图的 20 条曲线本来就无法逐种子复现，只能在统计意义上复现，见 run_one 里的说明）

输出（results/validation/bifurcation_sweep/）：
  summary.csv              每个种子一行：终态群体数、终态全局方差、首次裂变时刻、结局
  trajectories.csv         每个种子每 10 步一行：全局方差、局部方差、群体数
  run_config.json          本次运行的参数

用法：
  python scripts/experiments/bifurcation_sweep/run_bifurcation_sweep.py --n-runs 200 --workers 16
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

CONFIG = dict(N_AGENTS=1000, GAMMA=0.20, LAMBDA_TANH=5.0, SIGMA_TH=0.06,
              P_MEDIA=0.3, G_SIGNAL=[0.1, 0.9], T_MAX=500, SEED_START=1000,
              SAMPLE_EVERY=10)
OUT_DIR = os.path.join(ROOT, "results", "validation", "bifurcation_sweep")


def run_one(seed):
    import random
    from vtff_legacy.model_refactored import OpinionNetwork
    c = CONFIG
    # 旧版模型只调用了 np.random.seed；networkx 生成 BA 网络用的是 Python 自带的 random 模块，
    # 不设置的话同一个种子每次跑出来的网络都不一样（这就是论文原图 20 次无法逐种子复现的原因）。
    # 这里把两个随机源都固定，保证本脚本的结果可以逐种子重复。
    random.seed(seed)
    net = OpinionNetwork(N=c["N_AGENTS"], seed=seed)
    rows = []
    for t in range(c["T_MAX"]):
        net.step(gamma=c["GAMMA"], p_media=c["P_MEDIA"], G_signal=c["G_SIGNAL"],
                 sigma_th=c["SIGMA_TH"], lambda_tanh=c["LAMBDA_TANH"])
        if t % c["SAMPLE_EVERY"] == 0:
            m = net.get_metrics()
            rows.append((seed, t, m["global_variance"], m["local_variance"], m["n_communities"]))
    m = net.get_metrics()
    t0 = net.fission_history[0][0] if net.fission_history else np.nan
    summary = dict(seed=seed, n_communities=m["n_communities"],
                   final_global_variance=m["global_variance"],
                   final_local_variance=m["local_variance"],
                   t_first_fission=t0,
                   outcome="fragmentation" if m["n_communities"] > 1 else "consensus")
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    seeds = [CONFIG["SEED_START"] + i for i in range(args.n_runs)]
    summaries, traj = [], []
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, s): s for s in seeds}
        for k, f in enumerate(as_completed(futs), 1):
            s, rows = f.result()
            summaries.append(s); traj.extend(rows)
            if k % 20 == 0 or k == len(seeds):
                n_frag = sum(1 for x in summaries if x["outcome"] == "fragmentation")
                print(f"[{k}/{len(seeds)}] fragmentation {n_frag}/{k}  "
                      f"({time.time()-t_start:.0f}s)", flush=True)

    df = pd.DataFrame(summaries).sort_values("seed")
    df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    pd.DataFrame(traj, columns=["seed", "step", "global_variance", "local_variance",
                                "n_communities"]).sort_values(["seed", "step"]) \
        .to_csv(os.path.join(OUT_DIR, "trajectories.csv"), index=False)
    with open(os.path.join(OUT_DIR, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(CONFIG, n_runs=args.n_runs, seeds=[seeds[0], seeds[-1]],
                       model="src/vtff_legacy/model_refactored.py"), f, indent=2)

    n = len(df); n_frag = int((df.outcome == "fragmentation").sum())
    first20 = df[df.seed < CONFIG["SEED_START"] + 20]
    print(f"\n全部 {n} 次：裂变 {n_frag}，共识 {n-n_frag}，裂变比例 {n_frag/n:.3f}")
    print(f"前 20 个种子（论文原图）：裂变 {(first20.outcome=='fragmentation').sum()}，"
          f"共识 {(first20.outcome=='consensus').sum()}")


if __name__ == "__main__":
    main()
