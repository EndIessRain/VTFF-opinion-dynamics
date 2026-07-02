# -*- coding: utf-8 -*-
"""
collect_t0_data.py
------------------
数据采集脚本：探究干预强度 (γ) 与临界裂变时间 (t₀) 之间的标度律关系。

实验设计：
- 自变量 γ: 从 0.20 到 0.40，共 21 个采样点（步长 0.01）
- 每个 γ 值运行 20 次独立重复实验
- 最大仿真步数: 500 步
- 只记录发生裂变的运行，未裂变的运行丢弃

输出: raw_t0_data.csv，列: gamma, run_id, t0, final_global_var
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from vtff_legacy.model_refactored import OpinionNetwork

# ============================================================
# ============================================================

GAMMA_VALUES = np.round(np.arange(0.20, 0.41, 0.01), 2)  # [0.20, 0.21, ..., 0.40]
N_REPEATS    = 20       # 每个 γ 的独立重复次数
MAX_STEPS    = 500      # 最大仿真步数

MODEL_PARAMS = dict(
    N               = 1000,
    M               = 4,
    p_triad         = 0.3,
    network_type    = "Holme-Kim",
    epsilon         = 0.5,
    mu              = 0.3,
    fission_interval= 1,           # 关键：消除检测滞后，逐步检测
    min_cluster_size= 15,
    tolerance_beta_params = (2.0, 2.0),
    record_snapshots= False,       # 数据采集阶段不需要快照，节省内存
)

STEP_PARAMS = dict(
    p_media        = 0.3,
    G_signal       = [0.1, 0.9],
    signal_weights = [0.5, 0.5],
    sigma_th       = 0.06,
    lambda_tanh    = 5.0,
)

OUTPUT_FILE = "raw_t0_data.csv"

# ============================================================
# ============================================================

results = []
total_runs = len(GAMMA_VALUES) * N_REPEATS  # 21 × 20 = 420

print(f"[INFO] 开始数据采集")
print(f"[INFO] γ 范围: {GAMMA_VALUES[0]:.2f} ~ {GAMMA_VALUES[-1]:.2f}，共 {len(GAMMA_VALUES)} 个采样点")
print(f"[INFO] 每个 γ 重复 {N_REPEATS} 次，总运行次数: {total_runs}")
print(f"[INFO] 最大步数: {MAX_STEPS}，裂变检测间隔: fission_interval=1")
print("-" * 60)

with tqdm(total=total_runs, desc="仿真进度", unit="run", ncols=80) as pbar:
    for gamma in GAMMA_VALUES:
        for run_id in range(1, N_REPEATS + 1):

            seed = int(gamma * 1000) * 100 + run_id

            model = OpinionNetwork(
                seed=seed,
                **MODEL_PARAMS
            )

            t0 = None
            final_global_var = None

            for step in range(1, MAX_STEPS + 1):
                model.step(gamma=gamma, **STEP_PARAMS)

                if len(model.fission_history) > 0:
                    t0 = model.fission_history[0][0]   # 第一次裂变发生的时刻
                    metrics = model.get_metrics()
                    final_global_var = metrics['global_variance']
                    break

            if t0 is not None:
                results.append({
                    'gamma'           : gamma,
                    'run_id'          : run_id,
                    't0'              : t0,
                    'final_global_var': final_global_var,
                })

            pbar.update(1)

# ============================================================
# ============================================================

df = pd.DataFrame(results, columns=['gamma', 'run_id', 't0', 'final_global_var'])
df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

# ============================================================
# ============================================================

total_valid = len(df)
fission_rate = total_valid / total_runs * 100

print("-" * 60)
print(f"[DONE] 数据采集完成！结果已保存至: {OUTPUT_FILE}")
print(f"[STAT] 总运行次数:         {total_runs}")
print(f"[STAT] 有效数据点 (含裂变): {total_valid}  ({fission_rate:.1f}%)")
print(f"[STAT] 丢弃数据点 (无裂变): {total_runs - total_valid}")

if total_valid > 0:
    print("\n[STAT] 各 γ 值有效运行数与 t₀ 统计:")
    summary = df.groupby('gamma')['t0'].agg(['count', 'mean', 'std', 'median'])
    summary.columns = ['有效次数', 't0_均值', 't0_标准差', 't0_中位数']
    summary['t0_均值']   = summary['t0_均值'].round(1)
    summary['t0_标准差'] = summary['t0_标准差'].round(1)
    summary['t0_中位数'] = summary['t0_中位数'].round(1)
    print(summary.to_string())

print("-" * 60)
print(f"Total valid data points collected: {total_valid}")
