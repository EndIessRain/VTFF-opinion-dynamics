# -*- coding: utf-8 -*-
"""
sweep.py
--------
High-resolution parameter sweep for the legacy synthetic VTFF phase diagram.
The script runs a lambda_tanh x gamma grid, saves raw results as CSV/PKL,
and writes a diagnostic phase-diagram PDF.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import multiprocessing
import inspect
import time
import pickle
from pathlib import Path
from tqdm import tqdm
from itertools import product
from typing import Dict, Any

# Import the VTFF model implementation
from vtff_legacy.model_refactored import OpinionNetwork

# ==========================================`r`n# 1. Configuration`r`n# ==========================================
SWEEP_CONFIG = {
    'X_PARAM': {
        'name': 'lambda_tanh',
        'min': 0,   
        'max': 10,   
        'steps': 50     # 【高分辨率】
    },

    'Y_PARAM': {
        'name': 'gamma',
        'min': 0.0,
        'max': 0.4,    # 0.4 已经是极强的洗脑强度
        'steps': 40    # 【高分辨率】
    },

    'FIXED_PARAMS': {
        'N': 1000,
        'M': 4,
        'p_triad': 0.3,
        
        'mu': 0.3,
        'epsilon': 0.5,           # 【关键】本次跑标准信任值 0.5
        'stubbornness_range': (0.0, 1.0),
        
        'p_media': 0.30,
        'G_signal': [0.1, 0.9],   # 双极信号
        'signal_weights': None,   # 等概率接触 (None = [0.5, 0.5])
        
        'tolerance_beta_params': (2.0, 2.0), # 钟形分布
        'lambda_tanh': 5.0,                  # 标准非线性响应
        
        'fission_interval': 10,   # 时间尺度分离：每10步检测一次
        'min_cluster_size': 15    # 防尘埃化：小于15人不分裂
    },

    'REPEATS': 20,           # 20次重复取平均，确保顶刊级稳健性
    'NUM_PROCESSES': 20,     # 跑满你的20核
    'STEPS_PER_SIM': 500,    # 足够长，让系统达到稳态
    
    'OUTPUT_FILE': str(Path(__file__).resolve().parents[2] / 'outputs' / 'sweep' / 'sweep_data_HighRes_Eps0.5.pkl'),
    'PLOT_FILE': str(Path(__file__).resolve().parents[2] / 'outputs' / 'figures' / 'Fig3_PhaseDiagram_HighRes_Eps0.5.pdf')
}

# ==========================================`r`n# 2. Core logic`r`n# ==========================================

def get_param_signature():
    """
    通过反射获取 OpinionNetwork 的 __init__ 和 step 方法的参数列表。
    Used to route parameters to the model constructor or step method.
    """
    sig_init = inspect.signature(OpinionNetwork.__init__)
    sig_step = inspect.signature(OpinionNetwork.step)
    
    init_args = set(sig_init.parameters.keys())
    step_args = set(sig_step.parameters.keys())
    
    if 'self' in init_args: init_args.remove('self')
    if 'self' in step_args: step_args.remove('self')
    
    return init_args, step_args

def run_single_sim(task_payload: Dict[str, Any]) -> Dict[str, float]:
    """
    单个仿真工作单元 (Worker Function)。
    
    Args:
        task_payload: 包含所有仿真参数的字典
        
    Returns:
        包含 metrics 和输入参数的字典
    """
    try:
        init_valid_args, step_valid_args = get_param_signature()
        
        init_kwargs = {}
        step_kwargs = {}
        
        for k, v in task_payload.items():
            if k in init_valid_args:
                init_kwargs[k] = v
            elif k in step_valid_args:
                step_kwargs[k] = v

        if 'seed' not in init_kwargs:
            init_kwargs['seed'] = None 
            
        model = OpinionNetwork(**init_kwargs)
        
        steps = task_payload.get('_steps_limit', 500)
        for _ in range(steps):
            model.step(**step_kwargs)
            
        metrics = model.get_metrics()
        
        if model.G.number_of_nodes() > 0:
            largest_cc = max(nx.connected_components(model.G), key=len)
            giant_ratio = len(largest_cc) / model.N
        else:
            giant_ratio = 0.0
            
        x_name = SWEEP_CONFIG['X_PARAM']['name']
        y_name = SWEEP_CONFIG['Y_PARAM']['name']
        
        return {
            x_name: task_payload[x_name],
            y_name: task_payload[y_name],
            'polarization': metrics['polarization'],
            'n_communities': metrics['n_communities'],
            'global_variance': metrics['global_variance'],
            'giant_ratio': giant_ratio
        }
        
    except Exception as e:
        print(f"Error in worker: {e}")
        x_name = SWEEP_CONFIG['X_PARAM']['name']
        y_name = SWEEP_CONFIG['Y_PARAM']['name']
        return {
            x_name: task_payload[x_name],
            y_name: task_payload[y_name],
            'polarization': np.nan,
            'n_communities': np.nan,
            'global_variance': np.nan,
            'giant_ratio': np.nan
        }

def main():
    print(f"=== Opinion Dynamics Parameter Sweep ===")
    print(f"Worker processes: {SWEEP_CONFIG['NUM_PROCESSES']}")
    
    # ----------------------------------------
    x_cfg = SWEEP_CONFIG['X_PARAM']
    y_cfg = SWEEP_CONFIG['Y_PARAM']
    
    x_values = np.linspace(x_cfg['min'], x_cfg['max'], x_cfg['steps'])
    y_values = np.linspace(y_cfg['min'], y_cfg['max'], y_cfg['steps'])
    
    print(f"X-Axis: {x_cfg['name']} ({len(x_values)} steps)")
    print(f"Y-Axis: {y_cfg['name']} ({len(y_values)} steps)")
    print(f"Repeats per point: {SWEEP_CONFIG['REPEATS']}")
    
    tasks = []
    base_params = SWEEP_CONFIG['FIXED_PARAMS'].copy()
    base_params['_steps_limit'] = SWEEP_CONFIG['STEPS_PER_SIM']
    
    total_sims = len(x_values) * len(y_values) * SWEEP_CONFIG['REPEATS']
    
    for x_val, y_val in product(x_values, y_values):
        for r in range(SWEEP_CONFIG['REPEATS']):
            task = base_params.copy()
            task[x_cfg['name']] = x_val
            task[y_cfg['name']] = y_val
            task['seed'] = (hash((x_val, y_val, r)) % (2**32 - 1))
            tasks.append(task)
            
    print(f"Total Simulations: {len(tasks)}")
    
    # ----------------------------------------
    start_time = time.time()
    results = []
    
    with multiprocessing.Pool(processes=SWEEP_CONFIG['NUM_PROCESSES']) as pool:
        iterator = pool.imap(run_single_sim, tasks, chunksize=4)
        
        for res in tqdm(iterator, total=len(tasks), desc="Simulating"):
            results.append(res)
            
    elapsed = time.time() - start_time
    print(f"\nSimulation finished in {elapsed:.2f} seconds.")
    
    # ----------------------------------------
    print("Saving raw data...")
    df = pd.DataFrame(results)
    
    try:
        import os
        os.makedirs(os.path.dirname(SWEEP_CONFIG['OUTPUT_FILE']), exist_ok=True)
        os.makedirs(os.path.dirname(SWEEP_CONFIG['PLOT_FILE']), exist_ok=True)
        df.to_pickle(SWEEP_CONFIG['OUTPUT_FILE'])
        df.to_csv(SWEEP_CONFIG['OUTPUT_FILE'].replace('.pkl', '.csv'), index=False)
        print(f"Data saved to {SWEEP_CONFIG['OUTPUT_FILE']}")
    except Exception as e:
        print(f"Warning: Failed to save data! Error: {e}")

    # ----------------------------------------
    x_name = x_cfg['name']
    y_name = y_cfg['name']
    
    grouped = df.groupby([y_name, x_name]).mean().reset_index()
    
    mat_pol = grouped.pivot(index=y_name, columns=x_name, values='polarization')
    mat_com = grouped.pivot(index=y_name, columns=x_name, values='n_communities')
    mat_giant = grouped.pivot(index=y_name, columns=x_name, values='giant_ratio')
    mat_var = grouped.pivot(index=y_name, columns=x_name, values='global_variance')
    
    # ----------------------------------------
    print("Generating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    def plot_heatmap(ax, data, title, cmap='viridis'):
        # extent=[xmin, xmax, ymin, ymax]
        extent = [x_values.min(), x_values.max(), y_values.min(), y_values.max()]
        
        im = ax.imshow(
            data, 
            aspect='auto', 
            origin='lower', # 关键：确保 (0,0) 在左下角
            extent=extent, 
            cmap=cmap,
            interpolation='nearest' # 或 'bilinear' 视美观需求
        )
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(x_name, fontsize=12)
        ax.set_ylabel(y_name, fontsize=12)
        plt.colorbar(im, ax=ax)
        return im

    plot_heatmap(axes[0, 0], mat_pol, 'Polarization Index', cmap='magma')
    plot_heatmap(axes[0, 1], mat_com, 'Number of Communities', cmap='jet')
    plot_heatmap(axes[1, 0], mat_giant, 'Giant Component Ratio', cmap='plasma')
    plot_heatmap(axes[1, 1], mat_var, 'Global Variance', cmap='viridis')
    
    plt.tight_layout()
    plt.savefig(SWEEP_CONFIG['PLOT_FILE'], dpi=300)
    print(f"Plot saved to {SWEEP_CONFIG['PLOT_FILE']}")
    print("Done.")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
