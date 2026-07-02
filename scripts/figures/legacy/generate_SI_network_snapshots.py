# -*- coding: utf-8 -*-
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
import sys
sys.stdout.reconfigure(encoding='utf-8')

"""
generate_SI_network_snapshots.py
--------------------------------
S6: Network Snapshot Visualization using Random Walk with Restart (RWR)

Loads pkl snapshot data from gamma=0.35 simulation,
samples 100 representative nodes via RWR,
produces a 4-panel figure showing network evolution pre/post fission.

Output: SIFig_Network_Snapshots.pdf / .png
"""

import pickle
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

# ===============================
# 1. Style Configuration
# ===============================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11

# ===============================
# 2. RWR Sampling Algorithm
# ===============================
def random_walk_with_restart(G, seed_node, n_target=100, alpha=0.15, max_steps=50000):
    """
    Random Walk with Restart (RWR) to sample representative subgraph.
    
    Parameters:
        G: NetworkX graph
        seed_node: Starting node (typically highest-degree hub)
        n_target: Number of nodes to sample
        alpha: Restart probability (higher = stay closer to seed)
        max_steps: Maximum walk steps
    
    Returns:
        List of sampled node IDs (sorted by visit frequency)
    """
    visit_count = {}
    current = seed_node
    
    for _ in range(max_steps):
        visit_count[current] = visit_count.get(current, 0) + 1
        
        if np.random.random() < alpha:
            # Restart to seed
            current = seed_node
        else:
            neighbors = list(G.neighbors(current))
            if neighbors:
                current = np.random.choice(neighbors)
            else:
                current = seed_node
    
    # Sort by visit frequency, take top n_target
    sorted_nodes = sorted(visit_count.keys(), key=lambda x: visit_count[x], reverse=True)
    return sorted_nodes[:n_target]


def sample_subgraph(G, opinions, n_sample=100, alpha=0.15):
    """
    Sample a representative subgraph using RWR starting from hub.
    If graph is disconnected, sample from each component proportionally.
    """
    components = list(nx.connected_components(G))
    
    if len(components) == 1:
        # Single component: standard RWR from hub
        hub = max(G.nodes(), key=lambda n: G.degree(n))
        sampled = random_walk_with_restart(G, hub, n_target=n_sample, alpha=alpha)
    else:
        # Multiple components: proportional sampling
        comp_sizes = [len(c) for c in components]
        total = sum(comp_sizes)
        sampled = []
        
        for comp, size in zip(components, comp_sizes):
            n_from_comp = max(3, int(n_sample * size / total))
            subG = G.subgraph(comp)
            hub = max(comp, key=lambda n: G.degree(n))
            comp_sample = random_walk_with_restart(subG, hub, 
                                                    n_target=n_from_comp, alpha=alpha)
            sampled.extend(comp_sample)
        
        # Trim to exact target
        sampled = sampled[:n_sample]
    
    return sampled


# ===============================
# 3. Load Snapshot Data
# ===============================
def load_snapshots(pkl_path):
    """Load pkl snapshot file."""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded {len(data)} snapshots from: {os.path.basename(pkl_path)}")
    return data


# ===============================
# 4. Main Visualization
# ===============================
def main():
    # Paths
    pkl_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "legacy", "network_snapshots_gamma035", "Snapshots_Gamma0.35_Lambda5.0.pkl")
    csv_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "legacy", "network_snapshots_gamma035", "Result_Gamma0.35_Lambda5.0_Dual_G[0.1, 0.9]_W0.50.csv")
    output_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", "figures", "legacy")
    
    # Load snapshot data
    snapshots = load_snapshots(pkl_path)
    
    # Determine available time steps
    if isinstance(snapshots, dict):
        available_steps = sorted(snapshots.keys())
    elif isinstance(snapshots, list):
        available_steps = sorted([s['step'] for s in snapshots])
    
    print(f"Available snapshot steps: {available_steps}")
    
    # Also load CSV to find fission time (t0)
    import pandas as pd
    df = pd.read_csv(csv_path, usecols=['step', 'n_communities'])
    fission_steps = df[df['n_communities'] > 1]['step']
    t0 = fission_steps.iloc[0] if len(fission_steps) > 0 else 100
    print(f"First fission at t0 = {t0}")
    
    # Select 4 time points: early, pre-fission, post-fission, late
    # Use explicitly separated targets to guarantee 4 distinct panels
    target_times = [
        available_steps[0],                          # Initial (earliest available)
        max(s for s in available_steps if s <= t0),   # Just before fission
        min(s for s in available_steps if s > t0),    # Just after fission
        available_steps[-1] if available_steps[-1] >= 250 else available_steps[-2],  # Late / steady state 
    ]
    
    # Deduplicate while preserving order
    seen = set()
    selected_steps = []
    for s in target_times:
        if s not in seen:
            seen.add(s)
            selected_steps.append(s)
    
    # If we still have < 4, pad from available steps
    for s in available_steps:
        if len(selected_steps) >= 4:
            break
        if s not in seen:
            seen.add(s)
            selected_steps.append(s)
    selected_steps.sort()
    selected_steps = selected_steps[:4]
    
    print(f"Selected steps: {selected_steps}")
    
    # ===============================
    # 5. Generate 4-Panel Figure
    # ===============================
    n_panels = len(selected_steps)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5.5),
                             constrained_layout=True)
    if n_panels == 1:
        axes = [axes]
    
    cmap = plt.cm.RdBu_r
    norm = mcolors.Normalize(vmin=0, vmax=1)
    
    panel_labels = ['(a)', '(b)', '(c)', '(d)']
    time_labels = [f'$t = {s}$ (Initial)' if s == selected_steps[0] else
                   f'$t = {s}$ (Pre-fission)' if s <= t0 else
                   f'$t = {s}$ (Post-fission)' if s <= t0 + 50 else
                   f'$t = {s}$ (Steady state)'
                   for s in selected_steps]
    
    for idx, step in enumerate(selected_steps):
        ax = axes[idx]
        
        # Get snapshot data
        if isinstance(snapshots, dict):
            snap = snapshots[step]
        else:
            snap = [s for s in snapshots if s['step'] == step][0]
        
        edges = snap['edges']
        opinions = np.array(snap['opinions'])
        
        # Reconstruct graph
        G = nx.Graph()
        G.add_nodes_from(range(len(opinions)))
        G.add_edges_from(edges)
        
        # Remove isolated nodes for cleaner visualization
        isolates = list(nx.isolates(G))
        if isolates:
            G.remove_nodes_from(isolates)
        
        # RWR sampling (100 nodes)
        n_sample = min(100, G.number_of_nodes())
        sampled_nodes = sample_subgraph(G, opinions, n_sample=n_sample, alpha=0.15)
        
        # Create sampled subgraph
        subG = G.subgraph(sampled_nodes).copy()
        sub_opinions = opinions[sampled_nodes]
        
        # Identify communities in sampled subgraph
        components = list(nx.connected_components(subG))
        
        # Layout: use larger k for post-fission to separate communities
        k_val = 2.5 / np.sqrt(max(subG.number_of_nodes(), 1))
        try:
            pos = nx.spring_layout(subG, k=k_val, 
                                   iterations=150, seed=42)
        except:
            pos = nx.random_layout(subG, seed=42)
        
        # Node properties
        node_list = list(subG.nodes())
        node_colors = [cmap(norm(opinions[n])) for n in node_list]
        node_degrees = [subG.degree(n) for n in node_list]
        node_sizes = [max(40, min(250, d * 18)) for d in node_degrees]
        
        # Draw edges (thin, gray)
        nx.draw_networkx_edges(subG, pos, ax=ax, alpha=0.2, 
                              edge_color='gray', width=0.5)
        
        # Draw nodes
        nx.draw_networkx_nodes(subG, pos, ax=ax, nodelist=node_list,
                              node_color=node_colors, node_size=node_sizes,
                              edgecolors='black', linewidths=0.3, alpha=0.85)
        
        # Title and annotations
        n_comp = len(components)
        ax.set_title(f'{panel_labels[idx]} {time_labels[idx]}\n'
                     f'Communities: {n_comp}',
                     fontsize=11, fontweight='bold',
                     pad=10)
        ax.axis('off')
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', 
                        fraction=0.04, pad=0.08, aspect=40)
    cbar.set_label('Opinion Value ($x_i$)', fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    
    # Add legend for node size
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=6, label='Low degree'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=12, label='High degree (hub)'),
    ]
    fig.legend(handles=legend_elements, loc='lower right', fontsize=9,
              frameon=True, fancybox=True)
    
    plt.suptitle(r'Network Evolution under Variance-Triggered Fission ($\gamma=0.35$)'
                 '\nRWR-Sampled Subgraph (100 nodes)',
                 fontsize=14, fontweight='bold')
    
    # Save
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(output_dir, f'SIFig_Network_Snapshots.{ext}'),
                    dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(os.path.dirname(__file__), f'SIFig_Network_Snapshots.{ext}'),
                    dpi=300, bbox_inches='tight')
    
    print(f"\nFigure saved to {output_dir}")
    print(f"Panels: {selected_steps}")
    print(f"Fission time: t0 = {t0}")


if __name__ == '__main__':
    main()
