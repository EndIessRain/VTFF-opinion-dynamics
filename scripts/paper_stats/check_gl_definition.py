# -*- coding: utf-8 -*-
"""Check whether signature C (valid G/L >= 5) depends on the G/L definition
(connected components versus Louvain communities) for every model-dataset
pair with aggregated results. Also reports the largest Baumann G/L.

Run from the repository root:  python scripts/paper_stats/check_gl_definition.py
Output: results/paper_stats/check_gl_definition.txt
"""
import os

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "results", "paper_stats")
os.makedirs(OUT, exist_ok=True)

master = pd.read_csv(os.path.join(REPO, "results", "validation", "bluesky", "merged_master_table.csv"))
remap = pd.read_csv(os.path.join(REPO, "results", "validation", "reddit_remap", "aggregate.csv"))
remap = remap[remap.dataset == "reddit2015_remap"]
d = pd.concat([master, remap], ignore_index=True)

lines = []
differ = []
for _, x in d.iterrows():
    valid = (x.global_variance_mean >= 0.01) and (x.global_variance_mean >= 1.5 * x.init_global_variance)
    comp, meso = x.gl_ratio_components_mean, x.gl_ratio_meso_mean
    c_comp = bool(valid and comp >= 5)
    c_meso = None if np.isnan(meso) else bool(valid and meso >= 5)
    tag = ""
    if c_meso is not None and c_meso != c_comp:
        tag = "  <-- outcome differs"
        differ.append((x.dataset, x.model))
    lines.append(f"{x.dataset:22s} {x.model:15s} valid={valid!s:5} G/L_comp={comp:12.3f} "
                 f"G/L_louvain={meso:12.3f} C_comp={c_comp!s:5} C_louvain={c_meso}{tag}")

baum = d[d.model == "Baumann"][["dataset", "gl_ratio_components_mean", "gl_ratio_meso_mean"]]
lines.append("")
lines.append("Pairs whose C outcome differs between definitions: " + repr(differ))
lines.append("Largest Baumann G/L (components, Louvain): "
             f"{baum.gl_ratio_components_mean.max():.3f}, {baum.gl_ratio_meso_mean.max():.3f}")
txt = "\n".join(lines)
open(os.path.join(OUT, "check_gl_definition.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
