"""Fairness probe: Sasahara + the exact VTFF dual external field.
2 datasets x 5 seeds, chosen config (eps=0.3, random, q=0.1)."""
import os, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import datasets as ds, metrics as mx
from sasahara import SasaharaModel

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("VTFF_DATA_ROOT", REPO_ROOT / "data" / "processed"))
OUT_DIR = Path(os.environ.get("VTFF_BASELINE_OUTPUT", REPO_ROOT / "outputs" / "extended_baselines"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

GAMMA = {"reddit2016": 0.55, "synthetic_hk": 0.30}
P_MEDIA, LAM = 0.4, 5.0

def load_SO(name, seed):
    if name == "synthetic_hk":
        rng = np.random.default_rng(seed)
        g, x0, S = ds.load(name, seed=seed)
        rng2 = np.random.default_rng(seed + 10_000)
        Om = rng2.beta(2, 2, len(x0))
        return g, x0, S, Om
    nodes = pd.read_csv(DATA_ROOT / name / "nodes.csv")
    g, x0, S = ds.load(name)
    return g, x0, S, nodes["Omega"].to_numpy(float)

rows = []
for name in ("synthetic_hk", "reddit2016"):
    for seed in range(5):
        t0 = time.time()
        g, x0, S, Om = load_SO(name, seed)
        m = SasaharaModel(g, 2*x0-1, epsilon=0.3, q=0.1, mode="random", mu=0.5, seed=seed)
        rng = np.random.default_rng(seed + 777)
        gam = GAMMA[name]
        for _ in range(500):
            m.step()
            u = (m.opinions + 1)/2
            exposed = rng.random(len(u)) < P_MEDIA
            Gk = np.where(rng.random(len(u)) < 0.5, 0.1, 0.9)
            D = np.abs(u - Gk)
            du = gam*(Gk-u)*(1-S)*np.tanh(LAM*(Om-D))
            u = np.clip(u + np.where(exposed, du, 0.0), 0, 1)
            m.opinions = 2*u - 1
        xu = (np.clip(m.opinions,-1,1)+1)/2
        met = mx.terminal_metrics(m.graph, x_unit=xu)
        met.update(model="Sasahara+field", dataset=name, seed=seed,
                   t0_rewire_5pct=m.t0_five_percent, rewires=m.cumulative_rewires,
                   runtime=round(time.time()-t0,1))
        met.update(mx.initial_metrics(g, x0))
        rows.append(met)
        print(name, seed, "var_g", round(met["global_variance"],3),
              "gl_meso", round(met["gl_ratio_meso"],2),
              "cm46", round(met["centrist_mass_040_060"],3),
              "peaks", met["kde_n_peaks"], "sarle", round(met["sarle_bimodality"],3),
              "t0", m.t0_five_percent, flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "field_augmented_sasahara.csv", index=False)
agg = df.groupby("dataset").agg(var_g=("global_variance","mean"), gl_meso=("gl_ratio_meso","mean"),
      cm46=("centrist_mass_040_060","mean"), init_var=("init_global_variance","mean"),
      peaks=("kde_n_peaks","mean"), sarle=("sarle_bimodality","mean"), t0=("t0_rewire_5pct","mean"))
print(agg.round(4).to_string())
