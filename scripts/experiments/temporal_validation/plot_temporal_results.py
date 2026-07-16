import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantile_inference as L
from quantile_panel_analysis import build_quantile_panel, CONTROLS

REPO_ROOT = Path(os.environ.get("VTFF_REPO_ROOT", Path(__file__).resolve().parents[3]))
OUT = Path(os.environ.get("VTFF_TEMPORAL_OUTPUT", REPO_ROOT / "outputs" / "temporal_validation"))

# ---- fig 1: edge-level adjusted dissolution vs |dq| deciles ----
df = pd.read_csv(OUT/"edge_panel.csv.gz")
y = df["dissolved"].to_numpy(float)
CTRL = ["log_w","log_deg_u","log_deg_v","log_act_u","log_act_v"]
X,_ = L.design(df, CTRL, periods_col="month")
beta = np.linalg.lstsq(X, y, rcond=None)[0]
resid = y - X @ beta
x = df["abs_dq"].to_numpy(float)
qs = np.quantile(x, np.linspace(0,1,11))
mids, means, los, his = [], [], [], []
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (x>=lo)&(x<=hi)
    r = resid[m]; n = m.sum()
    mids.append((lo+hi)/2); means.append(r.mean())
    se = r.std()/np.sqrt(n); los.append(r.mean()-1.96*se); his.append(r.mean()+1.96*se)
fig, ax = plt.subplots(figsize=(6.4,4.2))
ax.errorbar(mids, np.array(means)*100, yerr=[(np.array(means)-np.array(los))*100,
            (np.array(his)-np.array(means))*100], fmt="o-", color="#d62728", capsize=3)
ax.axhline(0, color="k", lw=0.8, ls=":")
ax.set_xlabel("Opinion discordance $|q_i-q_j|$ (decile midpoints)")
ax.set_ylabel("Adjusted dissolution rate (pp, residualized)")
ax.set_title("Discordant ties dissolve more often\n(edge-month panel, n=303,404; controls partialled out)")
fig.tight_layout()
for ext in ("pdf","png"): fig.savefig(OUT/f"fig_edge_dissolution_by_disagreement.{ext}", dpi=180)
plt.close(fig)

# ---- fig 2: panel binned + threshold fit ----
panel, _ = build_quantile_panel()
d = panel.dropna(subset=["edge_dissolution"]+CONTROLS)
xq = d["var_local_q"].to_numpy(float); yq = d["edge_dissolution"].to_numpy(float)
nl = json.load(open(OUT/"nonlinear_quantile.json"))
b = pd.read_csv(OUT/"binned_edge_dissolution_quantile.csv")
fig, ax = plt.subplots(figsize=(6.4,4.2))
ax.errorbar((b.bin_lo+b.bin_hi)/2, b.rate, yerr=[b.rate-b.ci_lo, b.ci_hi-b.rate],
            fmt="o", color="#1f77b4", capsize=3, label="decile means ± 95% CI")
c = nl["edge_dissolution"]["c_hat"]; ci = nl["edge_dissolution"]["c_ci"]
ax.axvline(c, color="#d62728", lw=1.5, label=f"threshold $\\hat{{c}}$={c:.3f}")
ax.axvspan(ci[0], ci[1], color="#d62728", alpha=0.15, label="bootstrap 95% CI")
ax.set_xlabel("community opinion variance $\\sigma^2_{local}$ (quantile scale, month $t$)")
ax.set_ylabel("edge dissolution rate (month $t{+}1$)")
ax.set_title("Nonlinear threshold response in the community panel")
ax.legend(fontsize=8)
fig.tight_layout()
for ext in ("pdf","png"): fig.savefig(OUT/f"fig_panel_threshold.{ext}", dpi=180)
plt.close(fig)

# ---- fig 3: spec upgrade (linear vs quantile var_local distributions) ----
fig, axes = plt.subplots(1,2, figsize=(9,3.6))
axes[0].hist(panel["var_local"].dropna(), bins=40, color="#7f7f7f")
axes[0].set_title("linear spec: var_local (median 2.8e-4)")
axes[0].set_yscale("log")
axes[1].hist(panel["var_local_q"].dropna(), bins=40, color="#1f77b4")
axes[1].set_title("quantile spec: var_local_q")
for a in axes: a.set_xlabel("within-community opinion variance")
fig.suptitle("Predictor degeneracy under the linear label-propagation scale", fontsize=11)
fig.tight_layout(rect=(0,0,1,0.93))
for ext in ("pdf","png"): fig.savefig(OUT/f"fig_spec_upgrade.{ext}", dpi=180)
plt.close(fig)
print("figs done")
