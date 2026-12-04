# -*- coding: utf-8 -*-
"""
Fit the two empirical relations for the critical field strength gamma50
=====================================================================
Reads the per-condition gamma50 table written by analyze_gamma_critical.py and
fits the relations reported in Section 3.6 of the manuscript. No figures.

  Relation A (block T, 7 networks x 7 V0, symmetric opinions, random placement)
      gamma50 = gamma0(network) * (1 - s * V0)
      one common s, one gamma0 per network; also s fitted per network separately
  Relation B (Holme-Kim <k> = 8, homophily 0, blocks S and T, sigma_th 0.05-0.11)
      gamma50 = c * sigma_th**b * (1 - s * V0)
  Density (block T, Holme-Kim <k> = 4 ... 32, same V0)
      gamma50(<k> = 32) / gamma50(<k> = 4) for each V0

Same model functions, starting values and data selections as the Supplementary
figure of the critical field. Confidence intervals are estimate +/- 1.96 s.e.
from the curve_fit covariance.

Usage (from the repository root):
    python scripts/experiments/gamma_critical/fit_relations.py
Output:
    results/validation/gamma_critical/analysis/relation_fits.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(REPO, "results", "validation", "gamma_critical", "analysis")
TABLE = os.path.join(OUT_DIR, "gamma_c_table.csv")
OUT = os.path.join(OUT_DIR, "relation_fits.csv")
NET_ORDER = ["hk_k4", "hk_k8", "hk_k16", "hk_k32", "er_k8", "ws_k8", "polblogs"]
Z = 1.959963984540054


def r_squared(y, pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def row(quantity, value, se=np.nan, network="", r2=np.nan, n=np.nan, note=""):
    return {"quantity": quantity, "network": network, "value": value, "se": se,
            "ci_lo": value - Z * se if np.isfinite(se) else np.nan,
            "ci_hi": value + Z * se if np.isfinite(se) else np.nan,
            "r2": r2, "n_conditions": n, "note": note}


def relation_a(tab):
    T = tab[(tab.block == "T") & tab.net.isin(NET_ORDER)].copy()
    nets = [n for n in NET_ORDER if n in set(T.net)]
    idx = T.net.map({n: i for i, n in enumerate(nets)}).to_numpy()

    def model(X, *p):
        i, v = X
        return np.asarray(p[:-1])[i.astype(int)] * (1 - p[-1] * v)

    p, cov = curve_fit(model, (idx, T.V0.to_numpy()), T.gamma50.to_numpy(),
                       p0=[0.15] * len(nets) + [6.0], maxfev=20000)
    se = np.sqrt(np.diag(cov))
    r2 = r_squared(T.gamma50.to_numpy(), model((idx, T.V0.to_numpy()), *p))
    rows = [row("A_s_common", p[-1], se[-1], r2=r2, n=len(T), note="gamma50 = gamma0(net) * (1 - s*V0)")]
    rows += [row("A_gamma0", p[i], se[i], network=n) for i, n in enumerate(nets)]

    # s fitted separately for each network
    for n in nets:
        d = T[T.net == n]
        f = lambda v, g0, s: g0 * (1 - s * v)  # noqa: E731
        q, c = curve_fit(f, d.V0.to_numpy(), d.gamma50.to_numpy(), p0=[0.15, 6.0], maxfev=20000)
        rows.append(row("A_s_per_network", q[1], np.sqrt(c[1, 1]), network=n,
                        r2=r_squared(d.gamma50.to_numpy(), f(d.V0.to_numpy(), *q)), n=len(d)))
    return rows


def relation_b(tab):
    B = tab[(tab.net == "hk_k8") & (tab.homophily == 0) & tab.block.isin(["S", "T"])].copy()

    def model(X, c, b, s):
        v, th = X
        return c * th ** b * (1 - s * v)

    X = (B.V0.to_numpy(), B.sigma_th.to_numpy())
    p, cov = curve_fit(model, X, B.gamma50.to_numpy(), p0=[0.3, 0.25, 6.0], maxfev=20000)
    se = np.sqrt(np.diag(cov))
    r2 = r_squared(B.gamma50.to_numpy(), model(X, *p))
    note = "gamma50 = c * sigma_th^b * (1 - s*V0); Holme-Kim <k>=8"
    return [row("B_c", p[0], se[0], r2=r2, n=len(B), note=note),
            row("B_b", p[1], se[1], r2=r2, n=len(B), note=note),
            row("B_s", p[2], se[2], r2=r2, n=len(B), note=note)]


def density(tab):
    T = tab[(tab.block == "T") & tab.net.isin(["hk_k4", "hk_k32"])]
    w = T.pivot_table(index="V0_target", columns="net", values="gamma50")
    return [row("density_ratio_k32_over_k4", r.hk_k32 / r.hk_k4, network="hk_k32/hk_k4",
                note=f"V0_target = {v:g}") for v, r in w.iterrows()]


def main():
    tab = pd.read_csv(TABLE)
    out = pd.DataFrame(relation_a(tab) + relation_b(tab) + density(tab))
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(out.round(4).to_string(index=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
