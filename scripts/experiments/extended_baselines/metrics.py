"""Terminal-state metrics for the extended-baseline comparison.

Community detection uses networkx Louvain (resolution=1.0, seed=42). The
fission-rule robustness analysis additionally reports Leiden metrics at the
same resolution.

Bimodality: Sarle's bimodality coefficient (uniform reference 0.555) plus a
KDE peak count (Gaussian KDE, 512-point grid, peaks with height and
prominence >= 10% of the maximum), with Hartigan's dip test as an additional
distributional check.

Opinion scale: metrics are computed on the [0,1] scale for FJ and Sasahara.
For Baumann (unbounded native scale) the fixed-interval centrist masses are
undefined (NaN); a relative centrist band |x| <= 0.25 * P95(|x|) and a
sign-based cross-opinion fraction are reported instead, and scale-free
metrics (variance ratios, bimodality, assortativity) are computed on the
native scale.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from diptest import diptest
from networkx.algorithms.community import louvain_communities
from scipy import stats as sstats
from scipy.signal import find_peaks

GL_FLOOR = 1e-6


def _size_weighted_local_var(groups, x):
    n = len(x)
    if n == 0:
        return float("nan")
    acc = 0.0
    for g in groups:
        idx = np.fromiter((int(i) for i in g), dtype=int)
        if len(idx) == 0:
            continue
        acc += len(idx) * float(np.var(x[idx]))
    return acc / n


def sarle_bc(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 4 or np.var(x) < 1e-18:
        return float("nan")
    g1 = float(sstats.skew(x, bias=False))
    g2 = float(sstats.kurtosis(x, fisher=True, bias=False))
    denom = g2 + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    if denom <= 0:
        return float("nan")
    return (g1 ** 2 + 1.0) / denom


def kde_peak_count(x):
    x = np.asarray(x, dtype=float)
    if np.var(x) < 1e-18:
        return 1
    try:
        kde = sstats.gaussian_kde(x)
    except Exception:
        return 1
    lo, hi = float(np.min(x)), float(np.max(x))
    pad = 0.05 * (hi - lo + 1e-12)
    grid = np.linspace(lo - pad, hi + pad, 512)
    dens = kde(grid)
    peaks, _ = find_peaks(dens, height=0.10 * dens.max(), prominence=0.10 * dens.max())
    return max(1, int(len(peaks)))


def opinion_assortativity(graph, x):
    e = np.asarray(list(graph.edges()), dtype=int)
    if len(e) < 2:
        return float("nan")
    a, b = x[e[:, 0]], x[e[:, 1]]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def cross_opinion_fraction(graph, x, midpoint):
    e = np.asarray(list(graph.edges()), dtype=int)
    if len(e) == 0:
        return float("nan")
    side = x >= midpoint
    return float(np.mean(side[e[:, 0]] != side[e[:, 1]]))


def terminal_metrics(graph, x_unit=None, x_native=None, seed: int = 42):
    """Compute the aligned metric row.

    x_unit: opinions on [0,1] (FJ, Sasahara).
    x_native: opinions on an unbounded native scale (Baumann); pass exactly
    one of the two, or both when a unit mapping exists.
    """
    x_scale = x_unit if x_unit is not None else x_native
    x_scale = np.asarray(x_scale, dtype=float)
    out: dict[str, float] = {}

    comps = [c for c in nx.connected_components(graph)]
    out["n_communities"] = float(len(comps))
    var_g = float(np.var(x_scale))
    var_l_comp = _size_weighted_local_var(comps, x_scale)
    out["global_variance"] = var_g
    out["local_variance_components"] = var_l_comp
    out["gl_ratio_components"] = var_g / max(var_l_comp, GL_FLOOR)

    try:
        parts = louvain_communities(graph, resolution=1.0, seed=seed)
        var_l_meso = _size_weighted_local_var(parts, x_scale)
        out["local_variance_meso"] = var_l_meso
        out["gl_ratio_meso"] = var_g / max(var_l_meso, GL_FLOOR)
        out["louvain_modularity"] = float(
            nx.algorithms.community.modularity(graph, parts)
        )
        out["n_meso_communities"] = float(len(parts))
    except Exception:
        for k in ("local_variance_meso", "gl_ratio_meso", "louvain_modularity",
                  "n_meso_communities"):
            out[k] = float("nan")

    out["sarle_bimodality"] = sarle_bc(x_scale)
    out["kde_n_peaks"] = float(kde_peak_count(x_scale))
    out["opinion_assortativity"] = opinion_assortativity(graph, x_scale)

    if x_unit is not None:
        xu = np.asarray(x_unit, dtype=float)
        out["centrist_mass_025_075"] = float(np.mean((xu >= 0.25) & (xu <= 0.75)))
        out["centrist_mass_040_060"] = float(np.mean((xu >= 0.40) & (xu <= 0.60)))
        out["cross_opinion_edge_fraction"] = cross_opinion_fraction(graph, xu, 0.5)
        out["centrist_mass_relative"] = float("nan")
    else:
        xn = np.asarray(x_native, dtype=float)
        band = 0.25 * np.percentile(np.abs(xn), 95)
        out["centrist_mass_025_075"] = float("nan")
        out["centrist_mass_040_060"] = float("nan")
        out["centrist_mass_relative"] = float(np.mean(np.abs(xn) <= band))
        out["cross_opinion_edge_fraction"] = cross_opinion_fraction(graph, xn, 0.0)
    return out


def initial_metrics(graph, x_unit):
    """Initial-state reference values used by the vacuum criterion."""
    xu = np.asarray(x_unit, dtype=float)
    xn = 2.0 * xu - 1.0
    band = 0.25 * np.percentile(np.abs(xn), 95)
    return {
        "init_centrist_mass_025_075": float(np.mean((xu >= 0.25) & (xu <= 0.75))),
        "init_centrist_mass_040_060": float(np.mean((xu >= 0.40) & (xu <= 0.60))),
        "init_centrist_mass_relative": float(np.mean(np.abs(xn) <= band)),
        "init_global_variance": float(np.var(xu)),
    }


# Compatibility API used by the baseline tests and dip-statistic analysis.
def sarle_bimodality_coefficient(x):
    return sarle_bc(x)


def compute_terminal_metrics(graph, opinions, model: str, seed: int = 42):
    """Compatibility wrapper with local Hartigan dip-test output.

    The baseline runners call :func:`terminal_metrics` directly. This wrapper
    preserves the established API while also returning the dip statistic.
    """
    x = np.asarray(opinions, dtype=float)
    if model.lower() == "baumann":
        out = terminal_metrics(graph, x_native=x, seed=seed)
        out["centrist_mass_scale_free"] = out["centrist_mass_relative"]
    else:
        x_unit = (np.clip(x, -1.0, 1.0) + 1.0) / 2.0 if np.nanmin(x) < 0 else x
        out = terminal_metrics(graph, x_unit=x_unit, seed=seed)
    finite = np.sort(x[np.isfinite(x)])
    if len(finite) < 4 or np.ptp(finite) <= 1e-15:
        dip, pvalue = 0.0, 1.0
    else:
        dip, pvalue = diptest(finite)
    out["dip_statistic"] = float(dip)
    out["dip_pvalue"] = float(pvalue)
    out["cross_opinion_edge_ratio"] = out["cross_opinion_edge_fraction"]
    return out
