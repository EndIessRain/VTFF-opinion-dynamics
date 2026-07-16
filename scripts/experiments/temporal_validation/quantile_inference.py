"""NumPy-based clustered inference for the quantile specification.

Implements: OLS and logit with CR1 cluster-robust SEs, expanding-window CV,
Wilson intervals, B-spline design, single-breakpoint threshold regression
with bootstrap CI and a bootstrap sup-F (Davies-style) test, cross-
correlation lead-lag, and bivariate Granger F-tests.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sstats
from scipy.interpolate import BSpline


# ---------------- linear algebra helpers ----------------

def _xtx_inv(X):
    return np.linalg.pinv(X.T @ X)


def ols_cluster(X, y, clusters):
    """OLS with CR1 cluster-robust SEs. X includes intercept/FE columns.

    Returns dict with beta, se, t, p, r2, n, n_clusters (arrays aligned to X cols).
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    XtXi = _xtx_inv(X)
    beta = XtXi @ (X.T @ y)
    resid = y - X @ beta
    uniq, codes = np.unique(np.asarray(clusters), return_inverse=True)
    S = np.zeros((len(uniq), k))
    np.add.at(S, codes, X * resid[:, None])
    meat = S.T @ S
    g = len(uniq)
    adj = (g / (g - 1)) * ((n - 1) / max(n - k, 1))
    V = adj * XtXi @ meat @ XtXi
    se = np.sqrt(np.maximum(np.diag(V), 0))
    tval = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    p = 2 * sstats.t.sf(np.abs(tval), df=max(g - 1, 1))
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    ll = -0.5 * n * (np.log(2 * np.pi * ss_res / n) + 1)
    return dict(beta=beta, se=se, t=tval, p=p, r2=r2, n=n, n_clusters=g,
                aic=2 * k - 2 * ll, bic=k * np.log(n) - 2 * ll, resid=resid)


def logit_fit(X, y, max_iter=100, tol=1e-10, ridge=1e-8):
    """Unpenalized logistic regression via Newton-Raphson (tiny ridge for stability)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        grad = X.T @ (y - mu) - ridge * beta
        H = (X * W[:, None]).T @ X + ridge * np.eye(k)
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    eta = np.clip(X @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    ll = float(np.sum(y * np.log(np.clip(mu, 1e-12, 1)) +
                      (1 - y) * np.log(np.clip(1 - mu, 1e-12, 1))))
    return beta, mu, ll


def logit_cluster(X, y, clusters):
    """Logit with CR1 cluster-robust sandwich SEs."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    beta, mu, ll = logit_fit(X, y)
    W = mu * (1 - mu)
    H = (X * W[:, None]).T @ X + 1e-8 * np.eye(k)
    Hinv = np.linalg.pinv(H)
    scores = X * (y - mu)[:, None]
    uniq, codes = np.unique(np.asarray(clusters), return_inverse=True)
    S = np.zeros((len(uniq), k))
    np.add.at(S, codes, scores)
    meat = S.T @ S
    g = len(uniq)
    adj = g / (g - 1)
    V = adj * Hinv @ meat @ Hinv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    z = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    p = 2 * sstats.norm.sf(np.abs(z))
    return dict(beta=beta, se=se, z=z, p=p, n=n, n_clusters=g, ll=ll,
                aic=2 * k - 2 * ll, bic=k * np.log(n) - 2 * ll, mu=mu)


# ---------------- design helpers ----------------

def month_dummies(periods):
    """Drop-first month dummies; returns (matrix, labels)."""
    uniq = sorted(set(periods))
    cols = []
    for u in uniq[1:]:
        cols.append((np.asarray(periods) == u).astype(float))
    M = np.column_stack(cols) if cols else np.empty((len(periods), 0))
    return M, uniq[1:]


def design(df, xcols, periods_col="month", add_intercept=True):
    parts = []
    names = []
    if add_intercept:
        parts.append(np.ones((len(df), 1)))
        names.append("const")
    for c in xcols:
        parts.append(df[c].to_numpy(float).reshape(-1, 1))
        names.append(c)
    M, labels = month_dummies(df[periods_col].astype(str).to_numpy())
    if M.shape[1]:
        parts.append(M)
        names.extend([f"m_{u}" for u in labels])
    return np.hstack(parts), names


def zscore(a):
    a = np.asarray(a, float)
    sd = a.std(ddof=0)
    return (a - a.mean()) / sd if sd > 0 else a * 0.0


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def bspline_basis(x, df=4):
    """Cubic B-spline basis with df columns (interior knots at quantiles)."""
    x = np.asarray(x, float)
    n_interior = max(df - 3, 0)
    if n_interior > 0:
        qs = np.linspace(0, 1, n_interior + 2)[1:-1]
        interior = np.quantile(x, qs)
    else:
        interior = np.array([])
    lo, hi = x.min(), x.max()
    t = np.r_[[lo] * 4, interior, [hi] * 4]
    n_basis = len(t) - 4
    cols = []
    for i in range(n_basis):
        c = np.zeros(n_basis)
        c[i] = 1.0
        cols.append(BSpline(t, c, 3, extrapolate=True)(x))
    B = np.column_stack(cols)
    return B[:, 1:]  # drop one column (absorbed by intercept)


# ---------------- threshold regression ----------------

def threshold_scan(x, y, X_ctrl, clusters, grid=None, n_grid=30, trim=0.1):
    """Single-breakpoint model y ~ ctrl + x + max(x-c,0); grid-search c by SSR."""
    x = np.asarray(x, float)
    if grid is None:
        lo, hi = np.quantile(x, [trim, 1 - trim])
        grid = np.linspace(lo, hi, n_grid)
    best = None
    for c in grid:
        hinge = np.maximum(x - c, 0)
        X = np.hstack([X_ctrl, x.reshape(-1, 1), hinge.reshape(-1, 1)])
        r = ols_cluster(X, y, clusters)
        ssr = float(r["resid"] @ r["resid"])
        if best is None or ssr < best[1]:
            best = (c, ssr, r)
    return best  # (c_hat, ssr, fit)


def threshold_test_bootstrap(x, y, X_ctrl, clusters, n_boot=300, seed=42):
    """Bootstrap sup-F test for the existence of a breakpoint (Davies problem):
    compare SSR gain of the best hinge vs a linear model, refitting on
    residual-resampled data generated under the linear null."""
    rng = np.random.default_rng(seed)
    X_lin = np.hstack([X_ctrl, np.asarray(x, float).reshape(-1, 1)])
    lin = ols_cluster(X_lin, y, clusters)
    ssr_lin = float(lin["resid"] @ lin["resid"])
    c_hat, ssr_thr, fit_thr = threshold_scan(x, y, X_ctrl, clusters)
    n, k = X_lin.shape
    stat = (ssr_lin - ssr_thr) / max(ssr_thr / (n - k - 1), 1e-12)
    yhat_lin = y - lin["resid"]
    stats_null = []
    for _ in range(n_boot):
        yb = yhat_lin + rng.choice(lin["resid"], size=n, replace=True)
        lb = ols_cluster(X_lin, yb, clusters)
        ssr0 = float(lb["resid"] @ lb["resid"])
        _, ssr1, _ = threshold_scan(x, yb, X_ctrl, clusters, n_grid=15)
        stats_null.append((ssr0 - ssr1) / max(ssr1 / (n - k - 1), 1e-12))
    p = float(np.mean(np.asarray(stats_null) >= stat))
    return dict(c_hat=c_hat, stat=stat, p_boot=p, ssr_lin=ssr_lin, ssr_thr=ssr_thr,
                fit_thr=fit_thr, lin=lin)


def threshold_ci_bootstrap(x, y, X_ctrl, clusters, n_boot=500, seed=43):
    """Pairs-bootstrap CI for the breakpoint location."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(y)
    cs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        c, _, _ = threshold_scan(x[idx], y[idx], X_ctrl[idx], np.asarray(clusters)[idx],
                                 n_grid=15)
        cs.append(c)
    return float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5)), cs


# ---------------- time series ----------------

def crosscorr(a, b, max_lag=6):
    """corr(a_t, b_{t+lag}) for lag in [-max_lag, max_lag]; positive lag
    means a LEADS b. Series are first-differenced by caller if desired."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    out = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, z = a[: len(a) - lag], b[lag:]
        else:
            x, z = a[-lag:], b[: len(b) + lag]
        ok = ~(np.isnan(x) | np.isnan(z))
        out[lag] = float(np.corrcoef(x[ok], z[ok])[0, 1]) if ok.sum() > 3 else np.nan
    return out


def granger(a, b, max_p=3):
    """F-test: do lags of a improve prediction of b? BIC-selected lag order."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    best = None
    for p_lag in range(1, max_p + 1):
        n = len(b) - p_lag
        if n < 10:
            continue
        Yb = b[p_lag:]
        lag_b = np.column_stack([b[p_lag - i - 1: len(b) - i - 1] for i in range(p_lag)])
        lag_a = np.column_stack([a[p_lag - i - 1: len(a) - i - 1] for i in range(p_lag)])
        X0 = np.hstack([np.ones((n, 1)), lag_b])
        X1 = np.hstack([X0, lag_a])
        b0 = np.linalg.lstsq(X0, Yb, rcond=None)[0]
        b1 = np.linalg.lstsq(X1, Yb, rcond=None)[0]
        ssr0 = float(((Yb - X0 @ b0) ** 2).sum())
        ssr1 = float(((Yb - X1 @ b1) ** 2).sum())
        k1 = X1.shape[1]
        bic = n * np.log(max(ssr1, 1e-300) / n) + k1 * np.log(n)
        F = ((ssr0 - ssr1) / p_lag) / max(ssr1 / (n - k1), 1e-12)
        pval = float(sstats.f.sf(F, p_lag, n - k1))
        if best is None or bic < best["bic"]:
            best = dict(lag=p_lag, F=F, p=pval, bic=bic)
    return best or dict(lag=np.nan, F=np.nan, p=np.nan, bic=np.nan)
