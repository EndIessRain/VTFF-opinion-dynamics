"""Prespecified analyses for the fixed-universe temporal panel."""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pygam import LinearGAM, LogisticGAM, l, s
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from statsmodels.tsa.api import VAR


OUTCOMES = ("edge_dissolution", "interaction_decay", "split", "cross_frac_change")
CONTROLS = (
    "log_community_size",
    "mean_internal_degree",
    "log_community_activity",
    "activity_log_change",
    "mean_extremity",
    "mean_hostility_ratio",
    "community_age",
)


def _standardize(frame: pd.DataFrame, columns: Iterable[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    result = frame.copy()
    names: dict[str, str] = {}
    for column in columns:
        target = f"z_{column}"
        values = pd.to_numeric(result[column], errors="coerce")
        scale = float(values.std(ddof=0))
        result[target] = (values - values.mean()) / scale if scale > 1e-12 else 0.0
        names[column] = target
    return result, names


def _fit_formula(
    frame: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    community_fe: bool = False,
):
    terms = list(predictors) + ["C(month)"]
    if community_fe:
        terms.append("C(community_id)")
    formula = f"{outcome} ~ " + " + ".join(terms)
    if outcome == "split" and not community_fe:
        model = smf.glm(formula, data=frame, family=sm.families.Binomial())
        return model.fit(
            cov_type="cluster",
            cov_kwds={"groups": frame.loc[model.data.row_labels, "community_id"]},
        )
    model = smf.ols(formula, data=frame)
    return model.fit(
        cov_type="cluster",
        cov_kwds={"groups": frame.loc[model.data.row_labels, "community_id"]},
    )


def fit_panel_regressions(panel: pd.DataFrame, include_community_fe: bool = True) -> pd.DataFrame:
    """Fit controls-only and controls-plus-variance models for all outcomes."""
    required = set(OUTCOMES) | set(CONTROLS) | {"var_local", "month", "community_id"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"Panel is missing required columns: {missing}")
    prepared = panel.copy()
    for column in ("activity_log_change", "mean_hostility_ratio"):
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared[column] = prepared[column].fillna(prepared[column].median())
    prepared, names = _standardize(prepared, ["var_local", *CONTROLS])
    control_terms = [names[column] for column in CONTROLS]
    rows: list[dict[str, object]] = []
    specifications = [
        ("controls_only", control_terms, False),
        ("controls_plus_variance", [*control_terms, names["var_local"]], False),
    ]
    if include_community_fe:
        specifications.append(
            ("community_fe_controls_plus_variance", [*control_terms, names["var_local"]], True)
        )
    for outcome in OUTCOMES:
        for model_name, predictors, community_fe in specifications:
            row: dict[str, object] = {
                "outcome": outcome,
                "model": model_name,
                "status": "ok",
                "error": "",
                "n_obs": 0,
                "var_local_coefficient": np.nan,
                "var_local_pvalue": np.nan,
                "fit_statistic": np.nan,
                "aic": np.nan,
                "bic": np.nan,
            }
            try:
                columns = [outcome, "month", "community_id", *predictors]
                data = prepared[columns].replace([np.inf, -np.inf], np.nan).dropna()
                if len(data) < max(20, len(predictors) + 5):
                    raise ValueError(f"insufficient complete rows: {len(data)}")
                fitted = _fit_formula(data, outcome, predictors, community_fe=community_fe)
                variance_name = names["var_local"]
                row.update(
                    {
                        "n_obs": int(fitted.nobs),
                        "var_local_coefficient": float(fitted.params.get(variance_name, np.nan)),
                        "var_local_pvalue": float(fitted.pvalues.get(variance_name, np.nan)),
                        "fit_statistic": float(
                            getattr(fitted, "prsquared", getattr(fitted, "rsquared", np.nan))
                        ),
                        "aic": float(fitted.aic),
                        "bic": float(getattr(fitted, "bic_llf", getattr(fitted, "bic", np.nan))),
                    }
                )
            except Exception as exc:
                row["status"] = "error"
                row["error"] = repr(exc)
            rows.append(row)
    return pd.DataFrame(rows)


def expanding_time_folds(
    months: Iterable[str], n_splits: int = 5, min_train_periods: int = 8
) -> list[tuple[list[str], list[str]]]:
    unique = sorted({str(month) for month in months})
    if len(unique) <= min_train_periods:
        return []
    remaining = len(unique) - min_train_periods
    test_size = max(1, remaining // n_splits)
    starts = np.linspace(min_train_periods, len(unique) - 1, n_splits, dtype=int)
    folds: list[tuple[list[str], list[str]]] = []
    for start in starts:
        stop = min(len(unique), start + test_size)
        test = unique[start:stop]
        if test:
            folds.append((unique[:start], test))
    return folds


def _design_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    numeric = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def time_blocked_cv(panel: pd.DataFrame) -> pd.DataFrame:
    """Five expanding-window comparisons for all prespecified outcomes."""
    rows: list[dict[str, object]] = []
    folds = expanding_time_folds(panel["month"], n_splits=5, min_train_periods=8)
    specifications = {
        "controls_only": list(CONTROLS),
        "controls_plus_variance": [*CONTROLS, "var_local"],
        "variance_only": ["var_local"],
    }
    for fold_index, (train_months, test_months) in enumerate(folds, start=1):
        train_all = panel.loc[panel["month"].isin(train_months)].copy()
        test_all = panel.loc[panel["month"].isin(test_months)].copy()
        for outcome in OUTCOMES:
            for model_name, predictors in specifications.items():
                columns = [outcome, *predictors]
                train = train_all[columns].replace([np.inf, -np.inf], np.nan).dropna()
                test = test_all[columns].replace([np.inf, -np.inf], np.nan).dropna()
                row: dict[str, object] = {
                    "fold": fold_index,
                    "outcome": outcome,
                    "model": model_name,
                    "metric": "auc" if outcome == "split" else "oos_r2",
                    "value": np.nan,
                    "n_train": len(train),
                    "n_test": len(test),
                    "status": "ok",
                    "error": "",
                }
                try:
                    if train.empty or test.empty:
                        raise ValueError("empty train or test fold")
                    x_train = _design_matrix(train, predictors)
                    x_test = _design_matrix(test, predictors)
                    mean = x_train.mean()
                    scale = x_train.std(ddof=0).replace(0, 1.0)
                    x_train = (x_train - mean) / scale
                    x_test = (x_test - mean) / scale
                    if outcome == "split":
                        if train[outcome].nunique() < 2 or test[outcome].nunique() < 2:
                            raise ValueError("split fold has a single class")
                        model = LogisticRegression(max_iter=2000, random_state=42).fit(x_train, train[outcome])
                        prediction = model.predict_proba(x_test)[:, 1]
                        row["value"] = float(roc_auc_score(test[outcome], prediction))
                    else:
                        model = LinearRegression().fit(x_train, train[outcome])
                        prediction = model.predict(x_test)
                        row["value"] = float(r2_score(test[outcome], prediction))
                except Exception as exc:
                    row["status"] = "error"
                    row["error"] = repr(exc)
                rows.append(row)
    return pd.DataFrame(rows)


def cross_correlation_lags(
    predictor: Sequence[float], outcome: Sequence[float], max_lag: int = 6
) -> pd.DataFrame:
    """Positive lag means predictor values occur before the aligned outcome."""
    x = np.asarray(predictor, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if len(x) != len(y):
        raise ValueError("predictor and outcome must have equal length")
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            left, right = x[:-lag], y[lag:]
        elif lag < 0:
            left, right = x[-lag:], y[:lag]
        else:
            left, right = x, y
        valid = np.isfinite(left) & np.isfinite(right)
        correlation = (
            float(np.corrcoef(left[valid], right[valid])[0, 1])
            if valid.sum() >= 3 and np.std(left[valid]) > 0 and np.std(right[valid]) > 0
            else np.nan
        )
        rows.append({"lag": lag, "correlation": correlation, "n_pairs": int(valid.sum())})
    return pd.DataFrame(rows)


def leadlag_table(network: pd.DataFrame) -> pd.DataFrame:
    predictor = pd.to_numeric(
        network["network_weighted_mean_local_variance"], errors="coerce"
    ).diff().to_numpy()
    rows = []
    for outcome in (
        "network_modularity",
        "network_cross_community_edge_fraction",
        "monthly_total_edge_dissolution",
    ):
        values = pd.to_numeric(network[outcome], errors="coerce").diff().to_numpy()
        table = cross_correlation_lags(predictor, values, max_lag=6)
        table["outcome"] = outcome
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def granger_table(network: pd.DataFrame, max_lag: int = 6) -> pd.DataFrame:
    predictor_name = "network_weighted_mean_local_variance"
    rows: list[dict[str, object]] = []
    for outcome in (
        "network_modularity",
        "network_cross_community_edge_fraction",
        "monthly_total_edge_dissolution",
    ):
        data = network[[predictor_name, outcome]].apply(pd.to_numeric, errors="coerce").diff().dropna()
        for direction, caused, causing in (
            ("variance_to_fragmentation", outcome, predictor_name),
            ("fragmentation_to_variance", predictor_name, outcome),
        ):
            row: dict[str, object] = {
                "outcome": outcome,
                "direction": direction,
                "selected_lag": np.nan,
                "test_statistic": np.nan,
                "pvalue": np.nan,
                "status": "ok",
                "error": "",
            }
            try:
                usable_max = min(max_lag, max(1, len(data) // 4))
                model = VAR(data)
                selected = model.select_order(usable_max)
                lag = int(selected.selected_orders.get("bic") or 1)
                lag = max(1, min(lag, usable_max))
                fitted = model.fit(lag)
                test = fitted.test_causality(caused=caused, causing=[causing], kind="f")
                row.update(
                    {
                        "selected_lag": lag,
                        "test_statistic": float(test.test_statistic),
                        "pvalue": float(test.pvalue),
                    }
                )
            except Exception as exc:
                row["status"] = "error"
                row["error"] = repr(exc)
            rows.append(row)
    return pd.DataFrame(rows)


def circular_shift_by_community(panel: pd.DataFrame, column: str, seed: int) -> pd.DataFrame:
    result = panel.copy()
    rng = np.random.default_rng(seed)
    for _, indices in result.groupby("community_id", sort=True).groups.items():
        ordered = result.loc[indices].sort_values("month").index.to_numpy()
        if len(ordered) <= 1:
            continue
        shift = int(rng.integers(1, len(ordered)))
        result.loc[ordered, column] = np.roll(result.loc[ordered, column].to_numpy(), shift)
    return result


def recompute_shuffled_variance(node_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    frame = node_panel.copy()
    rng = np.random.default_rng(seed)
    pieces = []
    for period, group in frame.groupby("period", sort=True):
        shuffled = group.copy()
        values = shuffled["opinion"].to_numpy(dtype=float)
        valid = np.isfinite(values)
        values[valid] = rng.permutation(values[valid])
        shuffled["opinion"] = values
        pieces.append(shuffled)
    combined = pd.concat(pieces, ignore_index=True) if pieces else frame.iloc[0:0]
    result = (
        combined.groupby(["period", "community_id"], as_index=False)["opinion"]
        .var(ddof=0)
        .rename(columns={"period": "month", "opinion": "var_local"})
    )
    return result


def threshold_grid_fit(
    x: Sequence[float], y: Sequence[float], grid_size: int = 81, binary: bool = False
) -> dict[str, float]:
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[valid], y_values[valid]
    if len(x_values) < 12:
        raise ValueError("threshold fit requires at least 12 observations")
    lower, upper = np.quantile(x_values, [0.1, 0.9])
    best: dict[str, float] | None = None
    for threshold in np.linspace(lower, upper, grid_size):
        design = np.column_stack(
            [np.ones(len(x_values)), x_values, np.maximum(x_values - threshold, 0.0)]
        )
        if binary:
            fitted = sm.GLM(y_values, design, family=sm.families.Binomial()).fit(disp=0)
            candidate = {
                "threshold": float(threshold),
                "aic": float(fitted.aic),
                "bic": float(-2.0 * fitted.llf + design.shape[1] * np.log(len(y_values))),
                "rss": float(np.sum((y_values - fitted.predict(design)) ** 2)),
            }
        else:
            coefficients, _, _, _ = np.linalg.lstsq(design, y_values, rcond=None)
            residuals = y_values - design @ coefficients
            rss = float(np.sum(residuals ** 2))
            safe_rss = max(rss, 1e-15)
            candidate = {
                "threshold": float(threshold),
                "aic": float(len(y_values) * np.log(safe_rss / len(y_values)) + 2 * design.shape[1]),
                "bic": float(len(y_values) * np.log(safe_rss / len(y_values)) + design.shape[1] * np.log(len(y_values))),
                "rss": rss,
            }
        if best is None or candidate["aic"] < best["aic"]:
            best = candidate
    if best is None:
        raise RuntimeError("threshold grid produced no candidate")
    return best


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    z = float(norm.ppf(0.5 + confidence / 2.0))
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def binned_risk_table(panel: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    frame = panel[["var_local", "split", "edge_dissolution"]].dropna().copy()
    frame["variance_bin"] = pd.qcut(frame["var_local"], q=bins, duplicates="drop")
    rows = []
    for interval, group in frame.groupby("variance_bin", observed=True):
        successes = int(group["split"].sum())
        lower, upper = wilson_interval(successes, len(group))
        rows.append(
            {
                "bin": str(interval),
                "var_local_mean": float(group["var_local"].mean()),
                "n": int(len(group)),
                "split_rate": float(group["split"].mean()),
                "split_ci_lower": lower,
                "split_ci_upper": upper,
                "edge_dissolution_mean": float(group["edge_dissolution"].mean()),
            }
        )
    return pd.DataFrame(rows)


def nonlinear_comparison(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare linear, GAM, and one-break models for the two H2 outcomes."""
    comparison_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, float | str]] = []
    predictors = ["var_local", *CONTROLS]
    for outcome in ("split", "edge_dissolution"):
        data = panel[[outcome, *predictors]].replace([np.inf, -np.inf], np.nan).dropna()
        x = data[predictors].to_numpy(dtype=float)
        y = data[outcome].to_numpy(dtype=float)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale <= 1e-12] = 1.0
        z = (x - mean) / scale
        binary = outcome == "split"

        linear_design = sm.add_constant(z)
        linear = sm.GLM(y, linear_design, family=sm.families.Binomial()).fit() if binary else sm.OLS(y, linear_design).fit()
        comparison_rows.append(
            {
                "outcome": outcome,
                "model": "linear",
                "aic": float(linear.aic),
                "bic": float(-2.0 * linear.llf + linear_design.shape[1] * np.log(len(y))),
                "threshold": np.nan,
                "davies_pvalue": np.nan,
            }
        )

        terms = s(0)
        for column_index in range(1, z.shape[1]):
            terms += l(column_index)
        gam = (LogisticGAM(terms, max_iter=200) if binary else LinearGAM(terms, max_iter=200)).fit(z, y)
        comparison_rows.append(
            {
                "outcome": outcome,
                "model": "gam",
                "aic": float(gam.statistics_.get("AIC", np.nan)),
                "bic": float(gam.statistics_.get("AIC", np.nan) + (np.log(len(y)) - 2.0) * gam.statistics_.get("edof", 0.0)),
                "threshold": np.nan,
                "davies_pvalue": np.nan,
            }
        )

        threshold = threshold_grid_fit(data["var_local"], y, binary=binary)
        try:
            from piecewise_regression import davies_test
            davies_pvalue = float(davies_test(data["var_local"].to_numpy(), y))
        except Exception:
            davies_pvalue = np.nan
        comparison_rows.append(
            {
                "outcome": outcome,
                "model": "threshold",
                "aic": threshold["aic"],
                "bic": threshold["bic"],
                "threshold": threshold["threshold"],
                "davies_pvalue": davies_pvalue,
            }
        )

        grid = np.linspace(float(data["var_local"].min()), float(data["var_local"].max()), 200)
        reference = np.tile(np.nanmedian(x, axis=0), (len(grid), 1))
        reference[:, 0] = grid
        reference_z = (reference - mean) / scale
        gam_prediction = gam.predict_mu(reference_z)
        hinge = np.maximum(grid - threshold["threshold"], 0.0)
        threshold_design = np.column_stack([np.ones(len(y)), data["var_local"], np.maximum(data["var_local"] - threshold["threshold"], 0.0)])
        if binary:
            threshold_fit = sm.GLM(y, threshold_design, family=sm.families.Binomial()).fit()
            threshold_prediction = threshold_fit.predict(np.column_stack([np.ones(len(grid)), grid, hinge]))
        else:
            coefficients = np.linalg.lstsq(threshold_design, y, rcond=None)[0]
            threshold_prediction = np.column_stack([np.ones(len(grid)), grid, hinge]) @ coefficients
        for value, gam_value, threshold_value in zip(grid, gam_prediction, threshold_prediction):
            curve_rows.extend(
                [
                    {"outcome": outcome, "model": "gam", "var_local": value, "prediction": float(gam_value)},
                    {"outcome": outcome, "model": "threshold", "var_local": value, "prediction": float(threshold_value)},
                ]
            )
    return pd.DataFrame(comparison_rows), pd.DataFrame(curve_rows)


_BOOTSTRAP_PANEL: pd.DataFrame | None = None
_BOOTSTRAP_OUTCOME = ""


def _init_bootstrap_worker(panel: pd.DataFrame, outcome: str) -> None:
    global _BOOTSTRAP_PANEL, _BOOTSTRAP_OUTCOME
    _BOOTSTRAP_PANEL = panel
    _BOOTSTRAP_OUTCOME = outcome


def _bootstrap_worker(task: tuple[int, int]) -> dict[str, object]:
    iteration, seed = task
    if _BOOTSTRAP_PANEL is None:
        raise RuntimeError("bootstrap worker was not initialized")
    panel = _BOOTSTRAP_PANEL
    outcome = _BOOTSTRAP_OUTCOME
    rng = np.random.default_rng(seed)
    communities = np.asarray(sorted(panel["community_id"].unique()))
    sampled = rng.choice(communities, size=len(communities), replace=True)
    pieces = [panel.loc[panel["community_id"] == community] for community in sampled]
    sample = pd.concat(pieces, ignore_index=True)
    try:
        fitted = threshold_grid_fit(
            sample["var_local"], sample[outcome], binary=outcome == "split"
        )
        return {
            "iteration": iteration,
            "outcome": outcome,
            "threshold": fitted["threshold"],
            "status": "ok",
            "error": "",
        }
    except Exception as exc:
        return {
            "iteration": iteration,
            "outcome": outcome,
            "threshold": np.nan,
            "status": "error",
            "error": repr(exc),
        }


def bootstrap_thresholds(
    panel: pd.DataFrame,
    outcome: str,
    n_bootstrap: int = 500,
    seed: int = 42,
    workers: int = 1,
) -> pd.DataFrame:
    workers = max(1, min(int(workers), 16))
    tasks = [(iteration, seed + iteration) for iteration in range(n_bootstrap)]
    if workers == 1:
        _init_bootstrap_worker(panel, outcome)
        rows = [_bootstrap_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_bootstrap_worker,
            initargs=(panel, outcome),
        ) as executor:
            rows = list(executor.map(_bootstrap_worker, tasks, chunksize=2))
    return pd.DataFrame(rows)


_PERMUTATION_PANEL: pd.DataFrame | None = None
_PERMUTATION_NODE_PANEL: pd.DataFrame | None = None


def _init_permutation_worker(panel: pd.DataFrame, node_panel: pd.DataFrame) -> None:
    global _PERMUTATION_PANEL, _PERMUTATION_NODE_PANEL
    _PERMUTATION_PANEL = panel
    _PERMUTATION_NODE_PANEL = node_panel


def _permutation_worker(args: tuple[str, int]) -> dict[str, object]:
    method, seed = args
    if _PERMUTATION_PANEL is None or _PERMUTATION_NODE_PANEL is None:
        raise RuntimeError("permutation worker was not initialized")
    panel = _PERMUTATION_PANEL
    node_panel = _PERMUTATION_NODE_PANEL
    if method == "circular_shift":
        permuted = circular_shift_by_community(panel, "var_local", seed)
    else:
        variances = recompute_shuffled_variance(node_panel, seed)
        permuted = panel.drop(columns=["var_local"]).merge(
            variances, on=["month", "community_id"], how="left"
        )
    regressions = fit_panel_regressions(permuted, include_community_fe=False)
    selected = regressions.loc[regressions["model"] == "controls_plus_variance"]
    return {
        "iteration": seed,
        "method": method,
        **{
            f"{row.outcome}_coefficient": row.var_local_coefficient
            for row in selected.itertuples(index=False)
        },
    }


def permutation_nulls(
    panel: pd.DataFrame,
    node_panel: pd.DataFrame,
    n_iterations: int = 1000,
    workers: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    workers = max(1, min(int(workers), 16))
    tasks = [
        (method, 10_000 * method_index + iteration)
        for method_index, method in enumerate(("circular_shift", "node_shuffle"))
        for iteration in range(n_iterations)
    ]
    if workers == 1:
        _init_permutation_worker(panel, node_panel)
        rows = [_permutation_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_permutation_worker,
            initargs=(panel, node_panel),
        ) as executor:
            rows = list(executor.map(_permutation_worker, tasks, chunksize=5))
    detail = pd.DataFrame(rows)
    observed = fit_panel_regressions(panel, include_community_fe=False)
    observed = observed.loc[observed["model"] == "controls_plus_variance"]
    summaries = []
    for method, group in detail.groupby("method"):
        for row in observed.itertuples(index=False):
            column = f"{row.outcome}_coefficient"
            null = pd.to_numeric(group[column], errors="coerce").dropna().to_numpy()
            empirical = (
                (1.0 + np.sum(np.abs(null) >= abs(row.var_local_coefficient))) / (1.0 + len(null))
                if len(null) else np.nan
            )
            summaries.append(
                {
                    "method": method,
                    "outcome": row.outcome,
                    "observed_coefficient": row.var_local_coefficient,
                    "empirical_pvalue": empirical,
                    "n_valid": len(null),
                }
            )
    return pd.DataFrame(summaries), detail
