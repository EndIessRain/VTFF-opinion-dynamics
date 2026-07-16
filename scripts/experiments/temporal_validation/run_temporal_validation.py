"""Build and analyse the fixed-universe Reddit temporal panel."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CORE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (CORE_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyze_panel import (  # noqa: E402
    OUTCOMES,
    binned_risk_table,
    bootstrap_thresholds,
    fit_panel_regressions,
    granger_table,
    leadlag_table,
    nonlinear_comparison,
    permutation_nulls,
    time_blocked_cv,
)
from fixed_universe_panel import (  # noqa: E402
    build_fixed_universe_panel,
    read_fixed_universe_events,
)


GLOBAL_SEED = 42
MAIN_MONTHS = pd.period_range("2014-01", "2017-04", freq="M")


def validated_workers(value: int) -> int:
    if int(value) < 1:
        raise ValueError("workers must be at least 1")
    return min(int(value), 16)


def robustness_configurations() -> list[dict[str, Any]]:
    return [
        {"name": "bimonthly", "slice_months": 2},
        {"name": "quarterly", "slice_months": 3},
        {"name": "opinion_window_2", "rolling_window": 2},
        {"name": "opinion_window_6", "rolling_window": 6},
        {"name": "louvain", "community_method": "louvain"},
        {"name": "jaccard_0.2", "jaccard_threshold": 0.2},
        {"name": "jaccard_0.4", "jaccard_threshold": 0.4},
        {"name": "min_members_20", "min_members": 20},
        {"name": "exclude_2016_election", "exclude_election": True},
        {"name": "quantile_mapping", "mapping": "quantile"},
    ]


def _reperiodize(
    events: pd.DataFrame,
    months: pd.PeriodIndex,
    slice_months: int,
) -> tuple[pd.DataFrame, pd.PeriodIndex]:
    if slice_months == 1:
        return events.copy(), months
    starts = [months[index] for index in range(0, len(months), slice_months)]
    mapping = {
        month: starts[index // slice_months]
        for index, month in enumerate(months)
    }
    frame = events.copy()
    frame["period"] = frame["period"].map(mapping)
    frame = frame.dropna(subset=["period"])
    return frame, pd.PeriodIndex(starts, freq="M")


def _build_variant(
    events: pd.DataFrame,
    universe: set[str],
    configuration: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = dict(configuration)
    config.pop("name", None)
    slice_months = int(config.pop("slice_months", 1))
    exclude_election = bool(config.pop("exclude_election", False))
    frame, periods = _reperiodize(events, MAIN_MONTHS, slice_months)
    panel, network, node_panel = build_fixed_universe_panel(
        frame,
        periods=periods,
        universe=universe,
        rolling_window=int(config.pop("rolling_window", 3)),
        mapping=str(config.pop("mapping", "linear")),
        community_method=str(config.pop("community_method", "leiden")),
        jaccard_threshold=float(config.pop("jaccard_threshold", 0.3)),
        min_members=int(config.pop("min_members", 10)),
        min_observed=5,
        resolution=1.0,
        seed=GLOBAL_SEED,
    )
    if config:
        raise ValueError(f"Unused variant arguments: {sorted(config)}")
    if exclude_election:
        excluded = {str(period) for period in pd.period_range("2016-08", "2016-12", freq="M")}
        panel = panel.loc[~panel["month"].isin(excluded)].copy()
        network = network.loc[~network["month"].isin(excluded)].copy()
        node_panel = node_panel.loc[~node_panel["period"].isin(excluded)].copy()
    return panel, network, node_panel


def _robust_worker(
    events: pd.DataFrame,
    universe: set[str],
    configuration: dict[str, Any],
) -> tuple[str, pd.DataFrame, dict[str, Any]]:
    name = str(configuration["name"])
    started = time.perf_counter()
    try:
        panel, _, _ = _build_variant(events, universe, configuration)
        regressions = fit_panel_regressions(panel, include_community_fe=False)
        regressions.insert(0, "branch", name)
        metadata = {
            "name": name,
            "status": "ok",
            "error": "",
            "panel_rows": int(len(panel)),
            "runtime_seconds": time.perf_counter() - started,
        }
        return name, regressions, metadata
    except Exception as exc:
        return name, pd.DataFrame(), {
            "name": name,
            "status": "error",
            "error": repr(exc),
            "panel_rows": 0,
            "runtime_seconds": time.perf_counter() - started,
        }


def _robust_worker_from_checkpoint(
    event_checkpoint: str,
    universe: set[str],
    configuration: dict[str, Any],
) -> tuple[str, pd.DataFrame, dict[str, Any]]:
    events = pd.read_pickle(event_checkpoint)
    return _robust_worker(events, universe, configuration)


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _configure_figures() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def _make_figures(
    output_dir: Path,
    leadlag: pd.DataFrame,
    binned: pd.DataFrame,
    curves: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> None:
    _configure_figures()
    colors = ["#3B6FB6", "#D17A3F", "#5B9279"]
    fig, axis = plt.subplots(figsize=(6.8, 3.4))
    for color, (outcome, group) in zip(colors, leadlag.groupby("outcome", sort=True)):
        axis.plot(group["lag"], group["correlation"], marker="o", ms=3, color=color, label=outcome)
    axis.axvline(0, color="0.5", lw=0.8)
    axis.axhline(0, color="0.8", lw=0.8)
    axis.set(xlabel="Lag (months; positive = variance leads)", ylabel="Cross-correlation")
    axis.legend(fontsize=7)
    _save_figure(fig, output_dir, "fig_leadlag")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axes[0].errorbar(
        binned["var_local_mean"],
        binned["split_rate"],
        yerr=np.vstack(
            [
                binned["split_rate"] - binned["split_ci_lower"],
                binned["split_ci_upper"] - binned["split_rate"],
            ]
        ),
        marker="o",
        color="#3B6FB6",
        capsize=2,
    )
    axes[0].set(xlabel="Local opinion variance", ylabel="Split risk")
    axes[1].plot(
        binned["var_local_mean"], binned["edge_dissolution_mean"], marker="o", color="#D17A3F"
    )
    axes[1].set(xlabel="Local opinion variance", ylabel="Edge dissolution")
    fig.tight_layout()
    _save_figure(fig, output_dir, "fig_binned_risk")

    for model, stem in (("gam", "fig_gam_pdp"), ("threshold", "fig_threshold")):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for axis, outcome in zip(axes, ("split", "edge_dissolution")):
            group = curves.loc[(curves["model"] == model) & (curves["outcome"] == outcome)]
            axis.plot(group["var_local"], group["prediction"], color="#3B6FB6", lw=1.5)
            if model == "threshold":
                boot = bootstrap.loc[
                    (bootstrap["outcome"] == outcome) & (bootstrap["status"] == "ok"), "threshold"
                ].dropna()
                if len(boot):
                    lower, median, upper = np.quantile(boot, [0.025, 0.5, 0.975])
                    axis.axvspan(lower, upper, color="#D17A3F", alpha=0.16)
                    axis.axvline(median, color="#D17A3F", lw=1.0)
            axis.set(xlabel="Local opinion variance", ylabel=outcome.replace("_", " "))
        fig.tight_layout()
        _save_figure(fig, output_dir, stem)


def _panel_description(
    panel: pd.DataFrame,
    network: pd.DataFrame,
    old_panel: pd.DataFrame,
    event_count: int,
    output_dir: Path,
) -> None:
    summary = panel["var_local"].describe(percentiles=[0.1, 0.5, 0.9]).to_dict()
    old_summary = old_panel["var_local"].describe(percentiles=[0.1, 0.5, 0.9]).to_dict()
    low_edge_months = network.loc[network["n_edges"] < 200, ["month", "n_edges"]]
    lines = [
        "# Fixed-universe panel description",
        "",
        f"- Fixed universe: 4,499 published Reddit 2016 nodes",
        f"- Retained raw events: {event_count}",
        f"- Main panel rows: {len(panel)}",
        f"- v1 panel rows: {len(old_panel)}",
        f"- Gate >=300: {'PASS' if len(panel) >= 300 else 'FAIL'}",
        f"- Mean missing rate: {panel['opinion_missing_rate'].mean():.6f}" if len(panel) else "- Mean missing rate: NA",
        "",
        "## Side-by-side var_local distribution",
        "",
        "| statistic | fixed-universe | v1 |",
        "| --- | ---: | ---: |",
    ]
    for statistic in ("count", "mean", "std", "min", "10%", "50%", "90%", "max"):
        lines.append(
            f"| {statistic} | {summary.get(statistic, np.nan):.8g} | {old_summary.get(statistic, np.nan):.8g} |"
        )
    lines.extend(["", "## Months with fewer than 200 edges", ""])
    if low_edge_months.empty:
        lines.append("None.")
    else:
        lines.append(low_edge_months.to_markdown(index=False))
    (output_dir / "panel_description.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_results(
    output_dir: Path,
    panel: pd.DataFrame,
    regressions: pd.DataFrame,
    cv: pd.DataFrame,
    leadlag: pd.DataFrame,
    nonlinear: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> None:
    primary = regressions.loc[
        (regressions["outcome"] == "edge_dissolution")
        & (regressions["model"] == "controls_plus_variance")
    ]
    coefficient = float(primary["var_local_coefficient"].iloc[0]) if len(primary) else np.nan
    pvalue = float(primary["var_local_pvalue"].iloc[0]) if len(primary) else np.nan
    split_cv = cv.loc[(cv["outcome"] == "split") & (cv["status"] == "ok")]
    cv_means = split_cv.groupby("model")["value"].mean()
    auc_gain = float(cv_means.get("controls_plus_variance", np.nan) - cv_means.get("controls_only", np.nan))
    valid_lags = leadlag.dropna(subset=["correlation"])
    best_lag = int(valid_lags.loc[valid_lags["correlation"].idxmax(), "lag"]) if len(valid_lags) else 0
    h2_rows = nonlinear.pivot(index="outcome", columns="model", values="aic")
    nonlinear_better = bool(
        ((h2_rows.get("gam", np.inf) < h2_rows.get("linear", -np.inf))
        | (h2_rows.get("threshold", np.inf) < h2_rows.get("linear", -np.inf))).all()
    ) if len(h2_rows) else False
    bounded = True
    bootstrap_ci = {}
    for outcome in ("split", "edge_dissolution"):
        values = bootstrap.loc[
            (bootstrap["outcome"] == outcome) & (bootstrap["status"] == "ok"), "threshold"
        ].dropna()
        if len(values):
            bootstrap_ci[outcome] = [float(value) for value in np.quantile(values, [0.025, 0.975])]
        else:
            bootstrap_ci[outcome] = [np.nan, np.nan]
            bounded = False
    lines = [
        "# Temporal validation results",
        "",
        "## Prespecified conclusion table",
        "",
        "| Criterion | Pass | Evidence |",
        "| --- | --- | --- |",
        f"| H1 positive clustered-significant variance coefficient | {'Yes' if coefficient > 0 and pvalue < 0.05 else 'No'} | edge dissolution beta={coefficient:.6g}, p={pvalue:.6g} |",
        f"| H1 split AUC gain >=0.03 | {'Yes' if auc_gain >= 0.03 else 'No'} | mean gain={auc_gain:.6g} |",
        f"| H1 variance leads | {'Yes' if best_lag > 0 else 'No'} | maximum differenced cross-correlation lag={best_lag} |",
        f"| H2 nonlinear AIC improvement | {'Yes' if nonlinear_better else 'No'} | linear/GAM/threshold comparison in nonlinear_comparison.csv |",
        f"| H2 bounded bootstrap threshold CI | {'Yes' if bounded else 'No'} | {json.dumps(bootstrap_ci)} |",
        "",
        f"- Fixed-universe panel rows: {len(panel)}",
        "- Results are reported without significance filtering or branch selection.",
        "- The quantile mapping branch is included in reg_robustness.csv.",
        "",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-universe temporal validation")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_REPO_ROOT / "data" / "raw" / "reddit")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "outputs" / "temporal_validation",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--panel-only", action="store_true")
    parser.add_argument("--force-panel", action="store_true")
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--bootstrap", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workers = validated_workers(args.workers)
    np.random.seed(GLOBAL_SEED)
    random.seed(GLOBAL_SEED)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("temporal_validation")
    started = time.perf_counter()

    nodes = pd.read_csv(args.repo_root / "data" / "processed" / "reddit2016" / "nodes.csv")
    universe = set(nodes["node"].astype(str).str.lower())
    if len(universe) != 4499:
        raise RuntimeError(f"Published universe must contain 4499 unique nodes, found {len(universe)}")
    event_checkpoint = checkpoint_dir / "fixed_universe_events.pkl"
    if event_checkpoint.exists() and not args.force_panel:
        logger.info("Loading cached fixed-universe events")
        events = pd.read_pickle(event_checkpoint)
    else:
        inputs = [
            args.raw_dir / "soc-redditHyperlinks-body.tsv",
            args.raw_dir / "soc-redditHyperlinks-title.tsv",
        ]
        logger.info("Reading raw body/title events with chunksize=%s", args.chunksize)
        events = read_fixed_universe_events(
            inputs,
            universe=universe,
            start=pd.Timestamp("2014-01-01"),
            end=pd.Timestamp("2017-05-01"),
            chunksize=args.chunksize,
        )
        events.to_pickle(event_checkpoint)
    logger.info("Fixed-universe raw events=%s", len(events))

    panel_paths = [output_dir / "panel.csv", output_dir / "network_series.csv", checkpoint_dir / "panel_nodes.pkl"]
    if all(path.exists() for path in panel_paths) and not args.force_panel:
        panel = pd.read_csv(panel_paths[0])
        network = pd.read_csv(panel_paths[1])
        node_panel = pd.read_pickle(panel_paths[2])
    else:
        logger.info("Building fixed-universe monthly panel")
        panel, network, node_panel = build_fixed_universe_panel(
            events,
            periods=MAIN_MONTHS,
            universe=universe,
            rolling_window=3,
            mapping="linear",
            community_method="leiden",
            jaccard_threshold=0.3,
            min_members=10,
            min_observed=5,
            seed=GLOBAL_SEED,
        )
        panel.to_csv(panel_paths[0], index=False)
        network.to_csv(panel_paths[1], index=False)
        node_panel.to_pickle(panel_paths[2])
    old_panel_path = args.repo_root / "outputs" / "temporal_panel_initial" / "panel.csv"
    old_panel = pd.read_csv(old_panel_path) if old_panel_path.exists() else pd.DataFrame(columns=["var_local"])
    _panel_description(panel, network, old_panel, len(events), output_dir)
    logger.info("Panel rows=%s gate=%s", len(panel), "PASS" if len(panel) >= 300 else "FAIL")

    run_config = {
        "global_seed": GLOBAL_SEED,
        "python": sys.version,
        "workers": workers,
        "universe_nodes": len(universe),
        "event_count": len(events),
        "panel_rows": len(panel),
        "panel_gate_pass": len(panel) >= 300,
        "permutations": args.permutations,
        "bootstrap": args.bootstrap,
        "raw_inputs": [str(args.raw_dir / "soc-redditHyperlinks-body.tsv"), str(args.raw_dir / "soc-redditHyperlinks-title.tsv")],
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    if args.panel_only:
        logger.info("Panel-only stage complete")
        return
    if len(panel) < 300:
        logger.warning("Panel gate failed; Phase 2/3 not run")
        return

    logger.info("Running main regressions, CV, lead-lag, Granger, and nonlinear analyses")
    regressions = fit_panel_regressions(panel, include_community_fe=True)
    cv = time_blocked_cv(panel)
    leadlag = leadlag_table(network)
    granger = granger_table(network)
    binned = binned_risk_table(panel)
    nonlinear, curves = nonlinear_comparison(panel)
    bootstrap = pd.concat(
        [
            bootstrap_thresholds(
                panel,
                outcome,
                n_bootstrap=args.bootstrap,
                seed=GLOBAL_SEED + index * args.bootstrap,
                workers=workers,
            )
            for index, outcome in enumerate(("split", "edge_dissolution"))
        ],
        ignore_index=True,
    )
    regressions.to_csv(output_dir / "reg_main.csv", index=False)
    cv.to_csv(output_dir / "cv_auc.csv", index=False)
    leadlag.to_csv(output_dir / "leadlag.csv", index=False)
    granger.to_csv(output_dir / "granger.csv", index=False)
    binned.to_csv(output_dir / "binned_risk.csv", index=False)
    nonlinear.to_csv(output_dir / "nonlinear_comparison.csv", index=False)
    curves.to_csv(output_dir / "nonlinear_curves.csv", index=False)
    bootstrap.to_csv(output_dir / "threshold_bootstrap.csv", index=False)

    logger.info("Running 2 x %s permutation nulls with %s workers", args.permutations, workers)
    permutation_summary, permutation_detail = permutation_nulls(
        panel,
        node_panel.rename(columns={"period": "period"}),
        n_iterations=args.permutations,
        workers=workers,
    )
    permutation_summary.to_csv(output_dir / "permutation_pvals.csv", index=False)
    permutation_detail.to_csv(checkpoint_dir / "permutation_detail.csv", index=False)

    logger.info("Running %s robustness branches with up to %s workers", len(robustness_configurations()), workers)
    robustness_frames: list[pd.DataFrame] = []
    robustness_metadata: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(robustness_configurations()))) as executor:
        futures = {
            executor.submit(
                _robust_worker_from_checkpoint,
                str(event_checkpoint),
                universe,
                configuration,
            ): configuration["name"]
            for configuration in robustness_configurations()
        }
        for future in as_completed(futures):
            name, frame, metadata = future.result()
            logger.info("Robustness %s status=%s rows=%s", name, metadata["status"], metadata["panel_rows"])
            robustness_metadata.append(metadata)
            if not frame.empty:
                robustness_frames.append(frame)
    robustness = pd.concat(robustness_frames, ignore_index=True) if robustness_frames else pd.DataFrame()
    robustness.to_csv(output_dir / "reg_robustness.csv", index=False)
    pd.DataFrame(robustness_metadata).to_csv(output_dir / "robustness_status.csv", index=False)

    _make_figures(output_dir, leadlag, binned, curves, bootstrap)
    _write_results(output_dir, panel, regressions, cv, leadlag, nonlinear, bootstrap)
    run_config["runtime_seconds"] = time.perf_counter() - started
    run_config["robustness_ok"] = int(sum(row["status"] == "ok" for row in robustness_metadata))
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    logger.info("Temporal validation complete in %.1f seconds", run_config["runtime_seconds"])


if __name__ == "__main__":
    main()
