"""Build the prespecified Reddit community-month panel.

This script performs panel construction only: it writes the monthly panel and a
descriptive gate report.  It intentionally does not run statistical tests;
those begin only if the panel contains at least 300 valid community-month rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd


GLOBAL_SEED = 42
POLITICAL_PATTERN = r"polit|election|trump|donald|hillary|clinton|sanders|bernie|conserv|liber|democrat|republic|debate"
LEFT_SEEDS = {
    "politics", "democrats", "hillaryclinton", "sandersforpresident",
    "liberal", "progressive", "bluepolitics", "politicaldiscussion",
}
RIGHT_SEEDS = {
    "the_donald", "republican", "conservative", "trump",
    "asktrumpsupporters", "libertarian", "metacanada",
}
SOURCE_COLUMNS = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "TIMESTAMP", "LINK_SENTIMENT"]
EVENT_COLUMNS = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "LINK_SENTIMENT", "month"]


@dataclass
class MonthState:
    month: pd.Period
    graph: nx.Graph
    communities: dict[int, set[str]]
    node_to_community: dict[str, int]
    opinions: dict[str, float]
    modularity: float
    track_ids: dict[int, int] = field(default_factory=dict)
    track_ages: dict[int, int] = field(default_factory=dict)


def filter_political_events(events: pd.DataFrame) -> pd.DataFrame:
    """Keep only links whose source *and* target match the fixed political regex."""
    result = events.copy()
    for column in ("SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"):
        result[column] = result[column].astype(str).str.lower()
    source_match = result["SOURCE_SUBREDDIT"].str.contains(POLITICAL_PATTERN, regex=True, na=False)
    target_match = result["TARGET_SUBREDDIT"].str.contains(POLITICAL_PATTERN, regex=True, na=False)
    return result.loc[source_match & target_match].copy()


def opinions_from_window(events: pd.DataFrame) -> dict[str, float]:
    """Map rolling-window outbound seed-link counts to x=(xi+1)/2.

    Nodes with no outbound link to any seed do not appear in the output and
    therefore remain missing for variance and disagreement calculations.
    """
    outbound = events.loc[
        events["TARGET_SUBREDDIT"].isin(LEFT_SEEDS | RIGHT_SEEDS),
        ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"],
    ]
    if outbound.empty:
        return {}
    counts = outbound.groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"]).size().unstack(fill_value=0)
    left = counts.reindex(columns=sorted(LEFT_SEEDS), fill_value=0).sum(axis=1)
    right = counts.reindex(columns=sorted(RIGHT_SEEDS), fill_value=0).sum(axis=1)
    skew = (right - left) / (right + left + 0.01)
    return ((skew + 1.0) / 2.0).astype(float).to_dict()


def greedy_jaccard_matches(
    previous: dict[int, set[str]], current: dict[int, set[str]], threshold: float = 0.3
) -> dict[int, int]:
    """Return a one-to-one maximum-greedy Jaccard match from previous to current."""
    candidates: list[tuple[float, int, int]] = []
    for previous_id, previous_members in previous.items():
        for current_id, current_members in current.items():
            union = previous_members | current_members
            score = len(previous_members & current_members) / len(union) if union else 0.0
            if score >= threshold:
                candidates.append((score, previous_id, current_id))
    used_previous: set[int] = set()
    used_current: set[int] = set()
    matches: dict[int, int] = {}
    for _, previous_id, current_id in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if previous_id not in used_previous and current_id not in used_current:
            matches[previous_id] = current_id
            used_previous.add(previous_id)
            used_current.add(current_id)
    return matches


def _read_events(paths: Iterable[Path], start: pd.Timestamp, end: pd.Timestamp, chunksize: int) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required Reddit input is missing: {path}")
        for chunk in pd.read_csv(path, sep="\t", usecols=SOURCE_COLUMNS, chunksize=chunksize, low_memory=False):
            timestamps = pd.to_datetime(chunk["TIMESTAMP"], errors="coerce")
            in_window = (timestamps >= start) & (timestamps < end)
            if not in_window.any():
                continue
            selected = chunk.loc[in_window, ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "LINK_SENTIMENT"]].copy()
            selected["month"] = timestamps.loc[in_window].dt.to_period("M")
            selected = filter_political_events(selected)
            if not selected.empty:
                selected["LINK_SENTIMENT"] = pd.to_numeric(selected["LINK_SENTIMENT"], errors="coerce").fillna(0).astype(int)
                parts.append(selected[EVENT_COLUMNS])
    if not parts:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def _monthly_graph(events: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    if events.empty:
        return graph
    grouped = events.groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"], sort=True).agg(
        weight=("LINK_SENTIMENT", "size"),
        neg_cnt=("LINK_SENTIMENT", lambda values: int((values < 0).sum())),
    )
    for (source, target), values in grouped.iterrows():
        if source == target:
            continue
        weight = int(values["weight"])
        neg_cnt = int(values["neg_cnt"])
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += weight
            graph[source][target]["neg_cnt"] += neg_cnt
        else:
            graph.add_edge(source, target, weight=weight, neg_cnt=neg_cnt)
    return graph


def _leiden_partition(graph: nx.Graph, seed: int) -> tuple[dict[int, set[str]], dict[str, int], float]:
    if graph.number_of_nodes() == 0:
        return {}, {}, np.nan
    nodes = sorted(graph.nodes())
    index = {node: position for position, node in enumerate(nodes)}
    edges = [(index[source], index[target]) for source, target in graph.edges()]
    weights = [float(graph[source][target].get("weight", 1.0)) for source, target in graph.edges()]
    if not edges:
        communities = {position: {node} for position, node in enumerate(nodes)}
        node_to_community = {node: position for position, node in enumerate(nodes)}
        return communities, node_to_community, 0.0
    ig.set_random_number_generator(random.Random(seed))
    igraph = ig.Graph(n=len(nodes), edges=edges, directed=False)
    igraph.es["weight"] = weights
    partition = igraph.community_leiden(
        objective_function="modularity", weights="weight", resolution=1.0, n_iterations=-1
    )
    communities: dict[int, set[str]] = {}
    node_to_community: dict[str, int] = {}
    for node, membership in zip(nodes, partition.membership):
        community_id = int(membership)
        communities.setdefault(community_id, set()).add(node)
        node_to_community[node] = community_id
    return communities, node_to_community, float(igraph.modularity(partition.membership, weights="weight"))


def _states(events: pd.DataFrame, months: pd.PeriodIndex, window: int) -> dict[pd.Period, MonthState]:
    states: dict[pd.Period, MonthState] = {}
    for month_index, month in enumerate(months):
        month_events = events.loc[events["month"] == month]
        graph = _monthly_graph(month_events)
        rolling_start = max(0, month_index - window + 1)
        window_events = events.loc[events["month"].isin(months[rolling_start : month_index + 1])]
        communities, node_to_community, modularity = _leiden_partition(graph, GLOBAL_SEED)
        states[month] = MonthState(
            month=month,
            graph=graph,
            communities=communities,
            node_to_community=node_to_community,
            opinions=opinions_from_window(window_events),
            modularity=modularity,
        )
    return states


def _assign_tracks(states: dict[pd.Period, MonthState], months: pd.PeriodIndex, threshold: float) -> None:
    next_track_id = 0
    previous_state: MonthState | None = None
    for month in months:
        state = states[month]
        if previous_state is None:
            for local_id in sorted(state.communities):
                state.track_ids[local_id] = next_track_id
                state.track_ages[local_id] = 1
                next_track_id += 1
        else:
            matches = greedy_jaccard_matches(previous_state.communities, state.communities, threshold)
            matched_current = set(matches.values())
            for previous_id, current_id in matches.items():
                state.track_ids[current_id] = previous_state.track_ids[previous_id]
                state.track_ages[current_id] = previous_state.track_ages[previous_id] + 1
            for local_id in sorted(state.communities):
                if local_id not in matched_current:
                    state.track_ids[local_id] = next_track_id
                    state.track_ages[local_id] = 1
                    next_track_id += 1
        previous_state = state


def _edge_summary(graph: nx.Graph, members: set[str]) -> tuple[float, float, float, float]:
    subgraph = graph.subgraph(members)
    internal_edges = list(subgraph.edges(data=True))
    total_weight = float(sum(data.get("weight", 1.0) for _, _, data in internal_edges))
    negative_weight = float(sum(data.get("neg_cnt", 0.0) for _, _, data in internal_edges))
    internal_degree = 2.0 * len(internal_edges) / len(members) if members else np.nan
    cross_edges = sum(1 for source, target in graph.edges() if (source in members) != (target in members))
    cross_fraction = float(cross_edges / (cross_edges + len(internal_edges))) if (cross_edges + len(internal_edges)) else np.nan
    return total_weight, negative_weight, internal_degree, cross_fraction


def _edge_disagreement(graph: nx.Graph, members: set[str], opinions: dict[str, float]) -> float:
    values = [
        abs(opinions[source] - opinions[target])
        for source, target in graph.subgraph(members).edges()
        if source in opinions and target in opinions
    ]
    return float(np.mean(values)) if values else np.nan


def _outcomes(current: MonthState, following: MonthState, members: set[str]) -> dict[str, float]:
    current_internal = list(current.graph.subgraph(members).edges())
    active_members = members & set(following.graph.nodes())
    eligible_edges = [(source, target) for source, target in current_internal if source in active_members and target in active_members]
    edge_dissolution = (
        float(np.mean([not following.graph.has_edge(source, target) for source, target in eligible_edges]))
        if eligible_edges else np.nan
    )
    current_weight = sum(current.graph[source][target].get("weight", 1.0) for source, target in current_internal)
    next_weight = sum(data.get("weight", 1.0) for _, _, data in following.graph.subgraph(active_members).edges(data=True))
    next_groups = pd.Series(
        [following.node_to_community[node] for node in active_members if node in following.node_to_community]
    ).value_counts()
    second_share = float(next_groups.iloc[1] / len(active_members)) if len(next_groups) >= 2 and len(active_members) else 0.0
    split = int(len(next_groups) >= 2 and second_share >= 0.25)
    _, _, _, current_cross_fraction = _edge_summary(current.graph, members)
    _, _, _, next_cross_fraction = _edge_summary(following.graph, active_members)
    return {
        "edge_dissolution": edge_dissolution,
        "n_eligible_dissolution_edges": int(len(eligible_edges)),
        "interaction_decay": float(np.log(next_weight + 1.0) - np.log(current_weight + 1.0)),
        "split": split,
        "split_active_members": int(len(active_members)),
        "split_second_share": second_share,
        "cross_frac_change": float(next_cross_fraction - current_cross_fraction)
        if pd.notna(current_cross_fraction) and pd.notna(next_cross_fraction) else np.nan,
    }


def _network_dissolution(current: MonthState, following: MonthState) -> float:
    active = set(following.graph.nodes())
    eligible = [(source, target) for source, target in current.graph.edges() if source in active and target in active]
    return float(np.mean([not following.graph.has_edge(source, target) for source, target in eligible])) if eligible else np.nan


def _network_series(states: dict[pd.Period, MonthState], months: pd.PeriodIndex) -> pd.DataFrame:
    rows = []
    for index, month in enumerate(months):
        state = states[month]
        variance_numerator = 0.0
        observed_total = 0
        for members in state.communities.values():
            observed = [state.opinions[node] for node in members if node in state.opinions]
            if len(observed) >= 2:
                variance_numerator += len(observed) * float(np.var(observed))
                observed_total += len(observed)
        cross_count = sum(
            int(state.node_to_community.get(source) != state.node_to_community.get(target))
            for source, target in state.graph.edges()
        )
        following = states[months[index + 1]] if index + 1 < len(months) else None
        rows.append(
            {
                "month": str(month),
                "n_nodes": int(state.graph.number_of_nodes()),
                "n_edges": int(state.graph.number_of_edges()),
                "n_communities": int(len(state.communities)),
                "network_weighted_mean_local_variance": variance_numerator / observed_total if observed_total else np.nan,
                "network_modularity": state.modularity,
                "network_cross_community_edge_fraction": cross_count / state.graph.number_of_edges() if state.graph.number_of_edges() else np.nan,
                "monthly_total_edge_dissolution": _network_dissolution(state, following) if following else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_panel(events: pd.DataFrame, months: pd.PeriodIndex, rolling_window: int = 3, jaccard_threshold: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    states = _states(events, months, rolling_window)
    _assign_tracks(states, months, jaccard_threshold)
    rows: list[dict[str, object]] = []
    latest_activity: dict[int, float] = {}
    for index, month in enumerate(months[:-1]):
        state = states[month]
        following = states[months[index + 1]]
        for local_id, members in state.communities.items():
            observed = [state.opinions[node] for node in members if node in state.opinions]
            total_activity, negative_activity, mean_internal_degree, cross_fraction = _edge_summary(state.graph, members)
            track_id = state.track_ids[local_id]
            prior_activity = latest_activity.get(track_id)
            latest_activity[track_id] = total_activity
            if len(members) < 10 or len(observed) < 5:
                continue
            outcomes = _outcomes(state, following, members)
            rows.append(
                {
                    "month": str(month),
                    "community_id": track_id,
                    "community_local_id": local_id,
                    "community_age": state.track_ages[local_id],
                    "community_size": int(len(members)),
                    "n_observed_opinions": int(len(observed)),
                    "opinion_missing_rate": float(1.0 - len(observed) / len(members)),
                    "var_local": float(np.var(observed)),
                    "edge_disagree": _edge_disagreement(state.graph, members, state.opinions),
                    "log_community_size": float(np.log(len(members))),
                    "mean_internal_degree": mean_internal_degree,
                    "community_activity": total_activity,
                    "log_community_activity": float(np.log(total_activity + 1.0)),
                    "activity_log_change": float(np.log((total_activity + 1.0) / (prior_activity + 1.0))) if prior_activity is not None else np.nan,
                    "mean_extremity": float(np.mean(np.abs(np.asarray(observed) - 0.5))),
                    "mean_hostility_ratio": negative_activity / total_activity if total_activity else np.nan,
                    "cross_community_edge_fraction": cross_fraction,
                    **outcomes,
                }
            )
    return pd.DataFrame(rows), _network_series(states, months)


def _description(panel: pd.DataFrame, network: pd.DataFrame, event_count: int, output_dir: Path) -> bool:
    valid_rows = len(panel)
    adequate = valid_rows >= 300
    var_summary = panel["var_local"].describe(percentiles=[0.1, 0.5, 0.9]).to_dict() if not panel.empty else {}
    text = [
        "# Reddit temporal panel description and gate",
        "",
        "## Prespecified conclusion table",
        "",
        "| Criterion | Status | Evidence |",
        "| --- | --- | --- |",
        f"| H1: positive, clustered-significant variance coefficient | Not assessed | Panel gate failed: {valid_rows} < 300 valid rows |",
        f"| H1: incremental out-of-sample prediction | Not assessed | Panel gate failed: {valid_rows} < 300 valid rows |",
        f"| H1: variance leads in lead-lag analysis | Not assessed | Panel gate failed: {valid_rows} < 300 valid rows |",
        f"| H2: nonlinear model improves AIC/BIC | Not assessed | Panel gate failed: {valid_rows} < 300 valid rows |",
        f"| H2: bounded bootstrap threshold interval | Not assessed | Panel gate failed: {valid_rows} < 300 valid rows |",
        "",
        f"- Filtered source events (body + title, 2014-01 to 2017-04): {event_count}",
        f"- Monthly slices: {len(network)}",
        f"- Valid community-month rows: {valid_rows}",
        f"- Panel gate (>=300 rows): {'PASS' if adequate else 'FAIL'}",
        f"- Mean opinion-missing rate within retained communities: {panel['opinion_missing_rate'].mean():.3f}" if not panel.empty else "- Mean opinion-missing rate: NA",
        "",
        "## var_local distribution",
        "",
        "```json",
        json.dumps(var_summary, indent=2),
        "```",
        "",
        "## Definitions fixed for this implementation",
        "",
        "- Political links require both endpoints to match the prespecified regex; no largest connected component is taken.",
        "- Opinions use the direct rolling-window linear mapping x=(xi+1)/2 and are missing without an outbound seed link.",
        "- For t+1 outcomes, inactive nodes are excluded from the eligible edge-dissolution denominator and from the split denominator.",
        "- cross_frac_change compares the original t-community's active-member set at t+1, so split communities are not arbitrarily assigned to a single child.",
        "- Activity change is log((activity_t+1)/(activity_t)) along the greedy Jaccard-tracked community identifier.",
        "",
        "## Next action",
        "",
        "Proceed to the statistical tests." if adequate else "Stop here; the panel is too sparse for the prespecified statistical tests.",
        "",
    ]
    (output_dir / "panel_description.md").write_text("\n".join(text), encoding="utf-8")
    (output_dir / "PANEL_GATE.md").write_text("\n".join(text[:8]) + "\n", encoding="utf-8")
    (output_dir / "RESULTS.md").write_text("\n".join(text), encoding="utf-8")
    return adequate


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Build the Reddit monthly panel")
    parser.add_argument("--raw-dir", type=Path, default=repo_root / "data" / "raw" / "reddit")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "outputs" / "temporal_panel_initial")
    parser.add_argument("--chunksize", type=int, default=250_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(GLOBAL_SEED)
    random.seed(GLOBAL_SEED)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("temporal_panel")
    start = pd.Timestamp("2014-01-01")
    end = pd.Timestamp("2017-05-01")
    months = pd.period_range("2014-01", "2017-04", freq="M")
    input_paths = [args.raw_dir / "soc-redditHyperlinks-body.tsv", args.raw_dir / "soc-redditHyperlinks-title.tsv"]
    logger.info("Reading body and title inputs in chunks of %s", args.chunksize)
    events = _read_events(input_paths, start, end, args.chunksize)
    logger.info("Filtered political events: %s", len(events))
    panel, network = build_panel(events, months)
    panel.to_csv(output_dir / "panel.csv", index=False)
    network.to_csv(output_dir / "network_series.csv", index=False)
    adequate = _description(panel, network, len(events), output_dir)
    config = {
        "global_seed": GLOBAL_SEED,
        "months": [str(month) for month in months],
        "rolling_window_months": 3,
        "jaccard_threshold": 0.3,
        "leiden_resolution": 1.0,
        "panel_member_threshold": 10,
        "panel_observed_opinion_threshold": 5,
        "filtered_event_count": int(len(events)),
        "panel_rows": int(len(panel)),
        "panel_gate_pass": adequate,
        "raw_inputs": [str(path) for path in input_paths],
    }
    (output_dir / "panel_build_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    logger.info("Panel rows=%s; gate=%s", len(panel), "PASS" if adequate else "FAIL")


if __name__ == "__main__":
    main()
