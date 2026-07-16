"""Fixed-universe Reddit temporal-panel builder.

The published Reddit 2016 node list is treated as an immutable universe. Raw
body/title events provide monthly graphs and rolling-window phase1b opinions.
No top-k selection or largest-component filtering is performed here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


LEFT_SEEDS = {
    "politics", "democrats", "hillaryclinton", "sandersforpresident",
    "liberal", "progressive", "bluepolitics", "politicaldiscussion",
}
RIGHT_SEEDS = {
    "the_donald", "republican", "conservative", "trump",
    "asktrumpsupporters", "libertarian", "metacanada",
}
SOURCE_COLUMNS = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "TIMESTAMP", "LINK_SENTIMENT"]


@dataclass
class PanelState:
    period: pd.Period
    graph: nx.Graph
    communities: dict[int, set[str]]
    node_to_community: dict[str, int]
    opinions: dict[str, float]
    modularity: float
    track_ids: dict[int, int] = field(default_factory=dict)
    track_ages: dict[int, int] = field(default_factory=dict)


def filter_events_to_universe(events: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    """Keep events only when both endpoints belong to the published universe."""
    frame = events.copy()
    frame["SOURCE_SUBREDDIT"] = frame["SOURCE_SUBREDDIT"].astype(str).str.lower()
    frame["TARGET_SUBREDDIT"] = frame["TARGET_SUBREDDIT"].astype(str).str.lower()
    keep = frame["SOURCE_SUBREDDIT"].isin(universe) & frame["TARGET_SUBREDDIT"].isin(universe)
    return frame.loc[keep].copy()


def read_fixed_universe_events(
    paths: Iterable[Path],
    universe: set[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Read raw body/title TSVs once and retain all fixed-universe events."""
    parts: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required Reddit input is missing: {path}")
        for chunk in pd.read_csv(
            path,
            sep="\t",
            usecols=SOURCE_COLUMNS,
            chunksize=chunksize,
            low_memory=False,
        ):
            timestamps = pd.to_datetime(chunk["TIMESTAMP"], errors="coerce")
            selected = (timestamps >= start) & (timestamps < end)
            if not selected.any():
                continue
            frame = chunk.loc[
                selected,
                ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "LINK_SENTIMENT"],
            ].copy()
            frame["timestamp"] = timestamps.loc[selected].to_numpy()
            frame = filter_events_to_universe(frame, universe)
            if frame.empty:
                continue
            frame["LINK_SENTIMENT"] = (
                pd.to_numeric(frame["LINK_SENTIMENT"], errors="coerce").fillna(0).astype(int)
            )
            frame["period"] = frame["timestamp"].dt.to_period("M")
            parts.append(frame)
    if not parts:
        return pd.DataFrame(
            columns=["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "LINK_SENTIMENT", "timestamp", "period"]
        )
    return pd.concat(parts, ignore_index=True)


def aggregate_directed_events(events: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    """Aggregate directed events for the phase1b hostility calculation."""
    frame = filter_events_to_universe(events, universe)
    if frame.empty:
        return pd.DataFrame(columns=["source", "target", "weight", "neg_cnt"])
    frame["LINK_SENTIMENT"] = pd.to_numeric(
        frame["LINK_SENTIMENT"], errors="coerce"
    ).fillna(0)
    grouped = (
        frame.groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"], sort=True)
        .agg(
            weight=("LINK_SENTIMENT", "size"),
            neg_cnt=("LINK_SENTIMENT", lambda values: int((values < 0).sum())),
        )
        .reset_index()
        .rename(columns={"SOURCE_SUBREDDIT": "source", "TARGET_SUBREDDIT": "target"})
    )
    return grouped.loc[grouped["source"] != grouped["target"]].reset_index(drop=True)


def aggregate_fixed_universe_events(events: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    """Aggregate an undirected graph, merging reverse links and dropping loops."""
    directed = aggregate_directed_events(events, universe)
    if directed.empty:
        return directed
    source = directed["source"].astype(str)
    target = directed["target"].astype(str)
    reverse = source > target
    left = source.where(~reverse, target)
    right = target.where(~reverse, source)
    undirected = directed.assign(source=left, target=right)
    return (
        undirected.groupby(["source", "target"], sort=True, as_index=False)[["weight", "neg_cnt"]]
        .sum()
        .astype({"weight": int, "neg_cnt": int})
    )


def graph_from_edges(edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    for row in edges.itertuples(index=False):
        graph.add_edge(
            str(row.source),
            str(row.target),
            weight=int(row.weight),
            neg_cnt=int(row.neg_cnt),
        )
    return graph


def _weighted_propagation(graph: nx.Graph, alpha: float, max_iter: int, tol: float) -> dict[str, float]:
    nodes = sorted(str(node) for node in graph.nodes())
    if not nodes:
        return {}
    positions = {node: index for index, node in enumerate(nodes)}
    labels = np.zeros(len(nodes), dtype=float)
    is_seed = np.zeros(len(nodes), dtype=bool)
    for node in LEFT_SEEDS & set(nodes):
        labels[positions[node]] = -1.0
        is_seed[positions[node]] = True
    for node in RIGHT_SEEDS & set(nodes):
        labels[positions[node]] = 1.0
        is_seed[positions[node]] = True
    if not is_seed.any():
        return {node: 0.0 for node in nodes}

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for node in nodes:
        neighbors = list(graph.neighbors(node))
        total = float(sum(graph[node][neighbor].get("weight", 1.0) for neighbor in neighbors))
        if total <= 0:
            continue
        for neighbor in neighbors:
            rows.append(positions[node])
            columns.append(positions[str(neighbor)])
            values.append(float(graph[node][neighbor].get("weight", 1.0)) / total)
    transition = csr_matrix((values, (rows, columns)), shape=(len(nodes), len(nodes)))
    scores = labels.copy()
    for _ in range(max_iter):
        updated = alpha * transition.dot(scores)
        updated[is_seed] = labels[is_seed]
        difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if difference < tol:
            break
    minimum = float(scores.min())
    maximum = float(scores.max())
    if maximum > minimum:
        scores = 2.0 * (scores - minimum) / (maximum - minimum) - 1.0
    else:
        scores = np.zeros_like(scores)
    return {node: float(scores[index]) for index, node in enumerate(nodes)}


def _hostility_scores(edges: pd.DataFrame, nodes: Sequence[str]) -> dict[str, float]:
    if edges.empty:
        return {node: 0.0 for node in nodes}
    hostile = edges.loc[edges["neg_cnt"] > 0].copy()
    if hostile.empty:
        return {node: 0.0 for node in nodes}

    outgoing_left = hostile.loc[hostile["target"].isin(LEFT_SEEDS)].groupby("source")["neg_cnt"].sum()
    outgoing_right = hostile.loc[hostile["target"].isin(RIGHT_SEEDS)].groupby("source")["neg_cnt"].sum()
    incoming_left = hostile.loc[hostile["source"].isin(LEFT_SEEDS)].groupby("target")["neg_cnt"].sum()
    incoming_right = hostile.loc[hostile["source"].isin(RIGHT_SEEDS)].groupby("target")["neg_cnt"].sum()

    result: dict[str, float] = {}
    for node in nodes:
        left_signal = float(outgoing_right.get(node, 0.0) + incoming_right.get(node, 0.0))
        right_signal = float(outgoing_left.get(node, 0.0) + incoming_left.get(node, 0.0))
        total = left_signal + right_signal
        result[node] = (right_signal - left_signal) / total if total > 0 else 0.0
    return result


def phase1b_window_opinions(
    directed_edges: pd.DataFrame,
    universe: set[str],
    mapping: str = "linear",
    alpha: float = 0.85,
    weight_propagated: float = 0.7,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Run the phase1b propagation + hostility composite on one rolling window."""
    if mapping not in {"linear", "quantile"}:
        raise ValueError("mapping must be 'linear' or 'quantile'")
    edges = directed_edges.copy()
    required = {"source", "target", "weight", "neg_cnt"}
    if not required.issubset(edges.columns):
        raise ValueError(f"directed_edges must contain {sorted(required)}")
    edges = edges.loc[edges["source"].isin(universe) & edges["target"].isin(universe)].copy()
    source = edges["source"].astype(str)
    target = edges["target"].astype(str)
    reverse = source > target
    graph = graph_from_edges(
        edges.assign(
            source=source.where(~reverse, target),
            target=target.where(~reverse, source),
        )
        .groupby(["source", "target"], as_index=False, sort=True)[["weight", "neg_cnt"]]
        .sum()
    )
    active_nodes = sorted(str(node) for node in graph.nodes())
    propagated = _weighted_propagation(graph, alpha=alpha, max_iter=max_iter, tol=tol)
    hostility = _hostility_scores(edges, active_nodes)
    combined = pd.Series(
        {
            node: weight_propagated * propagated.get(node, 0.0)
            + (1.0 - weight_propagated) * hostility.get(node, 0.0)
            for node in active_nodes
        },
        dtype=float,
    )
    if mapping == "linear":
        mapped = (combined + 1.0) / 2.0
    elif len(combined) <= 1:
        mapped = pd.Series(0.5, index=combined.index, dtype=float)
    else:
        mapped = (combined.rank(method="average") - 1.0) / (len(combined) - 1.0)
    return {str(node): float(value) for node, value in mapped.items()}


def _communities(
    graph: nx.Graph,
    method: str,
    resolution: float,
    seed: int,
) -> tuple[dict[int, set[str]], dict[str, int], float]:
    nodes = sorted(str(node) for node in graph.nodes())
    if not nodes:
        return {}, {}, np.nan
    if graph.number_of_edges() == 0:
        groups = [{node} for node in nodes]
        modularity = 0.0
    elif method == "louvain":
        groups = [set(group) for group in nx.community.louvain_communities(
            graph, weight="weight", resolution=resolution, seed=seed
        )]
        modularity = float(nx.community.modularity(graph, groups, weight="weight", resolution=resolution))
    elif method == "leiden":
        positions = {node: index for index, node in enumerate(nodes)}
        edge_list = [(positions[str(source)], positions[str(target)]) for source, target in graph.edges()]
        weights = [float(graph[source][target].get("weight", 1.0)) for source, target in graph.edges()]
        ig.set_random_number_generator(random.Random(seed))
        igraph = ig.Graph(n=len(nodes), edges=edge_list, directed=False)
        igraph.es["weight"] = weights
        partition = igraph.community_leiden(
            objective_function="modularity",
            weights="weight",
            resolution=resolution,
            n_iterations=-1,
        )
        groups_by_label: dict[int, set[str]] = {}
        for node, label in zip(nodes, partition.membership):
            groups_by_label.setdefault(int(label), set()).add(node)
        groups = list(groups_by_label.values())
        modularity = float(igraph.modularity(partition.membership, weights="weight"))
    else:
        raise ValueError("community_method must be 'leiden' or 'louvain'")

    groups = sorted((set(group) for group in groups), key=lambda group: min(group))
    communities = {index: group for index, group in enumerate(groups)}
    node_to_community = {node: index for index, group in communities.items() for node in group}
    return communities, node_to_community, modularity


def _greedy_matches(
    previous: dict[int, set[str]], current: dict[int, set[str]], threshold: float
) -> dict[int, int]:
    candidates: list[tuple[float, int, int]] = []
    for previous_id, previous_nodes in previous.items():
        for current_id, current_nodes in current.items():
            union = previous_nodes | current_nodes
            score = len(previous_nodes & current_nodes) / len(union) if union else 0.0
            if score >= threshold:
                candidates.append((score, previous_id, current_id))
    matches: dict[int, int] = {}
    used_previous: set[int] = set()
    used_current: set[int] = set()
    for _, previous_id, current_id in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if previous_id not in used_previous and current_id not in used_current:
            matches[previous_id] = current_id
            used_previous.add(previous_id)
            used_current.add(current_id)
    return matches


def _assign_tracks(states: dict[pd.Period, PanelState], periods: Sequence[pd.Period], threshold: float) -> None:
    next_track = 0
    previous: PanelState | None = None
    for period in periods:
        state = states[period]
        if previous is None:
            for local_id in sorted(state.communities):
                state.track_ids[local_id] = next_track
                state.track_ages[local_id] = 1
                next_track += 1
        else:
            matches = _greedy_matches(previous.communities, state.communities, threshold)
            matched_current = set(matches.values())
            for previous_id, current_id in matches.items():
                state.track_ids[current_id] = previous.track_ids[previous_id]
                state.track_ages[current_id] = previous.track_ages[previous_id] + 1
            for local_id in sorted(state.communities):
                if local_id not in matched_current:
                    state.track_ids[local_id] = next_track
                    state.track_ages[local_id] = 1
                    next_track += 1
        previous = state


def _edge_summary(graph: nx.Graph, members: set[str]) -> tuple[float, float, float, float]:
    subgraph = graph.subgraph(members)
    internal = list(subgraph.edges(data=True))
    total_weight = float(sum(data.get("weight", 1.0) for _, _, data in internal))
    negative_weight = float(sum(data.get("neg_cnt", 0.0) for _, _, data in internal))
    mean_degree = 2.0 * len(internal) / len(members) if members else np.nan
    cross_edges = sum(1 for source, target in graph.edges() if (source in members) != (target in members))
    denominator = cross_edges + len(internal)
    return total_weight, negative_weight, mean_degree, float(cross_edges / denominator) if denominator else np.nan


def _edge_disagreement(graph: nx.Graph, members: set[str], opinions: dict[str, float]) -> float:
    values = [
        abs(opinions[source] - opinions[target])
        for source, target in graph.subgraph(members).edges()
        if source in opinions and target in opinions
    ]
    return float(np.mean(values)) if values else np.nan


def _outcomes(current: PanelState, following: PanelState, members: set[str]) -> dict[str, float | int]:
    current_edges = list(current.graph.subgraph(members).edges())
    active_members = members & set(following.graph.nodes())
    eligible = [
        (source, target) for source, target in current_edges
        if source in active_members and target in active_members
    ]
    dissolution = (
        float(np.mean([not following.graph.has_edge(source, target) for source, target in eligible]))
        if eligible else np.nan
    )
    current_weight = sum(current.graph[source][target].get("weight", 1.0) for source, target in current_edges)
    next_weight = sum(
        data.get("weight", 1.0)
        for _, _, data in following.graph.subgraph(active_members).edges(data=True)
    )
    next_groups = pd.Series(
        [following.node_to_community[node] for node in active_members if node in following.node_to_community],
        dtype=int,
    ).value_counts()
    second_share = float(next_groups.iloc[1] / len(active_members)) if len(next_groups) >= 2 and active_members else 0.0
    _, _, _, current_cross = _edge_summary(current.graph, members)
    _, _, _, next_cross = _edge_summary(following.graph, active_members)
    return {
        "edge_dissolution": dissolution,
        "n_eligible_dissolution_edges": int(len(eligible)),
        "interaction_decay": float(np.log(next_weight + 1.0) - np.log(current_weight + 1.0)),
        "split": int(len(next_groups) >= 2 and second_share >= 0.25),
        "split_active_members": int(len(active_members)),
        "split_second_share": second_share,
        "cross_frac_change": float(next_cross - current_cross)
        if pd.notna(current_cross) and pd.notna(next_cross) else np.nan,
    }


def _network_rows(states: dict[pd.Period, PanelState], periods: Sequence[pd.Period]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for index, period in enumerate(periods):
        state = states[period]
        weighted_variance = 0.0
        observed_total = 0
        for members in state.communities.values():
            observed = [state.opinions[node] for node in members if node in state.opinions]
            if len(observed) >= 2:
                weighted_variance += len(observed) * float(np.var(observed))
                observed_total += len(observed)
        cross_edges = sum(
            int(state.node_to_community.get(source) != state.node_to_community.get(target))
            for source, target in state.graph.edges()
        )
        following = states[periods[index + 1]] if index + 1 < len(periods) else None
        if following is not None:
            active = set(following.graph.nodes())
            eligible = [(u, v) for u, v in state.graph.edges() if u in active and v in active]
            dissolution = float(np.mean([not following.graph.has_edge(u, v) for u, v in eligible])) if eligible else np.nan
        else:
            dissolution = np.nan
        rows.append(
            {
                "month": str(period),
                "n_nodes": int(state.graph.number_of_nodes()),
                "n_edges": int(state.graph.number_of_edges()),
                "n_communities": int(len(state.communities)),
                "network_weighted_mean_local_variance": weighted_variance / observed_total if observed_total else np.nan,
                "network_modularity": state.modularity,
                "network_cross_community_edge_fraction": cross_edges / state.graph.number_of_edges()
                if state.graph.number_of_edges() else np.nan,
                "monthly_total_edge_dissolution": dissolution,
            }
        )
    return pd.DataFrame(rows)


def build_fixed_universe_panel(
    events: pd.DataFrame,
    periods: Sequence[pd.Period],
    universe: set[str],
    rolling_window: int = 3,
    mapping: str = "linear",
    community_method: str = "leiden",
    jaccard_threshold: float = 0.3,
    min_members: int = 10,
    min_observed: int = 5,
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the community panel, network series, and node-level audit table."""
    period_values = [pd.Period(period) for period in periods]
    frame = filter_events_to_universe(events, universe)
    if "period" not in frame.columns:
        raise ValueError("events must contain a Period-valued 'period' column")
    frame["period"] = pd.PeriodIndex(frame["period"], freq=period_values[0].freq)

    states: dict[pd.Period, PanelState] = {}
    for index, period in enumerate(period_values):
        monthly_events = frame.loc[frame["period"] == period]
        monthly_edges = aggregate_fixed_universe_events(monthly_events, universe)
        graph = graph_from_edges(monthly_edges)
        start_index = max(0, index - rolling_window + 1)
        window_events = frame.loc[frame["period"].isin(period_values[start_index : index + 1])]
        window_edges = aggregate_directed_events(window_events, universe)
        opinions = phase1b_window_opinions(window_edges, universe=universe, mapping=mapping)
        communities, node_to_community, modularity = _communities(
            graph, method=community_method, resolution=resolution, seed=seed
        )
        states[period] = PanelState(
            period=period,
            graph=graph,
            communities=communities,
            node_to_community=node_to_community,
            opinions=opinions,
            modularity=modularity,
        )
    _assign_tracks(states, period_values, jaccard_threshold)

    node_rows: list[dict[str, float | int | str]] = []
    for period in period_values:
        state = states[period]
        for node in sorted(state.graph.nodes()):
            local_id = state.node_to_community[node]
            node_rows.append(
                {
                    "period": str(period),
                    "node": node,
                    "community_local_id": local_id,
                    "community_id": state.track_ids[local_id],
                    "opinion": state.opinions.get(node, np.nan),
                }
            )

    panel_rows: list[dict[str, float | int | str]] = []
    latest_activity: dict[int, float] = {}
    for index, period in enumerate(period_values[:-1]):
        state = states[period]
        following = states[period_values[index + 1]]
        for local_id, members in state.communities.items():
            observed = [state.opinions[node] for node in members if node in state.opinions]
            total_activity, negative_activity, mean_degree, cross_fraction = _edge_summary(state.graph, members)
            track_id = state.track_ids[local_id]
            prior_activity = latest_activity.get(track_id)
            latest_activity[track_id] = total_activity
            if len(members) < min_members or len(observed) < min_observed:
                continue
            panel_rows.append(
                {
                    "month": str(period),
                    "community_id": track_id,
                    "community_local_id": local_id,
                    "community_age": state.track_ages[local_id],
                    "community_size": int(len(members)),
                    "n_observed_opinions": int(len(observed)),
                    "opinion_missing_rate": float(1.0 - len(observed) / len(members)),
                    "var_local": float(np.var(observed)),
                    "edge_disagree": _edge_disagreement(state.graph, members, state.opinions),
                    "log_community_size": float(np.log(len(members))),
                    "mean_internal_degree": mean_degree,
                    "community_activity": total_activity,
                    "log_community_activity": float(np.log(total_activity + 1.0)),
                    "activity_log_change": float(np.log((total_activity + 1.0) / (prior_activity + 1.0))
                    ) if prior_activity is not None else np.nan,
                    "mean_extremity": float(np.mean(np.abs(np.asarray(observed) - 0.5))),
                    "mean_hostility_ratio": negative_activity / total_activity if total_activity else np.nan,
                    "cross_community_edge_fraction": cross_fraction,
                    **_outcomes(state, following, members),
                }
            )
    return pd.DataFrame(panel_rows), _network_rows(states, period_values), pd.DataFrame(node_rows)


def build_panel_variant(
    events: pd.DataFrame,
    periods: Sequence[pd.Period],
    universe: set[str],
    **kwargs: object,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Named wrapper used by the robustness runner."""
    return build_fixed_universe_panel(events, periods, universe, **kwargs)
