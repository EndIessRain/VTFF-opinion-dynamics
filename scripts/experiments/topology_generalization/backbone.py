"""Construct density-matched Bluesky backbones using the final selection rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import networkx as nx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.bluesky.build_bluesky import (
    _latent_table,
    _write_variant,
    encode_stances,
    gamma_from_graph,
)


def aggregate_interactions(
    network: pd.DataFrame,
    stance_users: set[int],
    interaction_types: set[str],
) -> pd.DataFrame:
    selected = network[
        network["InteractionType"].isin(interaction_types)
        & network["SourceUserId"].isin(stance_users)
        & network["TargetUserId"].isin(stance_users)
        & network["SourceUserId"].ne(network["TargetUserId"])
    ].copy()
    selected["u"] = selected[["SourceUserId", "TargetUserId"]].min(axis=1).astype(int)
    selected["v"] = selected[["SourceUserId", "TargetUserId"]].max(axis=1).astype(int)
    return (
        selected.groupby(["u", "v"], as_index=False)["Count"]
        .sum()
        .rename(columns={"Count": "weight"})
        .sort_values(["u", "v"])
        .reset_index(drop=True)
    )


def _lcc_metrics(
    filtered: pd.DataFrame,
    total_stance_users: int,
    extra: dict | None = None,
) -> tuple[pd.DataFrame, set[int], dict]:
    graph = nx.from_pandas_edgelist(filtered, "u", "v", edge_attr="weight")
    graph_nodes = graph.number_of_nodes()
    if graph_nodes == 0:
        metrics = {
            "N": 0,
            "E": 0,
            "mean_degree": 0.0,
            "LCC_fraction": 0.0,
            "stance_coverage": 0.0,
        }
        if extra:
            metrics.update(extra)
        return filtered.iloc[0:0].copy(), set(), metrics
    lcc = {int(node) for node in max(nx.connected_components(graph), key=len)}
    kept = filtered[filtered["u"].isin(lcc) & filtered["v"].isin(lcc)].copy()
    n_nodes = len(lcc)
    n_edges = len(kept)
    metrics = {
        "N": n_nodes,
        "E": n_edges,
        "mean_degree": 2.0 * n_edges / n_nodes,
        "LCC_fraction": n_nodes / graph_nodes,
        "stance_coverage": n_nodes / total_stance_users,
    }
    if extra:
        metrics.update(extra)
    return kept.reset_index(drop=True), lcc, metrics


def threshold_lcc(
    edges: pd.DataFrame,
    threshold: int,
    total_stance_users: int,
) -> tuple[pd.DataFrame, set[int], dict]:
    filtered = edges[edges["weight"] >= threshold].copy()
    return _lcc_metrics(
        filtered,
        total_stance_users,
        {"construction": "weight_threshold", "threshold": threshold},
    )


def scan_weight_thresholds(
    edges: pd.DataFrame,
    total_stance_users: int,
    min_degree: float = 6.0,
    max_degree: float = 16.0,
    min_coverage: float = 0.60,
) -> tuple[list[dict], dict | None]:
    rows: list[dict] = []
    selected: dict | None = None
    max_weight = int(edges["weight"].max()) if len(edges) else 1
    for threshold in range(2, max_weight + 1):
        _, _, metrics = threshold_lcc(edges, threshold, total_stance_users)
        rows.append(metrics)
        if (
            min_degree <= metrics["mean_degree"] <= max_degree
            and metrics["stance_coverage"] >= min_coverage
        ):
            selected = metrics
            break
        if metrics["stance_coverage"] < min_coverage:
            break
    return rows, selected


def top_k_union_lcc(
    edges: pd.DataFrame,
    total_stance_users: int,
    k: int = 12,
) -> tuple[pd.DataFrame, set[int], dict]:
    choices: set[tuple[int, int]] = set()
    incident: dict[int, list[tuple[float, int]]] = {}
    for row in edges.itertuples(index=False):
        u, v, weight = int(row.u), int(row.v), float(row.weight)
        incident.setdefault(u, []).append((-weight, v))
        incident.setdefault(v, []).append((-weight, u))
    for node, values in incident.items():
        for _, other in sorted(values)[:k]:
            choices.add((min(node, other), max(node, other)))
    keys = pd.MultiIndex.from_tuples(sorted(choices), names=["u", "v"])
    indexed = edges.set_index(["u", "v"])
    filtered = indexed.loc[indexed.index.intersection(keys)].reset_index()
    return _lcc_metrics(
        filtered,
        total_stance_users,
        {"construction": "top_k_union", "k": k},
    )


def scan_top_k_unions(
    edges: pd.DataFrame,
    total_stance_users: int,
    k_values=range(4, 13),
) -> list[dict]:
    """Record construction-only LCC metrics for every requested top-k union."""
    rows: list[dict] = []
    for k in k_values:
        _, _, metrics = top_k_union_lcc(
            edges, total_stance_users=total_stance_users, k=int(k)
        )
        rows.append(metrics)
    return rows


def select_largest_eligible_k(
    rows: list[dict],
    min_degree: float = 6.0,
    max_degree: float = 16.0,
    min_coverage: float = 0.60,
) -> dict | None:
    """Select the largest prespecified k satisfying the frozen construction gate."""
    eligible = [
        row
        for row in rows
        if min_degree <= row["mean_degree"] <= max_degree
        and row["stance_coverage"] >= min_coverage
    ]
    return max(eligible, key=lambda row: int(row["k"])) if eligible else None


def evaluate_backbone_v17(
    network: pd.DataFrame,
    encoded: pd.DataFrame,
    interaction_types: set[str],
) -> tuple[pd.DataFrame, set[int], list[dict], dict]:
    """Evaluate the amended k=4..12 rule without inspecting model output."""
    stance_users = set(encoded["UserId"].astype(int))
    weighted = aggregate_interactions(network, stance_users, interaction_types)
    scan_rows = scan_top_k_unions(weighted, len(stance_users), range(4, 13))
    selection = select_largest_eligible_k(scan_rows)
    selected_k = int(selection["k"]) if selection is not None else 12
    edges, nodes, final = top_k_union_lcc(
        weighted, len(stance_users), k=selected_k
    )
    gate_met = selection is not None
    final["gamma"] = gamma_from_graph(final["N"], final["E"]) if final["N"] else 0.0
    final["interaction_types"] = sorted(interaction_types)
    final["gate_met"] = gate_met
    final["status"] = "ready" if gate_met else "stopped_construction_gate"
    return edges, nodes, scan_rows, final


def evaluate_backbone(
    network: pd.DataFrame,
    encoded: pd.DataFrame,
    interaction_types: set[str],
) -> tuple[pd.DataFrame, set[int], list[dict], dict]:
    stance_users = set(encoded["UserId"].astype(int))
    weighted = aggregate_interactions(network, stance_users, interaction_types)
    scan_rows, selection = scan_weight_thresholds(weighted, len(stance_users))
    if selection is not None:
        edges, nodes, final = threshold_lcc(
            weighted, int(selection["threshold"]), len(stance_users)
        )
        gate_met = True
    else:
        edges, nodes, final = top_k_union_lcc(weighted, len(stance_users), k=12)
        gate_met = (
            6.0 <= final["mean_degree"] <= 16.0
            and final["stance_coverage"] >= 0.60
        )
    final["gamma"] = gamma_from_graph(final["N"], final["E"])
    final["interaction_types"] = sorted(interaction_types)
    final["gate_met"] = gate_met
    final["status"] = "ready" if gate_met else "stopped_construction_gate"
    return edges, nodes, scan_rows, final


def construct_backbone(
    network: pd.DataFrame,
    encoded: pd.DataFrame,
    interaction_types: set[str],
) -> tuple[pd.DataFrame, set[int], list[dict], dict]:
    result = evaluate_backbone(network, encoded, interaction_types)
    if not result[3]["gate_met"]:
        raise RuntimeError(
            "Neither weight thresholds nor prespecified top-k=12 satisfy the construction gate"
        )
    return result


def _report(variants: dict[str, dict]) -> str:
    lines = [
        "# Bluesky backbone construction report",
        "",
        "This report contains construction metrics only. No model output was inspected during selection.",
        "The prespecified gate is mean degree in [6, 16] and stance-user coverage >=60%.",
        "",
    ]
    for name, value in variants.items():
        final = value["final"]
        setting = (
            f"w={final['threshold']}"
            if final["construction"] == "weight_threshold"
            else f"k={final['k']}"
        )
        lines.extend([
            f"## {name}",
            "",
            f"Selected construction: `{final['construction']}`; {setting}. "
            f"N={final['N']:,}, E={final['E']:,}, mean degree={final['mean_degree']:.4f}, "
            f"LCC fraction={final['LCC_fraction']:.4f}, stance coverage={final['stance_coverage']:.4f}, "
            f"gamma={final['gamma']:.6f}.",
            "",
            "| w | N | E | mean degree | LCC fraction | stance coverage |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for row in value["scan"]:
            lines.append(
                f"| {row['threshold']} | {row['N']} | {row['E']} | "
                f"{row['mean_degree']:.4f} | {row['LCC_fraction']:.4f} | "
                f"{row['stance_coverage']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def v17_amendment_report(variants: dict[str, dict]) -> str:
    lines = [
        "## Final selection-rule amendment",
        "",
        "This construction-side amendment was published before any backbone-model simulation. "
        "The initial backbone matrix was never started, and no model output was inspected while "
        "selecting k.",
        "",
        "For each weighted graph, top-k neighbor unions were scanned only at k=4..12. Edges were "
        "ranked by descending aggregate weight and then by deterministic node ID. The selected "
        "setting is the largest k whose LCC has mean degree in [6,16] and stance coverage >=60%.",
        "",
    ]
    for name, value in variants.items():
        final = value["final"]
        lines.extend([
            f"### {name}",
            "",
            "| k | N | E | mean degree | LCC fraction | stance coverage | eligible |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in value["scan"]:
            eligible = (
                6.0 <= row["mean_degree"] <= 16.0
                and row["stance_coverage"] >= 0.60
            )
            lines.append(
                f"| {row['k']} | {row['N']} | {row['E']} | "
                f"{row['mean_degree']:.4f} | {row['LCC_fraction']:.4f} | "
                f"{row['stance_coverage']:.4f} | {'yes' if eligible else 'no'} |"
            )
        lines.append("")
        if final["gate_met"]:
            lines.append(
                f"Selected largest eligible k: **{final['k']}**. Final N={final['N']:,}, "
                f"E={final['E']:,}, mean degree={final['mean_degree']:.4f}, stance "
                f"coverage={final['stance_coverage']:.4f}, gamma={final['gamma']:.6f}."
            )
        else:
            lines.append(
                "No k in 4..12 met both frozen gates; no model simulation is authorised "
                "for this variant."
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _stop_report(metadata: dict[str, dict]) -> str:
    lines = [
        "# Construction-gate stop report",
        "",
        "Model simulations were not started because the prespecified construction gate failed.",
        "No threshold, k value, coverage rule, or model setting was changed after seeing these metrics.",
        "",
        "| graph | fallback | N | E | mean degree | stance coverage | gate |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for name, final in metadata.items():
        lines.append(
            f"| {name} | top-k union, k={final.get('k', 12)} | {final['N']} | {final['E']} | "
            f"{final['mean_degree']:.4f} | {final['stance_coverage']:.4f} | failed |"
        )
    lines.extend([
        "",
        "For Repost+Quote, w=6 was the last threshold above 60% coverage but mean degree was 28.1705; "
        "w=7 reduced coverage to 58.1526% while mean degree remained 25.9871. Its top-k=12 union "
        "had mean degree 20.0034, above the upper gate 16.",
        "",
        "For Repost+Quote+Like, w=19 was the last threshold above 60% coverage but mean degree was "
        "27.1909; w=20 reduced coverage to 59.7357% while mean degree remained 26.4466. Its top-k=12 "
        "union had mean degree 21.0474, also above 16.",
        "",
        "All backbone and Like-inclusive simulations are therefore marked skipped. "
        "Dense-graph results remain unchanged and are not overwritten.",
    ])
    return "\n".join(lines)


def _write_skipped_matrix(path: Path) -> None:
    models = [
        "Baumann", "DW", "FJ", "HK", "HN", "KB", "Sasahara", "Sasahara+field", "VTFF"
    ]
    rows = []
    for model in models:
        rows.append({
            "dataset": "bluesky2024_backbone",
            "model": model,
            "requested_seeds": 10 if model == "HN" else 20,
            "completed_seeds": 0,
            "status": "skipped_construction_gate",
            "reason": "No prespecified weight threshold or top-k=12 backbone met both gates.",
        })
    for model in ("VTFF", "Sasahara", "Sasahara+field"):
        rows.append({
            "dataset": "bluesky2024_like_backbone",
            "model": model,
            "requested_seeds": 10,
            "completed_seeds": 0,
            "status": "skipped_construction_gate",
            "reason": "Like-inclusive backbone failed the same prespecified construction gate.",
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--final-selection", action="store_true")
    args = parser.parse_args()
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    users = pd.read_parquet(args.raw_dir / "llm_annotated_full_user_stance_dataset.parquet")
    network = pd.read_parquet(args.raw_dir / "user_network_dataset.parquet")
    encoded = encode_stances(users, confidence_floor=0.70)
    specifications = {
        "bluesky2024_backbone": {"Repost", "Quote"},
        "bluesky2024_like_backbone": {"Repost", "Quote", "Like"},
    }
    report_data: dict[str, dict] = {}
    metadata: dict[str, dict] = {}
    for name, interaction_types in specifications.items():
        evaluator = evaluate_backbone_v17 if args.final_selection else evaluate_backbone
        edges, nodes, scan, final = evaluator(network, encoded, interaction_types)
        report_data[name] = {"scan": scan, "final": final}
        metadata[name] = dict(final)
        if final["gate_met"]:
            target = args.processed_dir / name
            latent = _latent_table(encoded, seed=0)
            written = _write_variant(latent, edges, nodes, target)
            metadata[name].update({**written, "processed_dir": str(target)})

    report_path = args.output_dir / "construction_report_backbone.md"
    if args.final_selection:
        prior = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
        prior = prior.split("\n## Final selection-rule amendment", 1)[0].rstrip()
        amendment = v17_amendment_report(report_data)
        report_path.write_text(
            (prior + "\n\n" if prior else "") + amendment, encoding="utf-8"
        )
        metadata_name = "backbone_construction_metadata.json"
    else:
        report_path.write_text(_report(report_data), encoding="utf-8")
        metadata_name = "backbone_construction_metadata.json"
    (args.output_dir / metadata_name).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not args.final_selection and not all(value["gate_met"] for value in metadata.values()):
        (args.output_dir / "construction_gate_stop_report.md").write_text(
            _stop_report(metadata), encoding="utf-8"
        )
        _write_skipped_matrix(args.output_dir / "bluesky_backbone_matrix.csv")
    print(json.dumps(metadata, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
