"""Aggregate the fixed published Reddit-2016 node universe for calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


SOURCE_COLUMNS = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "TIMESTAMP", "LINK_SENTIMENT"]


def set_jaccard(left: set[str] | set[tuple[str, str]], right: set[str] | set[tuple[str, str]]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def aggregate_undirected_events(events: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    data = events.copy()
    data["SOURCE_SUBREDDIT"] = data["SOURCE_SUBREDDIT"].astype(str).str.lower()
    data["TARGET_SUBREDDIT"] = data["TARGET_SUBREDDIT"].astype(str).str.lower()
    data = data.loc[
        data["SOURCE_SUBREDDIT"].isin(universe)
        & data["TARGET_SUBREDDIT"].isin(universe)
        & data["SOURCE_SUBREDDIT"].ne(data["TARGET_SUBREDDIT"])
    ].copy()
    if data.empty:
        return pd.DataFrame(columns=["source", "target", "weight", "neg_cnt"])
    data[["source", "target"]] = pd.DataFrame(
        data.apply(lambda row: sorted((row["SOURCE_SUBREDDIT"], row["TARGET_SUBREDDIT"])), axis=1).tolist(),
        index=data.index,
    )
    data["LINK_SENTIMENT"] = pd.to_numeric(data["LINK_SENTIMENT"], errors="coerce").fillna(0)
    return (
        data.groupby(["source", "target"], as_index=False)
        .agg(weight=("LINK_SENTIMENT", "size"), neg_cnt=("LINK_SENTIMENT", lambda values: int((values < 0).sum())))
        .sort_values(["source", "target"], ignore_index=True)
    )


def read_universe_events(paths: Iterable[Path], start: pd.Timestamp, end: pd.Timestamp, universe: set[str], chunksize: int) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing raw Reddit input: {path}")
        for chunk in pd.read_csv(path, sep="\t", usecols=SOURCE_COLUMNS, chunksize=chunksize, low_memory=False):
            timestamps = pd.to_datetime(chunk["TIMESTAMP"], errors="coerce")
            chunk = chunk.loc[(timestamps >= start) & (timestamps < end)].copy()
            if chunk.empty:
                continue
            chunk["SOURCE_SUBREDDIT"] = chunk["SOURCE_SUBREDDIT"].astype(str).str.lower()
            chunk["TARGET_SUBREDDIT"] = chunk["TARGET_SUBREDDIT"].astype(str).str.lower()
            chunk = chunk.loc[chunk["SOURCE_SUBREDDIT"].isin(universe) & chunk["TARGET_SUBREDDIT"].isin(universe)]
            if not chunk.empty:
                frames.append(chunk)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SOURCE_COLUMNS)


def edge_set(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {tuple(sorted((str(row.source), str(row.target)))) for row in frame[["source", "target"]].itertuples(index=False)}


def write_report(output_dir: Path, summary: dict, node_only_generated: list[str], node_only_published: list[str], edge_only_generated: list[tuple[str, str]], edge_only_published: list[tuple[str, str]]) -> None:
    passed = summary["node_jaccard"] >= 0.98 and summary["edge_jaccard"] >= 0.98
    lines = [
        "# Fixed-universe calibration report", "",
        f"- Node Jaccard: {summary['node_jaccard']:.6f}",
        f"- Edge Jaccard: {summary['edge_jaccard']:.6f}",
        f"- Result: {'PASS' if passed else 'FAIL'} (both must be >= 0.98)",
        f"- Generated nodes/edges: {summary['generated_nodes']} / {summary['generated_edges']}",
        f"- Published nodes/edges: {summary['published_nodes']} / {summary['published_edges']}", "",
        "## Up to 20 mismatches per side", "",
        f"- Nodes generated only: {node_only_generated[:20]}",
        f"- Nodes published only: {node_only_published[:20]}",
        f"- Edges generated only: {edge_only_generated[:20]}",
        f"- Edges published only: {edge_only_published[:20]}", "",
    ]
    (output_dir / "calibration_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Calibrate fixed-universe Reddit aggregation")
    parser.add_argument("--raw-dir", type=Path, default=repo_root / "data" / "raw" / "reddit")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--output-dir", type=Path, default=repo_root / "outputs" / "temporal_validation_calibration")
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args(); output_dir = args.output_dir.resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    published_dir = args.repo_root / "data" / "processed" / "reddit2016"
    published_nodes = pd.read_csv(published_dir / "nodes.csv")
    published_edges = pd.read_csv(published_dir / "edges.csv")
    universe = set(published_nodes["node"].astype(str).str.lower())
    events = read_universe_events([args.raw_dir / "soc-redditHyperlinks-body.tsv", args.raw_dir / "soc-redditHyperlinks-title.tsv"], pd.Timestamp("2016-08-01"), pd.Timestamp("2016-12-01"), universe, args.chunksize)
    generated = aggregate_undirected_events(events, universe)
    generated_nodes = set(generated["source"]) | set(generated["target"])
    published_node_set = set(published_nodes["node"].astype(str).str.lower())
    generated_edge_set, published_edge_set = edge_set(generated), edge_set(published_edges)
    summary = {"generated_nodes": len(generated_nodes), "published_nodes": len(published_node_set), "generated_edges": len(generated_edge_set), "published_edges": len(published_edge_set), "node_jaccard": set_jaccard(generated_nodes, published_node_set), "edge_jaccard": set_jaccard(generated_edge_set, published_edge_set), "raw_event_count": len(events)}
    generated.to_csv(output_dir / "calibration_aggregated_edges.csv", index=False)
    (output_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(output_dir, summary, sorted(generated_nodes - published_node_set), sorted(published_node_set - generated_nodes), sorted(generated_edge_set - published_edge_set), sorted(published_edge_set - generated_edge_set))
    if summary["node_jaccard"] < 0.98 or summary["edge_jaccard"] < 0.98:
        raise SystemExit("Calibration failed: panel construction must not continue")


if __name__ == "__main__":
    main()
