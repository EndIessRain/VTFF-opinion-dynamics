"""Download and process the three prespecified real topologies."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import networkx as nx
import pandas as pd


PRIMARY = (
    {
        "name": "polblogs",
        "url": "https://networks.skewed.de/net/polblogs/files/polblogs.csv.zip",
        "format": "zip_csv",
    },
    {
        "name": "ego_facebook",
        "url": "https://snap.stanford.edu/data/facebook_combined.txt.gz",
        "format": "gz_edgelist",
    },
    {
        "name": "lastfm_asia",
        "url": "https://snap.stanford.edu/data/lastfm_asia.zip",
        "format": "zip_csv",
    },
)
FALLBACK = (
    {
        "name": "wiki_vote",
        "url": "https://snap.stanford.edu/data/wiki-Vote.txt.gz",
        "format": "gz_edgelist",
    },
    {
        "name": "deezer_europe",
        "url": "https://snap.stanford.edu/data/deezer_europe.zip",
        "format": "zip_csv",
    },
)
MAX_FILE_BYTES = 50 * 1024 ** 2
MAX_TOTAL_BYTES = 100 * 1024 ** 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(spec: dict, raw_dir: Path) -> tuple[Path, dict]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".zip" if spec["url"].endswith(".zip") else ".txt.gz"
    target = raw_dir / f"{spec['name']}{suffix}"
    if not target.exists():
        request = urllib.request.Request(
            spec["url"], headers={"User-Agent": "VTFF-research-topology/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            declared = int(response.headers.get("Content-Length", 0) or 0)
            if declared > MAX_FILE_BYTES:
                raise RuntimeError(f"{spec['name']} exceeds the 50MB per-file budget")
            temporary = target.with_suffix(target.suffix + ".part")
            total = 0
            with temporary.open("wb") as stream:
                while True:
                    chunk = response.read(1024 ** 2)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_FILE_BYTES:
                        raise RuntimeError(f"{spec['name']} exceeded 50MB while downloading")
                    stream.write(chunk)
            temporary.replace(target)
    size = target.stat().st_size
    if size > MAX_FILE_BYTES:
        raise RuntimeError(f"cached {spec['name']} exceeds the 50MB per-file budget")
    return target, {
        "name": spec["name"],
        "url": spec["url"],
        "bytes": size,
        "sha256": sha256_file(target),
        "format": spec["format"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
    }


def _csv_edges(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    lowered = {str(column).lower(): column for column in frame.columns}
    pairs = (
        ("source", "target"),
        ("from", "to"),
        ("node_1", "node_2"),
        ("node1", "node2"),
    )
    for left, right in pairs:
        if left in lowered and right in lowered:
            return frame[[lowered[left], lowered[right]]].rename(
                columns={lowered[left]: "source", lowered[right]: "target"}
            )
    if len(frame.columns) < 2:
        raise ValueError("edge CSV has fewer than two columns")
    return frame.iloc[:, :2].set_axis(["source", "target"], axis=1)


def load_raw_edges(path: Path, format_name: str) -> pd.DataFrame:
    if format_name == "gz_edgelist":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return pd.read_csv(
                stream,
                sep=r"\s+",
                comment="#",
                names=["source", "target"],
                usecols=[0, 1],
                dtype=str,
            )
    if format_name == "zip_csv":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            names.sort(key=lambda name: ("edge" not in name.lower(), name.lower()))
            errors = []
            for name in names:
                try:
                    with archive.open(name) as stream:
                        frame = pd.read_csv(stream)
                    return _csv_edges(frame)
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
        raise ValueError(f"no usable edge CSV in {path.name}: {errors}")
    raise ValueError(f"unknown format: {format_name}")


def clean_undirected_lcc(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pairs = raw[["source", "target"]].dropna().astype(str).copy()
    pairs = pairs[pairs["source"] != pairs["target"]]
    pairs["u"] = pairs[["source", "target"]].min(axis=1)
    pairs["v"] = pairs[["source", "target"]].max(axis=1)
    pairs = pairs[["u", "v"]].drop_duplicates()
    graph = nx.from_pandas_edgelist(pairs, "u", "v")
    if graph.number_of_nodes() == 0:
        raise ValueError("processed graph is empty")
    lcc = set(max(nx.connected_components(graph), key=len))
    kept = pairs[pairs["u"].isin(lcc) & pairs["v"].isin(lcc)].copy()
    nodes = pd.DataFrame({"node": sorted(map(str, lcc))})
    edges = kept.rename(columns={"u": "source", "v": "target"}).sort_values(
        ["source", "target"]
    ).reset_index(drop=True)
    metrics = {
        "N": len(nodes),
        "E": len(edges),
        "mean_degree": 2.0 * len(edges) / len(nodes),
    }
    return nodes, edges, metrics


def process_spec(spec: dict, path: Path, processed_root: Path) -> dict:
    raw = load_raw_edges(path, spec["format"])
    nodes, edges, metrics = clean_undirected_lcc(raw)
    target = processed_root / spec["name"]
    target.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(target / "nodes.csv", index=False)
    edges.to_csv(target / "edges.csv", index=False)
    return {**metrics, "processed_dir": str(target)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    selected = []
    fallback_index = 0
    for primary in PRIMARY:
        spec = primary
        try:
            path, record = download(spec, args.raw_dir)
        except Exception as exc:
            records.append({
                "name": spec["name"], "url": spec["url"], "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            })
            if fallback_index >= len(FALLBACK):
                raise RuntimeError("Primary source unavailable and no prespecified fallback remains")
            spec = FALLBACK[fallback_index]
            fallback_index += 1
            path, record = download(spec, args.raw_dir)
            record["fallback_for"] = primary["name"]
        records.append(record)
        selected.append((spec, path))
    total_bytes = sum(record.get("bytes", 0) for record in records)
    if total_bytes > MAX_TOTAL_BYTES:
        raise RuntimeError("Topology downloads exceed the 100MB run budget")

    metadata = {}
    for spec, path in selected:
        metadata[spec["name"]] = process_spec(spec, path, args.processed_dir)
    (args.output_dir / "download.log").write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "topology_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps({"downloads": records, "topologies": metadata}, indent=2))


if __name__ == "__main__":
    main()
