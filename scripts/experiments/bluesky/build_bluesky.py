"""Build Bluesky VTFF inputs from POLITISKY24 interaction data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


STANCE_VALUE = {"Favor": 1.0, "Against": -1.0, "Neither": 0.0}


def encode_stances(frame: pd.DataFrame, confidence_floor: float = 0.70) -> pd.DataFrame:
    """Orient labels as (Trump signal - Harris signal) / 2 in [-1, 1].

    Favor/Against/Neither are +1/-1/0 for each candidate. Candidate signals
    below ``confidence_floor`` are neutralised. Subtracting the Harris signal
    makes positive values pro-Trump and negative values pro-Harris.
    """
    data = frame[["UserId", "TargetEntity", "StanceLabel", "ConfidenceLevel"]].copy()
    data["signal"] = data["StanceLabel"].map(STANCE_VALUE).fillna(0.0)
    low = data["ConfidenceLevel"].notna() & (data["ConfidenceLevel"] < confidence_floor)
    data.loc[low, "signal"] = 0.0
    pivot = data.pivot_table(index="UserId", columns="TargetEntity", values="signal", aggfunc="first")
    trump = pivot.get("Trump", pd.Series(0.0, index=pivot.index)).fillna(0.0)
    harris = pivot.get("Harris", pd.Series(0.0, index=pivot.index)).fillna(0.0)
    return pd.DataFrame({"UserId": pivot.index.astype(int),
                         "orientation": ((trump - harris) / 2.0).clip(-1.0, 1.0).to_numpy()})


def build_graph(network: pd.DataFrame, users: set[int], interaction_types: set[str]):
    selected = network[
        network["InteractionType"].isin(interaction_types)
        & network["SourceUserId"].isin(users)
        & network["TargetUserId"].isin(users)
        & network["SourceUserId"].ne(network["TargetUserId"])
    ].copy()
    selected["u"] = selected[["SourceUserId", "TargetUserId"]].min(axis=1).astype(int)
    selected["v"] = selected[["SourceUserId", "TargetUserId"]].max(axis=1).astype(int)
    edges = selected.groupby(["u", "v"], as_index=False)["Count"].sum().rename(columns={"Count": "weight"})
    graph = nx.from_pandas_edgelist(edges, "u", "v", edge_attr="weight")
    if graph.number_of_nodes() == 0:
        return edges.iloc[0:0], set()
    lcc = max(nx.connected_components(graph), key=len)
    edges = edges[edges["u"].isin(lcc) & edges["v"].isin(lcc)].reset_index(drop=True)
    return edges, {int(node) for node in lcc}


def gamma_from_graph(n_nodes: int, n_edges: int) -> float:
    mean_degree = 2.0 * n_edges / n_nodes
    return 0.35 * mean_degree / 8.0


def _latent_table(encoded: pd.DataFrame, seed: int) -> pd.DataFrame:
    ordered = encoded.sort_values("UserId").reset_index(drop=True).copy()
    rng = np.random.default_rng(seed)
    orientation = ordered["orientation"].to_numpy()
    x0 = np.empty(len(ordered))
    x0[orientation < 0] = rng.uniform(0.1, 0.3, int((orientation < 0).sum()))
    x0[orientation == 0] = rng.uniform(0.4, 0.6, int((orientation == 0).sum()))
    x0[orientation > 0] = rng.uniform(0.7, 0.9, int((orientation > 0).sum()))
    ordered["x0"] = x0
    ordered["S"] = rng.uniform(0.0, 1.0, len(ordered))
    ordered["Omega"] = rng.beta(2.0, 2.0, len(ordered))
    return ordered


def _write_variant(latent: pd.DataFrame, edges: pd.DataFrame, lcc: set[int], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    ids = sorted(lcc)
    public = {user: f"n{index}" for index, user in enumerate(ids)}
    nodes = latent[latent["UserId"].isin(lcc)].copy().sort_values("UserId")
    nodes["node"] = nodes["UserId"].map(public)
    nodes[["node", "x0", "S", "Omega"]].to_csv(output / "nodes.csv", index=False)
    public_edges = pd.DataFrame({"source": edges["u"].map(public), "target": edges["v"].map(public),
                                 "weight": edges["weight"].astype(int)})
    public_edges.to_csv(output / "edges.csv", index=False)
    n, e = len(nodes), len(public_edges)
    return {"nodes": n, "edges": e, "mean_degree": 2 * e / n,
            "gamma": gamma_from_graph(n, e), "initial_variance": float(nodes["x0"].var(ddof=0))}


def build_all(raw_dir: Path, main_output: Path, like_output: Path, report_dir: Path,
              seed: int = 0, confidence_floor: float = 0.70) -> dict:
    stance_path = raw_dir / "llm_annotated_full_user_stance_dataset.parquet"
    network_path = raw_dir / "user_network_dataset.parquet"
    stance = pd.read_parquet(stance_path)
    network = pd.read_parquet(network_path)
    encoded = encode_stances(stance, confidence_floor)
    latent = _latent_table(encoded, seed)
    users = set(encoded["UserId"].astype(int))
    main_edges, main_lcc = build_graph(network, users, {"Repost", "Quote"})
    like_edges, like_lcc = build_graph(network, users, {"Repost", "Quote", "Like"})
    if len(main_lcc) < 3000:
        raise RuntimeError(f"Repost+Quote LCC below gate: {len(main_lcc)}")
    main = _write_variant(latent, main_edges, main_lcc, main_output)
    robust = _write_variant(latent, like_edges, like_lcc, like_output)
    metadata = {"seed": seed, "confidence_floor": confidence_floor,
                "stance_rows": len(stance), "stance_users": len(users),
                "network_rows": len(network), "network_columns": network.columns.tolist(),
                "timestamp_columns": [c for c in network if any(x in c.lower() for x in ("time", "date", "created"))],
                "interaction_rows": network["InteractionType"].value_counts().to_dict(),
                "main": main, "with_like": robust}
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "construction_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _write_report(report_dir, network, metadata)
    _plot_x0(pd.read_csv(main_output / "nodes.csv"), report_dir)
    return metadata


def _write_report(report_dir: Path, network: pd.DataFrame, metadata: dict) -> None:
    sample = network.head(3).copy()
    sample["SourceUserId"] = "[redacted]"; sample["TargetUserId"] = "[redacted]"
    text = f"""# bluesky2024 interaction-network construction

## Conclusion

The Repost+Quote graph passes the construction gate: **N={metadata['main']['nodes']:,}, E={metadata['main']['edges']:,}, mean degree={metadata['main']['mean_degree']:.2f}**. Its LCC contains {metadata['main']['nodes']/metadata['stance_users']:.2%} of stance-labelled users, so Like edges are not needed in the main graph.

## Method and rationale

The network uses weighted repost/quote interactions, a standard basis for political-polarization analysis and a stronger homophily signal than follows in many settings. Directed rows were undirected, reciprocal/type counts summed, self-loops removed, and only the largest connected component retained. Like interactions are retained only for the prespecified robustness graph.

Schema: `{metadata['network_columns']}`. Dtypes: `{network.dtypes.astype(str).to_dict()}`. Timestamp fields: `{metadata['timestamp_columns']}`. Example rows (identifiers redacted): `{sample.to_dict('records')}`.

Opinion orientation is `(Trump signal - Harris signal)/2`, with Favor/Against/Neither = +1/-1/0. Signals with confidence <{metadata['confidence_floor']:.2f} are neutral. Negative/zero/positive orientations draw x0 from U[0.1,0.3], U[0.4,0.6], and U[0.7,0.9]. S~U[0,1], Omega~Beta(2,2), seed={metadata['seed']}.

Main initial variance: **{metadata['main']['initial_variance']:.6f}**. Density-normalised gamma: **{metadata['main']['gamma']:.6f}**.

Like-inclusive robustness: N={metadata['with_like']['nodes']:,}, E={metadata['with_like']['edges']:,}, mean degree={metadata['with_like']['mean_degree']:.2f}, gamma={metadata['with_like']['gamma']:.6f}.

No timestamp field is available, so temporal ordering is not evaluated for this dataset.
"""
    (report_dir / "construction_report.md").write_text(text, encoding="utf-8")


def _plot_x0(nodes: pd.DataFrame, report_dir: Path) -> None:
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.35, 2.4))
    ax.hist(nodes["x0"], bins=np.linspace(0, 1, 41), color="#4477AA", edgecolor="white", linewidth=0.3)
    ax.set(xlabel="Initial opinion, $x_0$", ylabel="Users", title="Bluesky stance-derived initial opinions")
    ax.text(0.02, 0.96, f"N={len(nodes):,}\nVar={nodes.x0.var(ddof=0):.4f}", transform=ax.transAxes, va="top")
    fig.tight_layout()
    fig.savefig(report_dir / "x0_distribution.pdf", bbox_inches="tight")
    fig.savefig(report_dir / "x0_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--main-output", type=Path, required=True)
    parser.add_argument("--like-output", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-floor", type=float, default=0.70)
    args = parser.parse_args()
    print(json.dumps(build_all(args.raw_dir, args.main_output, args.like_output,
                               args.report_dir, args.seed, args.confidence_floor), indent=2))


if __name__ == "__main__":
    main()
