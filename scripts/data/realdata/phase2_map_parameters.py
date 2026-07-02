import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata, truncnorm


def to_quantiles(x: np.ndarray) -> np.ndarray:
	ranks = rankdata(x, method="average")
	q = (ranks - 0.5) / len(x)
	return np.clip(q, 1e-6, 1 - 1e-6)


def map_to_uniform(x: np.ndarray) -> np.ndarray:
	return to_quantiles(x)


def map_to_beta_22(x: np.ndarray) -> np.ndarray:
	q = to_quantiles(x)
	return beta.ppf(q, a=2.0, b=2.0)


def map_to_truncnorm_by_cdf(x: np.ndarray, sigma: float, mu: float = 0.5) -> np.ndarray:
	q = to_quantiles(x)
	a = (0.0 - mu) / sigma
	b = (1.0 - mu) / sigma
	return truncnorm.ppf(q, a=a, b=b, loc=mu, scale=sigma)


def find_sigma_and_map_x(skew: np.ndarray) -> tuple:
	sigma_candidates = [0.20, 0.18, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10]
	history = []

	for sigma in sigma_candidates:
		x0 = map_to_truncnorm_by_cdf(skew, sigma=sigma, mu=0.5)
		v0 = float(np.var(x0))
		history.append({"sigma": sigma, "var0": v0})
		print(f"[Phase2 Try] sigma={sigma:.3f}, initial_global_variance={v0:.6f}")
		if v0 < 0.06:
			print(f"[Phase2 Pass] sigma={sigma:.3f} gives var={v0:.6f} < 0.06")
			return sigma, x0, history

	sigma = sigma_candidates[-1]
	x0 = map_to_truncnorm_by_cdf(skew, sigma=sigma, mu=0.5)
	v0 = float(np.var(x0))
	return sigma, x0, history


def plot_distributions(df: pd.DataFrame, fig_path: Path) -> None:
	fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

	axes[0].hist(df["S"], bins=40, color="#3b82f6", alpha=0.85, edgecolor="white")
	axes[0].set_title("Mapped Stubbornness S")
	axes[0].set_xlabel("S")
	axes[0].set_ylabel("Count")

	axes[1].hist(df["Omega"], bins=40, color="#14b8a6", alpha=0.85, edgecolor="white")
	axes[1].set_title("Mapped Tolerance Omega")
	axes[1].set_xlabel("Omega")

	axes[2].hist(df["x0"], bins=40, color="#ef4444", alpha=0.85, edgecolor="white")
	axes[2].set_title("Mapped Initial Opinion x0")
	axes[2].set_xlabel("x0")

	fig.tight_layout()
	fig.savefig(fig_path, format="pdf", dpi=300)
	plt.close(fig)


def main() -> None:
	base_dir = Path(__file__).resolve().parents[2]

	improved_path = base_dir / "outputs" / "processed" / "phase1b_node_features_improved.csv"
	original_path = base_dir / "outputs" / "processed" / "phase1_node_features.csv"

	if improved_path.exists():
		in_path = improved_path
		print("[Phase2] Using IMPROVED data: phase1b_node_features_improved.csv")
		print("[Phase2] (Label propagation leaning scores, 0% zeros)")
	else:
		in_path = original_path
		print("[Phase2] WARNING: Using ORIGINAL data: phase1_node_features.csv")
		print("[Phase2] (80.7% of nodes have lr_skew=0, mapping may be suboptimal)")

	out_dir = base_dir / "outputs" / "processed"
	fig_dir = base_dir / "outputs" / "figures"
	out_dir.mkdir(parents=True, exist_ok=True)
	fig_dir.mkdir(parents=True, exist_ok=True)

	feat = pd.read_csv(in_path)
	feat = feat.dropna(subset=["interaction_entropy", "lr_skew", "hostility_ratio"]).copy()

	s = map_to_uniform(feat["hostility_ratio"].to_numpy())
	omega = map_to_beta_22(feat["interaction_entropy"].to_numpy())
	sigma_used, x0, sigma_history = find_sigma_and_map_x(feat["lr_skew"].to_numpy())

	feat["S"] = s
	feat["Omega"] = omega
	feat["x0"] = x0

	var0 = float(np.var(feat["x0"].to_numpy()))
	mean0 = float(np.mean(feat["x0"].to_numpy()))

	assert var0 < 0.06, f"Phase2 failed: initial variance {var0:.6f} >= 0.06"

	out_map = out_dir / "phase2_mapped_parameters.csv"
	out_summary = out_dir / "phase2_summary.json"
	out_fig = fig_dir / "phase2_parameter_distributions.pdf"

	feat[["node", "S", "Omega", "x0", "interaction_entropy", "lr_skew", "hostility_ratio"]].to_csv(out_map, index=False)
	plot_distributions(feat, out_fig)

	summary = {
		"n_nodes": int(len(feat)),
		"sigma_used_for_x0": float(sigma_used),
		"x0_mean": mean0,
		"x0_variance": var0,
		"S_mean": float(np.mean(s)),
		"S_variance": float(np.var(s)),
		"Omega_mean": float(np.mean(omega)),
		"Omega_variance": float(np.var(omega)),
		"sigma_try_history": sigma_history,
	}

	with open(out_summary, "w", encoding="utf-8") as f:
		json.dump(summary, f, ensure_ascii=False, indent=2)

	print("\n[Phase2 Final]")
	print(f"n_nodes={len(feat)}")
	print(f"x0_mean={mean0:.6f}, x0_var={var0:.6f}")
	print(f"S_mean={np.mean(s):.6f}, S_var={np.var(s):.6f}")
	print(f"Omega_mean={np.mean(omega):.6f}, Omega_var={np.var(omega):.6f}")
	print(f"sigma_used={sigma_used:.3f}")
	print(f"Saved: {out_map}")
	print(f"Saved: {out_summary}")
	print(f"Saved: {out_fig}")


if __name__ == "__main__":
	main()
