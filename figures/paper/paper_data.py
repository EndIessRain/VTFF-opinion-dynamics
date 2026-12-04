# -*- coding: utf-8 -*-
"""
论文主图、主表的固定数据来源
============================
所有正文图表脚本都从这里取数，不再各自到处找文件。每个函数都写明用的是哪个文件、哪几行，
这样以后核对"某个数字从哪来"只看这一个文件。

路径都相对仓库根目录。
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def P(*parts):
    return os.path.join(ROOT, *parts)


# ---------------------------------------------------------------------------
# 1. 主矩阵：逐步轨迹（VTFF、DW、HK、HN、KB；每个数据集 20 个种子）
# ---------------------------------------------------------------------------
MATRIX_DIR = P("results", "matrix")


def matrix_seed_files(dataset, model):
    """results/matrix/<dataset>_<model>/seed*.csv"""
    return sorted(glob.glob(os.path.join(MATRIX_DIR, f"{dataset}_{model}", "seed*.csv")))


def load_trajectories(dataset, model, cols=("step", "global_variance", "local_variance", "n_communities")):
    """返回 (长表 DataFrame[seed, step, ...], 文件列表)。不读 opinions 列，速度快。"""
    files = matrix_seed_files(dataset, model)
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=list(cols))
        d.insert(0, "seed", int(os.path.basename(f)[4:-4]))
        frames.append(d)
    return pd.concat(frames, ignore_index=True), files


def load_terminal_opinions(dataset, model, seeds=None):
    """每个种子第 500 步的全部节点意见。返回 dict{seed: np.array}。"""
    out = {}
    for f in matrix_seed_files(dataset, model):
        seed = int(os.path.basename(f)[4:-4])
        if seeds is not None and seed not in seeds:
            continue
        d = pd.read_csv(f, usecols=["step", "opinions"])
        last = d.iloc[-1]
        out[seed] = np.array([float(v) for v in str(last["opinions"]).split(";") if v != ""])
    return out


def load_initial_opinions(dataset):
    """data/processed/<dataset>/nodes.csv 里的初始意见（列名 opinion 或 x0）"""
    f = P("data", "processed", dataset, "nodes.csv")
    d = pd.read_csv(f)
    for c in ("opinion", "x0", "initial_opinion", "x"):
        if c in d.columns:
            return d[c].to_numpy(float), f
    raise KeyError(f"{f}: 找不到初始意见列，现有列 {list(d.columns)}")


# ---------------------------------------------------------------------------
# 2. 九模型 × 五数据集 终态汇总（G/L 图右图、四特征表）
# ---------------------------------------------------------------------------
MASTER_TABLE = P("results", "validation", "bluesky", "merged_master_table.csv")
PARTIAL_CUT_SUMMARY = P("results", "validation", "fission_robustness", "partial_cut_summary.csv")
PARTIAL_CUT_SWEEP = P("results", "validation", "fission_robustness", "partial_cut_sweep.csv")
# Reddit 2015 统一映射（2026-09-27 本地正式重跑，9 个模型，γ = 0.55）
REMAP_AGG = P("results", "validation", "reddit_remap", "aggregate.csv")
REMAP_RUNS = P("results", "validation", "reddit_remap", "runs.jsonl")

# 论文正文表 tab:vtff_metrics 采用的 VTFF 数值来源：
#   Reddit 2016、Synthetic：后期重算 partial_cut_sweep.csv 的 p_cut=1.00（逐种子，按样本标准差重新汇总）
#   Reddit 2015：results/validation/reddit_remap/aggregate.csv（统一映射，全部 9 个模型）
#   COVID-19、Bluesky backbone：merged_master_table.csv（即旧矩阵 / bluesky 结果）
# 标准差口径统一为样本标准差（ddof = 1）。partial_cut_summary.csv 用的是总体标准差（ddof = 0），
# 所以这里不再读 summary，而是从逐种子的 partial_cut_sweep.csv 重新计算。
VTFF_RECOMPUTED = {"reddit2016", "synthetic_hk"}
MASTER_COLS_FROM_REMAP = [
    "n_seeds", "global_variance_mean", "global_variance_sd", "local_variance_components_mean",
    "local_variance_components_sd", "gl_ratio_components_mean", "gl_ratio_components_sd",
    "n_communities_mean", "n_communities_sd", "init_global_variance", "gl_ratio_meso_mean",
    "gl_ratio_meso_sd", "local_variance_meso_mean", "local_variance_meso_sd",
    "t0_rewire_5pct_mean", "t0_rewire_5pct_sd", "bimodal_rate"]


def partial_cut_seed_rows(dataset):
    """partial_cut_sweep.csv 里 p_cut = 1.0 的逐种子行（成功的运行）"""
    w = pd.read_csv(PARTIAL_CUT_SWEEP)
    w = w[(w.p_cut == 1.0) & (w.dataset == dataset)]
    if "experiment" in w:
        w = w[w.experiment == "partial_cut"]
    if "status" in w:
        w = w[w.status == "ok"]
    return w


def load_master_table():
    """merged_master_table.csv，去掉 bluesky dense 行；
    VTFF 的 Reddit 2016、Synthetic 两行用 partial_cut_sweep p_cut=1.0 逐种子重算（样本标准差）；
    Reddit 2015 全部 9 个模型换成统一映射的正式重跑结果（results/validation/reddit_remap/aggregate.csv）。"""
    m = pd.read_csv(MASTER_TABLE)
    m = m[m.dataset != "bluesky2024_dense"].copy()
    for ds in VTFF_RECOMPUTED:
        w = partial_cut_seed_rows(ds)
        idx = m.index[(m.model == "VTFF") & (m.dataset == ds)]
        for src, dst in [("gl_ratio", "gl_ratio_components"), ("global_variance", "global_variance"),
                         ("local_variance", "local_variance_components"), ("n_communities", "n_communities")]:
            m.loc[idx, dst + "_mean"] = w[src].mean()
            m.loc[idx, dst + "_sd"] = w[src].std(ddof=1)
        m.loc[idx, "n_seeds"] = len(w)
        m.loc[idx, "source"] = "partial_cut_sweep p_cut=1.0"
    sources = [MASTER_TABLE, PARTIAL_CUT_SWEEP]
    if os.path.exists(REMAP_AGG):
        r = pd.read_csv(REMAP_AGG)
        r = r[r.dataset == "reddit2015_remap"].set_index("model")
        for model in r.index:
            idx = m.index[(m.model == model) & (m.dataset == "reddit2015")]
            for c in MASTER_COLS_FROM_REMAP:
                if c in r.columns:
                    m.loc[idx, c] = r.loc[model, c]
            m.loc[idx, "source"] = "reddit_remap (unified mapping)"
        sources.append(REMAP_AGG)
    return m, sources


def reddit2015_vtff_t0():
    """统一映射 Reddit 2015 上 VTFF 的首次裂变：返回 (裂变次数, 总次数, 各次 t0)"""
    runs = pd.read_json(REMAP_RUNS, lines=True)
    runs = runs[(runs.status == "ok") & (runs.dataset == "reddit2015_remap") & (runs.model == "VTFF")]
    runs = runs.drop_duplicates(["seed"], keep="last")
    t0 = runs["t0_rewire_5pct"].dropna()
    return len(t0), len(runs), t0


LOCAL_VAR_FLOOR = 1e-6   # 局部方差低于它视为"退化为零"，比值没有意义
NEAR_UNITY = 1.25        # 论文正文判定"没有解耦"的门槛：G/L <= 1.25
GROWTH_FACTOR = 1.5      # 有效性条件：全局方差至少增长到初始值的 1.5 倍（正文 Methods）
MIN_GLOBAL_VAR = 0.01    # 有效性条件：终态全局方差至少 0.01


# G/L 的两种口径（与稿件表注一致）：
#   VTFF 与早期五模型（DW、HK、HN、KB）会真正切断连边，"局部"按连通分量算；
#   FJ、Baumann、Sasahara、Sasahara + field 不按 VTFF 的方式切成分量，"局部"按 Louvain 介观社群算。
# 表 1 的 Reddit 2015 一列和 Fig_GL_Variance（b）都用这条规则，保证图、表、正文数字一致。
GL_MESO_MODELS = frozenset({"FJ", "Baumann", "Sasahara", "Sasahara+field"})


def gl_definition(model):
    return "meso" if model in GL_MESO_MODELS else "components"


def gl_values(row):
    """按模型选口径，返回 (G/L 均值, G/L 标准差, 局部方差均值)"""
    model = row["model"] if "model" in row.index else row.name   # 行也可能以模型名为索引
    d = gl_definition(model)
    return row[f"gl_ratio_{d}_mean"], row[f"gl_ratio_{d}_sd"], row[f"local_variance_{d}_mean"]


def gl_ratio_is_valid(row):
    """G/L 比值是否可以展示（口径按 gl_definition 选）：
    全局方差本身已经退化为零的（所有人意见完全相同）不展示；
    比值不超过 1.25（论文里判定为"没有解耦"）的总是展示，它们没有夸大的问题；
    比值大于 1.25 时，要求局部方差没有退化（≥1e-6），而且全局方差满足正文的有效性条件
    （增长到初始值的 1.5 倍以上、终值不低于 0.01；2026-09-28 起与正文统一，此前只要求"有增长"），
    否则这个大比值只是分母塌缩造成的，不展示。"""
    gl, _, local = gl_values(row)
    if not np.isfinite(gl):
        return False
    if row["global_variance_mean"] < LOCAL_VAR_FLOOR:   # 全体意见塌缩成一个点，比值无意义
        return False
    if gl <= NEAR_UNITY:
        return True
    # 与正文方法部分的有效性条件一致：全局方差至少增长到初始值的 1.5 倍，且终值不低于 0.01
    grew = (row["global_variance_mean"] >= GROWTH_FACTOR * row["init_global_variance"]
            and row["global_variance_mean"] >= MIN_GLOBAL_VAR)
    return bool(local >= LOCAL_VAR_FLOOR and grew)
