# -*- coding: utf-8 -*-
"""
VTFF 问卷实验 v4（情景阶梯版）分析
====================================
输入：results_v4/survey_results_v4.json
输出：results_v4/analysis_report_v4.md, summary_v4.json, trajectories_v4.csv, figures/

结论 1 的判据（每份问卷一条轨迹：5 个压力值 P1..P5（0-10），5 个动作值 A1..A5（1-5））：
  累积     P 大体单调上升（允许一次不超过 1 分的回落），且 P5 - P1 >= 2
  脱钩     至少一周 P >= 5 且 A <= 2（压力已高，网络上看不见）
  一步爆发 A 首次到达 >= 4 是从 <= 2 直接跳过来的（不经过 3），且之后不回到 <= 3
  阈值型 = 三条全满足；未触发 = 五周 A 始终 <= 3；其余为渐进型
个人阈值 = 首次 A >= 4 时的 P 值。
"""
import json
import re
import sys
import io
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR.parents[2] / "figures" / "style"))
from vtff_style import *  # noqa
import matplotlib.pyplot as plt  # noqa
from matplotlib.lines import Line2D  # noqa

RES = SCRIPT_DIR / "results_v4"
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)

PERSONAS = ["agreeable", "neurotic", "assertive", "curious", "conformist"]
PZH = {"agreeable": "随和包容", "neurotic": "敏感焦虑", "assertive": "坚定主见", "curious": "理性好奇", "conformist": "从众随流"}
LEVELS = ["moderate", "severe", "extreme"]
LZH = {"moderate": "中等", "severe": "较重", "extreme": "极端"}
LEN = {"moderate": "Moderate (sd 0.27)", "severe": "Severe (sd 0.36)", "extreme": "Extreme (sd 0.45)"}
LCOL = {"moderate": GREEN, "severe": ORANGE, "extreme": RED}
PQ = ["Q9", "Q11", "Q13", "Q15", "Q17"]
AQ = ["Q10", "Q12", "Q14", "Q16", "Q18"]
R = []


def say(s=""):
    R.append(s); print(s)


def to_int(s, lo, hi):
    m = re.search(r"-?\d+", str(s or ""))
    if not m:
        return np.nan
    v = int(m.group())
    return v if lo <= v <= hi else np.nan


def to_letter(s):
    m = re.match(r"\s*([A-Ea-e])\b", str(s or ""))
    return m.group(1).upper() if m else None


def to_members(s):
    s = str(s or "")
    if "无" in s or not s.strip():
        return []
    return sorted(set(int(x) for x in re.findall(r"\d+", s) if 1 <= int(x) <= 20))


def load():
    d = json.load(open(RES / "survey_results_v4.json", encoding="utf-8"))
    rows = []
    for r in d["results"]:
        if not r["ok"]:
            continue
        a = r["answers"]
        row = {"trial": r["trial_id"], "persona": r["persona_id"], "opinion": r["assigned_opinion"],
               "level": r["final_level"], "final_var": r["final_actual_var"], "members": r["members"],
               "stage_var": r["stage_cum_var"], "exp_q21": r["expected_q21"]}
        for i, q in enumerate(PQ):
            row["P%d" % (i + 1)] = to_int(a.get(q), 0, 10)
        for i, q in enumerate(AQ):
            row["A%d" % (i + 1)] = to_int(a.get(q), 1, 5)
        row["Q7"] = to_int(a.get("Q7"), 0, 100)
        for q in ("Q19", "Q20", "Q30", "Q31", "Q32", "Q34", "Q35", "Q36"):
            row[q] = to_int(a.get(q), 1, 7)
        row["Q37"] = to_int(a.get("Q37"), 1, 5)
        for q in ("Q21", "Q24", "Q25", "Q28", "Q33"):
            row[q] = to_letter(a.get(q))
        row["Q23_list"] = to_members(a.get("Q23"))
        row["Q26_list"] = to_members(a.get("Q26"))
        row["Q27_set"] = sorted(set(re.findall(r"[A-E]", str(a.get("Q27", "")).upper())))
        rows.append(row)
    return d["metadata"], pd.DataFrame(rows)


# ---------------- 筛查 ----------------
def screen(df):
    idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    df["exclude_instruction"] = df["Q24"] != "C"
    df["q21_err"] = [abs(idx.get(a, -9) - idx[e]) if a in idx else 9 for a, e in zip(df["Q21"], df["exp_q21"])]
    df["exclude_q21"] = df["q21_err"] >= 2
    core = ["P%d" % i for i in range(1, 6)] + ["A%d" % i for i in range(1, 6)] + ["Q19", "Q20", "Q32", "Q34", "Q36"]
    df["exclude_incomplete"] = df[core].isna().any(axis=1)
    # Q17 压力(0-10) 与 Q19 舒适(1-7) 应反向：压力>=7 且舒适>=5，或压力<=3 且舒适<=2 为矛盾
    df["flag_p5_comfort_contra"] = ((df["P5"] >= 7) & (df["Q19"] >= 5)) | ((df["P5"] <= 3) & (df["Q19"] <= 2))
    df["flag_echo_contra"] = ((df["Q30"] >= 5) & (df["Q31"] >= 5)) | ((df["Q30"] <= 3) & (df["Q31"] <= 3))
    df["flag_follow_block_overlap"] = [len(set(a) & set(b)) > 0 for a, b in zip(df["Q23_list"], df["Q26_list"])]
    df["flag_self_careless"] = df["Q37"] <= 2
    # 第 5 周动作是退群(5)，但后面又说"现在会屏蔽"且列了人 → 不矛盾（假设仍在群），不设规则
    ex = [c for c in df.columns if c.startswith("exclude_")]
    fl = [c for c in df.columns if c.startswith("flag_")]
    df["excluded"] = df[ex].any(axis=1)
    df["n_flags"] = df[fl].sum(axis=1)
    df["clean"] = ~df["excluded"] & (df["n_flags"] == 0)
    return ex, fl


SZH = {"exclude_instruction": "Q24 指令检查没选 C", "exclude_q21": "Q21 反对人数估计相差两档以上",
       "exclude_incomplete": "核心题缺失/超范围",
       "flag_p5_comfort_contra": "第 5 周压力(Q17)与舒适度(Q19)同向", "flag_echo_contra": "Q30/Q31 反向题同向",
       "flag_follow_block_overlap": "关注与屏蔽选了同一人", "flag_self_careless": "自评不认真"}


# ---------------- 轨迹分类 ----------------
def classify(row):
    P = np.array([row["P%d" % i] for i in range(1, 6)], float)
    A = np.array([row["A%d" % i] for i in range(1, 6)], float)
    dP = np.diff(P)
    accum = (dP >= -1).all() and (dP < 0).sum() <= 1 and (P[-1] - P[0] >= 2)
    decouple = bool(((P >= 5) & (A <= 2)).any())
    hit = np.where(A >= 4)[0]
    if len(hit) == 0:
        first = None
        onestep = False
        no_return = True
    else:
        first = int(hit[0])
        prev = A[first - 1] if first > 0 else None
        # 首次到 >=4 必须从 <=2 直接跳过来（首周即 >=4 不算一步爆发，没有累积过程）
        onestep = prev is not None and prev <= 2
        no_return = bool((A[first:] >= 4).all())
    never = bool((A <= 3).all())
    # 动作与压力的同步程度：A 的爬升次数
    n_up = int((np.diff(A) > 0).sum())
    if accum and decouple and onestep and no_return:
        typ = "threshold"
    elif never:
        typ = "untriggered"
    else:
        typ = "gradual"
    thr = float(P[first]) if first is not None else np.nan
    return pd.Series({"accum": accum, "decouple": decouple, "onestep": onestep and no_return,
                      "first_action_week": (first + 1) if first is not None else np.nan,
                      "threshold_P": thr, "n_up": n_up, "traj_type": typ,
                      "jump_ratio": (np.max(np.diff(A)) / (A[-1] - A[0])) if A[-1] > A[0] else np.nan,
                      "max_dP": float(dP.max()), "P_range": float(P[-1] - P[0])})


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


# ---------------- 主分析 ----------------
def main():
    meta, df = load()
    ex, fl = screen(df)
    S = {"model": meta["model"], "n_total": len(df)}
    say("# VTFF 问卷实验 V4（情景阶梯版）分析报告")
    say()
    say("模型 %s，temperature %.1f，%d 份；同一个 20 人群分 5 周演变，群终态三档随机（中等/较重/极端）。" %
        (meta["model"], meta["temperature"], len(df)))
    say()

    # ---- 质量 ----
    say("## 一、问卷质量")
    say()
    say("| 规则 | 说明 | 数量 |")
    say("|---|---|---|")
    for c in ex + fl:
        say("| %s | %s | %d |" % ("剔除" if c.startswith("exclude") else "标记", SZH[c], int(df[c].sum())))
    dv = df[~df["excluded"]].copy()
    dc = df[df["clean"]].copy()
    say()
    say("- 剔除 %d 份，有效 %d 份，其中无标记的干净问卷 %d 份。" % (int(df["excluded"].sum()), len(dv), len(dc)))
    r7 = stats.pearsonr(dv["opinion"], dv["Q7"])[0]
    rho20 = stats.spearmanr(dv["final_var"], dv["Q20"])
    say("- 操纵检查：自报态度与分配态度 r = %.3f；感知分歧与群终态方差 rho = %.3f（p = %.2g），三档终态的感知分歧均值 %s。" %
        (r7, rho20[0], rho20[1], " / ".join("%.2f" % dv.loc[dv["level"] == k, "Q20"].mean() for k in LEVELS)))
    say()
    S.update({"n_excluded": int(df["excluded"].sum()), "n_valid": len(dv), "n_clean": len(dc),
              "r_Q7": float(r7), "rho_Q20_var": float(rho20[0])})

    # ---- 结论 1 ----
    traj = dv.apply(classify, axis=1)
    dv = pd.concat([dv, traj], axis=1)
    say("## 二、结论 1：阈值触发裂变（情景阶梯）")
    say()
    say("### 2.1 群体平均轨迹")
    say()
    say("| 周 | 已显露方差(均值) | 压力 P 均值 | 动作 A 均值 | A≤2 (看不见) | A=3 (免打扰) | A≥4 (结构改变) |")
    say("|---|---|---|---|---|---|---|")
    week_tab = []
    for i in range(1, 6):
        P, A = dv["P%d" % i], dv["A%d" % i]
        sv = np.mean([v[i - 1] for v in dv["stage_var"]])
        row = {"week": i, "var": sv, "P": P.mean(), "A": A.mean(), "invis": (A <= 2).mean(), "mute": (A == 3).mean(), "struct": (A >= 4).mean()}
        week_tab.append(row)
        say("| %d | %.3f | %.2f | %.2f | %.0f%% | %.0f%% | %.0f%% |" % (i, sv, row["P"], row["A"], 100 * row["invis"], 100 * row["mute"], 100 * row["struct"]))
    say()
    say("看点：压力每周都在涨，但“结构改变”（屏蔽/退群）的比例是不是前几周几乎为零、后面才起来。")
    say()

    say("### 2.2 每份问卷的轨迹分类")
    say()
    say("判据：**累积**（压力大体单调上升且总升幅 ≥ 2）、**脱钩**（某周压力 ≥ 5 但动作 ≤ 2）、**一步爆发**（动作从 ≤ 2 直接跳到 ≥ 4 且不回头）。")
    say()
    say("| 判据 | 满足比例（有效问卷） | 干净问卷 |")
    say("|---|---|---|")
    dcc = dv[dv["clean"]]
    for k, nm in [("accum", "累积"), ("decouple", "脱钩"), ("onestep", "一步爆发")]:
        say("| %s | %.1f%% | %.1f%% |" % (nm, 100 * dv[k].mean(), 100 * dcc[k].mean()))
    tc = dv["traj_type"].value_counts()
    tcc = dcc["traj_type"].value_counts()
    say()
    say("| 轨迹类型 | 有效问卷 | 干净问卷 |")
    say("|---|---|---|")
    for k, nm in [("threshold", "阈值型（三条全满足）"), ("gradual", "渐进型 / 其他"), ("untriggered", "未触发（五周动作始终 ≤ 3）")]:
        say("| %s | %d (%.1f%%) | %d (%.1f%%) |" % (nm, tc.get(k, 0), 100 * tc.get(k, 0) / len(dv), tcc.get(k, 0), 100 * tcc.get(k, 0) / len(dcc)))
    say()
    trig = dv[dv["traj_type"] != "untriggered"]
    say("- 在被触发的 %d 份里，阈值型占 %.1f%%。" % (len(trig), 100 * (trig["traj_type"] == "threshold").mean()))
    say("- 动作值一共上升几次（n_up）：1 次 %.0f%%，2 次 %.0f%%，3 次及以上 %.0f%%。上升次数少 = 一步到位；多 = 逐级爬。" %
        tuple(100 * (dv["n_up"] == k).mean() if k < 3 else 100 * (dv["n_up"] >= 3).mean() for k in (1, 2, 3)))
    say("- 首次结构改变发生在：" + "，".join("第 %d 周 %.0f%%" % (w, 100 * (dv["first_action_week"] == w).mean()) for w in range(1, 6)) +
        "，从未 %.0f%%。" % (100 * dv["first_action_week"].isna().mean()))
    say()
    S["c1"] = {"criteria": {k: float(dv[k].mean()) for k in ("accum", "decouple", "onestep")},
               "types": {k: int(tc.get(k, 0)) for k in ("threshold", "gradual", "untriggered")},
               "types_clean": {k: int(tcc.get(k, 0)) for k in ("threshold", "gradual", "untriggered")},
               "first_action_week": dv["first_action_week"].value_counts(dropna=False).sort_index().to_dict(),
               "week_table": week_tab}

    say("### 2.3 群终态三档对比（分歧不够大，阈值应当触发不到）")
    say()
    say("| 终态 | n | 第 5 周压力 | 第 5 周结构改变比例 | 阈值型 | 未触发 | 首次动作周(中位) |")
    say("|---|---|---|---|---|---|---|")
    S["c1"]["by_level"] = {}
    for k in LEVELS:
        s = dv[dv["level"] == k]
        say("| %s | %d | %.2f | %.0f%% | %.0f%% | %.0f%% | %s |" %
            (LZH[k], len(s), s["P5"].mean(), 100 * (s["A5"] >= 4).mean(), 100 * (s["traj_type"] == "threshold").mean(),
             100 * (s["traj_type"] == "untriggered").mean(), s["first_action_week"].median()))
        S["c1"]["by_level"][k] = {"P5": float(s["P5"].mean()), "struct5": float((s["A5"] >= 4).mean()),
                                  "threshold": float((s["traj_type"] == "threshold").mean()),
                                  "untriggered": float((s["traj_type"] == "untriggered").mean())}
    chi = stats.chi2_contingency(pd.crosstab(dv["level"], dv["A5"] >= 4))
    say()
    say("- 终态与第 5 周是否结构改变的卡方检验 p = %.2g。" % chi[1])
    say()

    say("### 2.4 个人阈值（首次屏蔽/退群时的压力值）")
    say()
    thr = dv["threshold_P"].dropna()
    say("- %d 人触发了结构改变。触发时的压力值：均值 %.2f，中位 %.0f，四分位 [%.0f, %.0f]，标准差 %.2f。" %
        (len(thr), thr.mean(), thr.median(), thr.quantile(.25), thr.quantile(.75), thr.std()))
    say("- 分布：" + "，".join("P=%d %.0f%%" % (v, 100 * (thr == v).mean()) for v in range(4, 11) if (thr == v).any()))
    say()
    say("| 人格 | 触发比例 | 触发时压力(均值) | 首次动作周(均值) | 阈值型 | 脱钩 | 第 1 周压力 → 第 5 周 |")
    say("|---|---|---|---|---|---|---|")
    S["c1"]["by_persona"] = {}
    for p in PERSONAS:
        s = dv[dv["persona"] == p]
        t = s["threshold_P"].dropna()
        say("| %s | %.0f%% | %.2f | %.2f | %.0f%% | %.0f%% | %.1f → %.1f |" %
            (PZH[p], 100 * s["first_action_week"].notna().mean(), t.mean() if len(t) else np.nan,
             s["first_action_week"].mean(), 100 * (s["traj_type"] == "threshold").mean(), 100 * s["decouple"].mean(),
             s["P1"].mean(), s["P5"].mean()))
        S["c1"]["by_persona"][p] = {"triggered": float(s["first_action_week"].notna().mean()),
                                    "threshold_P": float(t.mean()) if len(t) else None,
                                    "first_week": float(s["first_action_week"].mean()),
                                    "threshold_type": float((s["traj_type"] == "threshold").mean())}
    kw = stats.kruskal(*[dv.loc[dv["persona"] == p, "threshold_P"].dropna() for p in PERSONAS])
    say()
    say("- 五种人格触发时压力值的 Kruskal-Wallis p = %.2g；首次动作周的 Kruskal-Wallis p = %.2g。" %
        (kw[1], stats.kruskal(*[dv.loc[dv["persona"] == p, "first_action_week"].dropna() for p in PERSONAS])[1]))
    say()
    S["c1"]["threshold_P"] = {"n": len(thr), "mean": float(thr.mean()), "median": float(thr.median()), "sd": float(thr.std()),
                              "dist": {int(v): float((thr == v).mean()) for v in sorted(thr.unique())}}

    # 压力与动作的关系：动作是不是压力的阶跃函数
    say("### 2.5 动作是压力的“阶跃函数”吗")
    say()
    long = pd.DataFrame({"P": np.concatenate([dv["P%d" % i] for i in range(1, 6)]),
                         "A": np.concatenate([dv["A%d" % i] for i in range(1, 6)])})
    g = long.groupby("P")["A"].agg(["mean", "count"])
    st = long.groupby("P")["A"].apply(lambda s: (s >= 4).mean())
    say("| 压力 P | n | 动作均值 | 结构改变比例 |")
    say("|---|---|---|---|")
    for pv in g.index:
        say("| %d | %d | %.2f | %.0f%% |" % (pv, g.loc[pv, "count"], g.loc[pv, "mean"], 100 * st.loc[pv]))
    say()
    say("如果是阈值机制，结构改变比例应当在某个 P 附近从接近 0 跳到接近 1；如果是线性机制，应当平缓爬升。")
    # 拟合 logistic 的斜率作为陡峭度
    from numpy.linalg import lstsq
    xs = long["P"].values.astype(float); ys = (long["A"] >= 4).astype(float).values
    # 简单：找使分类准确率最高的切点
    best = max(range(0, 11), key=lambda c: ((xs >= c) == (ys == 1)).mean())
    acc = ((xs >= best) == (ys == 1)).mean()
    say()
    say("- 用单一切点 P ≥ %d 预测“是否结构改变”，准确率 %.1f%%（随机基线 %.1f%%）。" % (best, 100 * acc, 100 * max(ys.mean(), 1 - ys.mean())))
    say()
    S["c1"]["step"] = {"cut": int(best), "acc": float(acc), "struct_by_P": {int(k): float(v) for k, v in st.items()}}

    # ---- 结论 2 ----
    say("## 三、结论 2：定向切边")
    say()
    blk = dv["Q25"] == "A"
    rows = []
    for _, r in dv.iterrows():
        b, f = set(r["Q26_list"]), set(r["Q23_list"])
        for i, m in enumerate(r["members"], 1):
            rows.append({"trial": r["trial"], "dist": abs(r["opinion"] - m["opinion"]) / 100, "blocked": i in b,
                         "followed": i in f, "blocker": r["Q25"] == "A" and len(b) > 0, "level": r["level"]})
    mt = pd.DataFrame(rows)
    mb = mt[mt["blocker"]]
    within = mb.groupby("trial").apply(lambda g: g.loc[g["blocked"], "dist"].mean() - g.loc[~g["blocked"], "dist"].mean()).dropna()
    say("- 屏蔽率 %.1f%%（三档终态：%s）。" % (100 * blk.mean(), " / ".join("%.0f%%" % (100 * blk[dv["level"] == k].mean()) for k in LEVELS)))
    say("- 被屏蔽者距离 %.3f vs 未屏蔽 %.3f（Mann-Whitney p = %.2g）；屏蔽者内部 %.0f%% 方向为正（Wilcoxon p = %.2g）。" %
        (mb.loc[mb["blocked"], "dist"].mean(), mb.loc[~mb["blocked"], "dist"].mean(),
         stats.mannwhitneyu(mb.loc[mb["blocked"], "dist"], mb.loc[~mb["blocked"], "dist"], alternative="greater")[1],
         100 * (within > 0).mean(), stats.wilcoxon(within, alternative="greater")[1]))
    say("- 被关注者距离 %.3f vs 未关注 %.3f（p = %.2g）。" %
        (mt.loc[mt["followed"], "dist"].mean(), mt.loc[~mt["followed"], "dist"].mean(),
         stats.mannwhitneyu(mt.loc[mt["followed"], "dist"], mt.loc[~mt["followed"], "dist"], alternative="less")[1]))
    cnt = Counter(l for s in dv.loc[blk, "Q27_set"] for l in s)
    names = {"A": "观点差距", "B": "语气", "C": "氛围", "D": "习惯不屏蔽", "E": "其他"}
    say("- 屏蔽原因：" + "，".join("%s %.0f%%" % (names[k], 100 * cnt.get(k, 0) / blk.sum()) for k in "ABCE"))
    # 阶梯里第 5 周动作 4/5 与后面 Q25 的一致性
    say("- 一致性：第 5 周选“屏蔽某几人”的人里，Q25 也答“会屏蔽”的比例 %.0f%%。" %
        (100 * (dv.loc[dv["A5"] == 4, "Q25"] == "A").mean()))
    say()
    S["c2"] = {"block_rate": float(blk.mean()), "dist_blocked": float(mb.loc[mb["blocked"], "dist"].mean()),
               "dist_unblocked": float(mb.loc[~mb["blocked"], "dist"].mean()), "within_pos": float((within > 0).mean()),
               "dist_followed": float(mt.loc[mt["followed"], "dist"].mean())}

    # ---- 结论 3 ----
    say("## 四、结论 3：减压阀")
    say()
    delta = dv["Q32"] - dv["Q19"]
    tt = stats.ttest_rel(dv["Q32"], dv["Q19"])
    say("- 分裂前（第 5 周后舒适度 Q19）%.2f → 分裂后小群 %.2f，提升 %.2f，配对 t p = %.2g，d = %.2f；%.0f%% 的人上升。" %
        (dv["Q19"].mean(), dv["Q32"].mean(), delta.mean(), tt[1], delta.mean() / delta.std(ddof=1), 100 * (delta > 0).mean()))
    say("- 三档终态的提升：%s。" % " / ".join("%s %.2f" % (LZH[k], delta[dv["level"] == k].mean()) for k in LEVELS))
    gl = dv["Q34"].mean() / dv["Q36"].mean()
    say("- 整体评价 %.2f vs 小群内部 %.2f，G/L = %.3f，配对 t p = %.2g。" %
        (dv["Q34"].mean(), dv["Q36"].mean(), gl, stats.ttest_rel(dv["Q36"], dv["Q34"])[1]))
    chB = dv["Q28"] == "B"
    say("- 选小而一致的群 %.1f%%；各人格：%s。" % (100 * chB.mean(), "，".join("%s %.0f%%" % (PZH[p], 100 * chB[dv["persona"] == p].mean()) for p in PERSONAS)))
    say("- 干净问卷（n = %d）：提升 %.2f，G/L = %.3f。" % (len(dcc), (dcc["Q32"] - dcc["Q19"]).mean(), dcc["Q34"].mean() / dcc["Q36"].mean()))
    say()
    S["c3"] = {"before": float(dv["Q19"].mean()), "after": float(dv["Q32"].mean()), "delta": float(delta.mean()),
               "d": float(delta.mean() / delta.std(ddof=1)), "GL": float(gl), "chooseB": float(chB.mean())}

    # ---- 图 ----
    fig_traj(dv)
    fig_threshold_dist(dv, long)
    (RES / "analysis_report_v4.md").write_text("\n".join(R), encoding="utf-8")
    json.dump(S, open(RES / "summary_v4.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    out = dv.drop(columns=["members", "stage_var"]).copy()
    for c in ("Q23_list", "Q26_list", "Q27_set"):
        out[c] = out[c].apply(lambda v: ",".join(map(str, v)))
    out.to_csv(RES / "trajectories_v4.csv", index=False, encoding="utf-8-sig")
    print("\n报告:", RES / "analysis_report_v4.md")


def fig_traj(dv):
    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 62 * MM))
    weeks = np.arange(1, 6)
    # a: mean P and share of structural action by level
    ax = axes[0]
    for k in LEVELS:
        s = dv[dv["level"] == k]
        P = [s["P%d" % i].mean() for i in weeks]
        e = [sem(s["P%d" % i]) for i in weeks]
        ax.plot(weeks, P, "-", color=LCOL[k], lw=1)
        errorbar_I(ax, weeks, P, e, LCOL[k], "o", LEN[k])
    ax.set_xlabel("Week"); ax.set_ylabel("Discomfort (0-10)"); ax.set_ylim(0, 10); ax.set_xticks(weeks)
    ax.legend(loc="lower right", fontsize=6)
    panel_label(ax, "a", x=-0.25)
    ax = axes[1]
    for k in LEVELS:
        s = dv[dv["level"] == k]
        rate = [100 * (s["A%d" % i] >= 4).mean() for i in weeks]
        ci = [wilson((s["A%d" % i] >= 4).sum(), len(s)) for i in weeks]
        ax.fill_between(weeks, [100 * c[1] for c in ci], [100 * c[2] for c in ci], color=LCOL[k], alpha=FILL_ALPHA, lw=0)
        ax.plot(weeks, rate, "o-", color=LCOL[k], lw=1, label=LEN[k])
    inv = [100 * (dv["A%d" % i] <= 2).mean() for i in weeks]
    ax.plot(weeks, inv, "s--", color=GRAY, lw=1, label="Invisible (A ≤ 2), all")
    ax.set_xlabel("Week"); ax.set_ylabel("Block or leave, A ≥ 4 (%)"); ax.set_ylim(0, 100); ax.set_xticks(weeks)
    ax.legend(loc="upper left", fontsize=5.5)
    panel_label(ax, "b", x=-0.25)
    # c: individual trajectories sample colored by type
    ax = axes[2]
    rng = np.random.default_rng(1)
    cols = {"threshold": RED, "gradual": BLUE, "untriggered": GRAY}
    for typ in ("untriggered", "gradual", "threshold"):
        s = dv[dv["traj_type"] == typ]
        pick = s.sample(min(25, len(s)), random_state=1)
        for _, r in pick.iterrows():
            A = [r["A%d" % i] + rng.normal(0, 0.06) for i in weeks]
            ax.plot(weeks + rng.normal(0, 0.05, 5), A, color=cols[typ], lw=0.6, alpha=0.5)
    ax.set_xlabel("Week"); ax.set_ylabel("Action (1 nothing … 5 leave)"); ax.set_xticks(weeks); ax.set_ylim(0.7, 5.3)
    ax.axhspan(3.5, 5.3, color=RED, alpha=0.05, lw=0)
    ax.text(1.05, 5.1, "structural change", fontsize=6, color=INK2, va="top")
    tc = dv["traj_type"].value_counts()
    ax.legend(handles=[Line2D([], [], color=cols[k], lw=1.2, label="%s (%d%%)" % (n, round(100 * tc.get(k, 0) / len(dv))))
                       for k, n in (("threshold", "Threshold"), ("gradual", "Gradual"), ("untriggered", "Untriggered"))],
              loc="lower right", fontsize=6)
    panel_label(ax, "c", x=-0.25)
    fig.tight_layout(w_pad=2)
    save(fig, str(FIG / "fig1_trajectories")); plt.close(fig)


def fig_threshold_dist(dv, long):
    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 62 * MM))
    ax = axes[0]
    st = long.groupby("P")["A"].apply(lambda s: 100 * (s >= 4).mean())
    n = long.groupby("P")["A"].count()
    ax.plot(st.index, st.values, "o-", color=BLUE, lw=1.2)
    for p_, v in st.items():
        ax.text(p_, v + 4, "n=%d" % n[p_], ha="center", fontsize=5, color=INK2)
    ax.set_xlabel("Discomfort at that week (0-10)"); ax.set_ylabel("Block or leave at that week (%)")
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(0, 105); ax.set_xticks(range(0, 11))
    panel_label(ax, "a", x=-0.25)
    ax = axes[1]
    thr = dv["threshold_P"].dropna()
    vals = np.arange(0, 11)
    ax.bar(vals, [100 * (thr == v).mean() for v in vals], color=BLUE, width=0.7)
    ax.axvline(thr.median(), color=RED, lw=0.9, ls="--")
    ax.text(thr.median() + 0.15, ax.get_ylim()[1] * 0.95 if False else 38, "median = %.0f" % thr.median(), fontsize=6)
    ax.set_xlabel("Discomfort when first blocking/leaving"); ax.set_ylabel("Share of triggered respondents (%)")
    ax.set_xticks(vals); ax.set_ylim(0, 45); ax.grid(axis="x", visible=False)
    panel_label(ax, "b", x=-0.25)
    ax = axes[2]
    x = np.arange(len(PERSONAS)); w = 0.55
    for i, p in enumerate(PERSONAS):
        s = dv[dv["persona"] == p]
        fw = s["first_action_week"].dropna()
        ax.errorbar(i, fw.mean(), yerr=ci95(fw), fmt="none", ecolor=COLOR[p], elinewidth=0.8, capsize=2)
        ax.plot(i, fw.mean(), "o", color=COLOR[p], ms=5)
        ax.text(i, 0.35, "%.0f%%\ntriggered" % (100 * s["first_action_week"].notna().mean()), ha="center", fontsize=5.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([PERSONA_NAME_EN[p] for p in PERSONAS], fontsize=6)
    ax.set_ylabel("Week of first block/leave (mean, 95% CI)"); ax.set_ylim(0, 5.5)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "c", x=-0.25)
    fig.tight_layout(w_pad=2)
    save(fig, str(FIG / "fig2_threshold")); plt.close(fig)


if __name__ == "__main__":
    main()
