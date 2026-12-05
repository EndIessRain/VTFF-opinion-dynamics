# -*- coding: utf-8 -*-
"""Statistics for Supplementary Note 11 (scenario-based behavioural experiment), batch 5.

Three samples, analysed with the same code:
  H  human participants: questionnaire export (55 responses), exclusion rules of the
     main text (completion time < 180 s, attention-check item 24, item 21 off by two
     categories or more); 300 s as a robustness check
  N  AI participants, new batch (2026-10-25): 200 questionnaires that all used the
     materials of the human questionnaire (extreme level, version 0); same exclusion
     rules; 100 drawn at random (random_state 20260929)
  O  AI participants, original v4 batch: valid extreme-level questionnaires (five
     versions of the group), 100 drawn at random (random_state 20260929); used in the
     main text up to 2026-10-25

Every item of the 37-item questionnaire is tabulated. Participant-level tests follow
the main text (two-sided Wilcoxon signed-rank test for blocking targets;
paired t-test for comfort before and after the split).
Personal fields of the export (IP address, submission time, source) are not included.

Run from the repository root:  python scripts/paper_stats/stats_batch5.py
Output: results/paper_stats/stats_batch5.txt, survey_items.csv, survey_weekly.csv
"""
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

np.set_printoptions(legacy="1.25")  # NumPy scalars print as plain numbers in the text output

REPO =os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SV = os.path.join(REPO, "scripts", "experiments", "survey_validation")
sys.path.insert(0, SV)
import analyze_results_v4 as A  # noqa: E402  (to_int, to_letter, to_members, screen)

# questionnaire export without the personal fields (IP address, submission time, source)
CSV = os.path.join(REPO, "data", "survey", "human_responses_anonymized.csv")
KEY = os.path.join(SV, "results_v4", "人类问卷", "答案钥匙_V4_极端.txt")
NEW = os.path.join(SV, "results_v4_variant0", "survey_results_v4_variant0.json")
OLD = os.path.join(SV, "results_v4", "survey_results_v4.json")
SEED, N_AI = 20260929, 100
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "results", "paper_stats")
os.makedirs(OUT, exist_ok=True)
if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
lines = []


def say(s=""):
    lines.append(s)
    print(s)


LET = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
CAT = [1, 2, 3, 4, 5, 21, 22, 24, 25, 28, 29, 33]          # single choice, letters for AI
SCALE = {6: 5, 8: 5, 19: 7, 20: 7, 30: 7, 31: 7, 32: 7, 34: 7, 35: 7, 36: 7, 37: 5}
NOPT = {1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 21: 4, 22: 3, 24: 4, 25: 2, 28: 2, 29: 5, 33: 4}


# ---------------------------------------------------------------------------
# loaders: one row per participant, items coded as option numbers (1 = first option)
# ---------------------------------------------------------------------------
def load_key():
    t = open(KEY, encoding="utf-8").read()
    mem = [{"name": a, "opinion": int(b), "stance": c} for a, b, c in re.findall(r"(成员\d+)\t(\d+)\t(\S+)\t", t)]
    return mem, re.search(r"Q21 正确答案：(\w)", t).group(1)


def load_human(fast):
    raw = pd.read_csv(CSV, encoding="utf-8-sig")
    mem, exp = load_key()

    def c(n):
        return [x for x in raw.columns if str(x).startswith("%d、" % n)]
    rows = []
    for _, r in raw.iterrows():
        row = {"seconds": float(str(r["所用时间"]).replace("秒", "")), "members": mem, "exp_q21": exp,
               "opinion": float(r[c(7)[0]])}
        for i, q in enumerate((9, 11, 13, 15, 17)):
            row["P%d" % (i + 1)] = int(r[c(q)[0]]) - 1
        for i, q in enumerate((10, 12, 14, 16, 18)):
            row["A%d" % (i + 1)] = int(r[c(q)[0]])
        for q in CAT + list(SCALE):
            row["Q%d" % q] = int(r[c(q)[0]])
        row["Q7"] = float(r[c(7)[0]])
        row["Q23_list"] = A.to_members(r[c(23)[0]])
        row["Q26_list"] = A.to_members(r[c(26)[0]]) if row["Q25"] == 1 else []
        for k, col in enumerate(c(27), 1):
            row["Q27_%d" % k] = int(r[col])
        rows.append(row)
    h = pd.DataFrame(rows)
    idx = {"A": 1, "B": 2, "C": 3, "D": 4}
    h["ex_fast"] = h.seconds < fast
    h["ex_attention"] = h.Q24 != 3
    h["ex_q21"] = (h.Q21 - h.exp_q21.map(idx)).abs() >= 2
    h["excluded"] = h[["ex_fast", "ex_attention", "ex_q21"]].any(axis=1)
    return h


def load_ai(path, extreme_only):
    d = json.load(open(path, encoding="utf-8"))
    rows = []
    for r in d["results"]:
        if not r["ok"]:
            continue
        a = r["answers"]
        row = {"trial": r["trial_id"], "persona": r["persona_id"], "opinion": r["assigned_opinion"],
               "level": r["final_level"], "variant": r.get("speech_variant"), "members": r["members"],
               "exp_q21": r["expected_q21"]}
        for i, q in enumerate(("Q9", "Q11", "Q13", "Q15", "Q17")):
            row["P%d" % (i + 1)] = A.to_int(a.get(q), 0, 10)
        for i, q in enumerate(("Q10", "Q12", "Q14", "Q16", "Q18")):
            row["A%d" % (i + 1)] = A.to_int(a.get(q), 1, 5)
        for q in CAT:
            row["Q%d" % q] = LET.get(A.to_letter(a.get("Q%d" % q)), np.nan)
        for q, hi in SCALE.items():
            row["Q%d" % q] = A.to_int(a.get("Q%d" % q), 1, hi)
        row["Q7"] = A.to_int(a.get("Q7"), 0, 100)
        row["Q23_list"] = A.to_members(a.get("Q23"))
        row["Q26_list"] = A.to_members(a.get("Q26")) if row["Q25"] == 1 else []
        sel = set(re.findall(r"[A-E]", str(a.get("Q27", "")).upper()))
        for k, L in enumerate("ABCDE", 1):
            row["Q27_%d" % k] = int(L in sel)
        rows.append(row)
    df = pd.DataFrame(rows)
    # screening rules of analyze_results_v4.screen() (letters needed for Q21/Q24)
    tmp = df.copy()
    inv = {v: k for k, v in LET.items()}
    for q in ("Q21", "Q24"):
        tmp[q] = tmp[q].map(inv)
    for q in ("Q30", "Q31"):
        tmp[q] = tmp[q]
    tmp["Q23_list"], tmp["Q26_list"] = df.Q23_list, df.Q26_list
    A.screen(tmp)
    for c in ["exclude_instruction", "exclude_q21", "exclude_incomplete", "excluded"]:
        df[c] = tmp[c]
    if extreme_only:
        df = df[df.level == "extreme"]
    return d["metadata"], df


# ---------------------------------------------------------------------------
# analyses
# ---------------------------------------------------------------------------
def ci_mean(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return m, m - h, m + h


def target_diffs(d, listcol, flag):
    diffs = []
    for _, r in d.iterrows():
        s = set(r[listcol])
        if (flag is None or r[flag] == 1) and s:
            dist = np.array([abs(r["opinion"] - m["opinion"]) / 100 for m in r["members"]])
            mask = np.array([i in s for i in range(1, len(r["members"]) + 1)])
            if mask.any() and (~mask).any():
                diffs.append((dist[mask].mean() - dist[~mask].mean(), dist[mask].mean(), dist[~mask].mean()))
    return np.array(diffs).reshape(-1, 3)


def pooled_dist(d, listcol, flag):
    rows = []
    for _, r in d.iterrows():
        s = set(r[listcol])
        if (flag is None or r[flag] == 1) and s:
            for i, m in enumerate(r["members"], 1):
                rows.append((abs(r["opinion"] - m["opinion"]) / 100, i in s))
    x = pd.DataFrame(rows, columns=["dist", "sel"])
    return x[x.sel].dist.mean(), x[~x.sel].dist.mean()


def describe_targets(d, listcol, flag, label):
    t = target_diffs(d, listcol, flag)
    out = {f"{label}_n": len(t)}
    if len(t):
        b, u = pooled_dist(d, listcol, flag)
        out[f"{label}_pooled_selected"] = round(b, 2)
        out[f"{label}_pooled_unselected"] = round(u, 2)
    if len(t) >= 2:
        m, lo, hi = ci_mean(t[:, 0])
        out.update({f"{label}_mean_diff": round(m, 3), f"{label}_ci": (round(lo, 3), round(hi, 3)),
                    f"{label}_n_positive": int((t[:, 0] > 0).sum()),
                    f"{label}_wilcoxon_p": float(stats.wilcoxon(t[:, 0])[1])})
    return out


def mean_dist(r):
    return np.mean([abs(r["opinion"] - m["opinion"]) / 100 for m in r["members"]])


def analyse(d, name):
    n = len(d)
    res = {"sample": name, "n": n}
    weekly = []
    for i in range(1, 6):
        p, a = d["P%d" % i], d["A%d" % i]
        m, lo, hi = ci_mean(p)
        row = {"sample": name, "week": i, "discomfort_mean": m, "discomfort_sd": p.std(ddof=1),
               "ci_lo": lo, "ci_hi": hi}
        for k in range(1, 6):
            row["action_%d" % k] = int((a == k).sum())
        weekly.append(row)
    soft = []
    for _, r in d.iterrows():
        a = [r["A%d" % i] for i in range(1, 6)]
        mu = next((i for i, x in enumerate(a) if x == 3), None)
        bl = next((i for i, x in enumerate(a) if x >= 4), None)
        if mu is not None and bl is not None:
            soft.append(mu < bl)
    res["muted_and_blocked"] = len(soft)
    res["muted_first"] = int(np.sum(soft))
    res["ever_block_or_leave"] = int((d[["A%d" % i for i in range(1, 6)]] >= 4).any(axis=1).sum())
    res["ever_mute"] = int((d[["A%d" % i for i in range(1, 6)]] == 3).any(axis=1).sum())
    res["block_yes_Q25"] = int((d.Q25 == 1).sum())
    res.update(describe_targets(d, "Q26_list", "Q25", "block"))
    res.update(describe_targets(d, "Q23_list", None, "follow"))
    res["follow_any"] = int(d.Q23_list.apply(len).gt(0).sum())
    res["follow_and_block_overlap"] = int(sum(len(set(a) & set(b)) > 0 for a, b in zip(d.Q23_list, d.Q26_list)))
    delta = (d.Q32 - d.Q19).to_numpy(float)
    m, lo, hi = ci_mean(delta)
    tt = stats.ttest_rel(d.Q32, d.Q19)
    res.update({"Q19_mean": d.Q19.mean(), "Q32_mean": d.Q32.mean(), "comfort_diff": m, "comfort_ci": (lo, hi),
                "comfort_t": float(tt[0]), "comfort_df": n - 1, "comfort_p": float(tt[1]),
                "comfort_dz": m / delta.std(ddof=1), "more_comfortable": int((delta > 0).sum()),
                "less_comfortable": int((delta < 0).sum())})
    md = d.apply(mean_dist, axis=1)
    rho = stats.spearmanr(md, delta)
    res["rho_distance_comfortgain"] = (round(float(rho[0]), 2), float(rho[1]))
    rho2 = stats.spearmanr(md, (d.Q33 == 1).astype(int))
    res["rho_distance_speakmore"] = (round(float(rho2[0]), 2), float(rho2[1]))
    res["Q7_mean_sd_median"] = (round(d.Q7.mean(), 1), round(d.Q7.std(ddof=1), 1), float(d.Q7.median()))
    res["mean_distance_to_members"] = round(md.mean(), 3)
    return res, weekly


def item_table(samples):
    rows = []
    for q in sorted(CAT + list(SCALE)):
        k = NOPT.get(q, SCALE.get(q))
        for opt in range(1, k + 1):
            row = {"item": q, "option": opt}
            for name, d in samples:
                row[name] = int((d["Q%d" % q] == opt).sum())
            rows.append(row)
    for opt in range(1, 6):
        row = {"item": 27, "option": opt}
        for name, d in samples:
            row[name] = int(d["Q27_%d" % opt].sum())
        rows.append(row)
    for wk in range(1, 6):
        for opt in range(0, 11):
            row = {"item": 7 + 2 * wk, "option": opt}
            for name, d in samples:
                row[name] = int((d["P%d" % wk] == opt).sum())
            rows.append(row)
        for opt in range(1, 6):
            row = {"item": 8 + 2 * wk, "option": opt}
            for name, d in samples:
                row[name] = int((d["A%d" % wk] == opt).sum())
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["item", "option"])


def fmt(res):
    out = []
    for k, v in res.items():
        if isinstance(v, float):
            v = f"{v:.3g}" if abs(v) < 1e-3 else f"{v:.3f}"
        elif isinstance(v, tuple):
            v = tuple(f"{x:.3g}" if isinstance(x, float) and abs(x) < 1e-3 else
                      (round(x, 3) if isinstance(x, float) else x) for x in v)
        out.append(f"  {k}: {v}")
    return "\n".join(out)


def main():
    h_all = load_human(180)
    hv = h_all[~h_all.excluded].copy()
    say(f"Human: {len(h_all)} responses; excluded fast {int(h_all.ex_fast.sum())}, attention "
        f"{int(h_all.ex_attention.sum())}, item 21 {int(h_all.ex_q21.sum())}; retained {len(hv)}")
    say(f"  completion time of retained: median {hv.seconds.median():.0f} s, range {hv.seconds.min():.0f}-{hv.seconds.max():.0f} s")

    meta_n, n_all = load_ai(NEW, extreme_only=False)
    nv = n_all[~n_all.excluded]
    say(f"AI new batch: model {meta_n['model']}, temperature {meta_n['temperature']}, generated {meta_n['timestamp'][:10]}; "
        f"{len(n_all)} questionnaires (variant {sorted(n_all.variant.unique())}), excluded attention "
        f"{int(n_all.exclude_instruction.sum())}, item 21 {int(n_all.exclude_q21.sum())}, incomplete "
        f"{int(n_all.exclude_incomplete.sum())}; valid {len(nv)}; personas of valid "
        f"{nv.persona.value_counts().to_dict()}")
    ns = nv.sample(n=N_AI, random_state=SEED)
    say(f"  drawn {len(ns)}; personas {ns.persona.value_counts().to_dict()}")

    meta_o, o_all = load_ai(OLD, extreme_only=True)
    ov = o_all[~o_all.excluded]
    os_ = ov.sample(n=N_AI, random_state=SEED)
    say(f"AI original batch (extreme level): {len(o_all)} questionnaires, valid {len(ov)}; drawn {len(os_)}; "
        f"versions in sample {os_.variant.value_counts().sort_index().to_dict()}")
    say()

    samples = [("human", hv), ("ai_new", ns), ("ai_old", os_)]
    weekly_all = []
    for name, d in samples:
        res, wk = analyse(d, name)
        weekly_all += wk
        say(f"## {name}")
        say(fmt(res))
        w = pd.DataFrame(wk)
        say(w.drop(columns="sample").round(2).to_string(index=False))
        say()
    h300 = load_human(300)
    hv300 = h300[~h300.excluded]
    res, wk = analyse(hv300, "human_300s")
    say(f"## human, 300 s threshold (excluded fast {int(h300.ex_fast.sum())}, attention "
        f"{int(h300.ex_attention.sum())}, item 21 {int(h300.ex_q21.sum())})")
    say(fmt(res))
    say(pd.DataFrame(wk).drop(columns="sample").round(2).to_string(index=False))

    items = item_table(samples)
    items.to_csv(os.path.join(OUT, "survey_items.csv"), index=False)
    pd.DataFrame(weekly_all).to_csv(os.path.join(OUT, "survey_weekly.csv"), index=False)
    open(os.path.join(OUT, "stats_batch5.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
