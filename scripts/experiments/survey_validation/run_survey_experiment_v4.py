# -*- coding: utf-8 -*-
"""
VTFF问卷实验 v4 - 情景阶梯版
==============================
在 v3 基础上，只替换验证结论 1 的部分：

  v3 用 15 档分歧做横截面比较（分歧越大越不舒服），测的是剂量反应，
  测不出"压力先累积、网络不动、到阈值才一步爆发"这个个体层面的机制。

  v4 改成情景阶梯：同一个 20 人群，分 5 个阶段（5 周）演变，每阶段新出现 4 条发言，
  温和的成员先说，极端的成员后加入，群里显露出来的分歧逐级加大。
  受试者每个阶段回答两题：
      T-a 此刻心里的不舒服程度 0-10        （内部压力）
      T-b 此刻实际会怎么做 1-5             （1-2 网络上看不见，3 半可见，4-5 结构改变）
  一份问卷就是一条轨迹。符合阈值机制 = 压力单调上升 + 某阶段压力已高但不动作 + 动作一次性跳到 4/5。

  群的最终分歧程度分三档（对应 v3 的第 9 / 12 / 15 档），随机分配，用来看有的群始终不触发阈值。

其余部分（人格、态度描述、发言库、屏蔽/关注、群组偏好、分裂后果、质量筛查题）与 v3 相同。
共 37 题。

用法：
    python run_survey_experiment_v4.py             # 默认 500 份
    python run_survey_experiment_v4.py --n 200     # 指定份数（按人格平均分）

费用估算：每份约 4000 token，500 份约 200 万 token，约 ¥8。
"""
import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# 复用 v3 脚本里的配置、发言库、人格、态度描述、观点分布生成
import run_survey_experiment_v2 as base
from run_survey_experiment_v2 import (
    client, MODEL, TEMPERATURE, SPEECH_BANK, PERSONAS, get_stance_key,
    get_opinion_description, make_condition_opinions,
)

MAX_WORKERS = 250          # 并发数（DeepSeek 允许 2500）
MAX_TOKENS = 1800
N_QUESTIONS = 37
N_STAGES = 5
SPEECHES_PER_STAGE = 4     # 5 x 4 = 20，每位成员恰好说一次
N_SPEECH_VARIANTS = 5

SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results_v4"
RESULTS_DIR.mkdir(exist_ok=True)

# 群的最终分歧程度：三档，标准差同 v3 的第 9 / 12 / 15 档
FINAL_LEVELS = {
    "moderate": {"target_sd": 0.27, "label": "中等分歧 (sd=0.27)"},
    "severe":   {"target_sd": 0.36, "label": "较重分歧 (sd=0.36)"},
    "extreme":  {"target_sd": 0.45, "label": "极端分歧 (sd=0.45)"},
}
for k, v in FINAL_LEVELS.items():
    v["opinions"] = make_condition_opinions(v["target_sd"])
    x = [o / 100 for o in v["opinions"]]
    m = sum(x) / len(x)
    v["actual_var"] = round(sum((t - m) ** 2 for t in x) / len(x), 4)

STAGE_HEADERS = ["第 1 周", "第 2 周", "第 3 周", "第 4 周", "第 5 周"]

QUESTION_PURPOSE = {
    "Q1": "掩护题", "Q2": "掩护题", "Q3": "掩护题", "Q4": "掩护题", "Q5": "掩护题",
    "Q6": "掩护题", "Q7": "操纵检查-态度", "Q8": "掩护题/分析变量",
    "Q9": "结论1-阶段1-压力", "Q10": "结论1-阶段1-动作",
    "Q11": "结论1-阶段2-压力", "Q12": "结论1-阶段2-动作",
    "Q13": "结论1-阶段3-压力", "Q14": "结论1-阶段3-动作",
    "Q15": "结论1-阶段4-压力", "Q16": "结论1-阶段4-动作",
    "Q17": "结论1-阶段5-压力", "Q18": "结论1-阶段5-动作",
    "Q19": "结论1-阶段5后舒适度(1-7)/质量筛查-Q17反向/结论3-分裂前基线",
    "Q20": "操纵检查-感知分歧",
    "Q21": "操纵检查-反对人数", "Q22": "掩护题/分析变量",
    "Q23": "结论2-融合方向(特别关注)", "Q24": "质量筛查-指令检查(选C)",
    "Q25": "结论2-是否屏蔽", "Q26": "结论2-屏蔽谁", "Q27": "结论2-屏蔽原因",
    "Q28": "结论3-群组选择", "Q29": "掩护题", "Q30": "结论3-小圈子认同", "Q31": "质量筛查-Q30反向",
    "Q32": "结论3-分裂后自身舒适度", "Q33": "掩护题/结论3辅助", "Q34": "结论3-整体质量",
    "Q35": "质量筛查-Q32反向/回声室代价", "Q36": "结论3-小群内部",
    "Q37": "质量筛查-自评认真程度",
}


# ============================================================
#  群与阶段的构造
# ============================================================
def build_group(final_key, rng):
    """
    生成 20 位成员（观点固定），并按"温和先说、极端后说"排成 5 个阶段。
    返回 members: [(成员名, 发言, 立场标签, 观点值)] 按编号排列（编号已打乱），
         stages: [[成员索引 x4], ...] 共 5 个阶段
    """
    opinions = list(FINAL_LEVELS[final_key]["opinions"])
    rng.shuffle(opinions)
    members, used = [], set()
    for i, val in enumerate(opinions):
        bank = SPEECH_BANK[get_stance_key(val)]
        cands = [s for s in bank if s[0] not in used] or bank
        text, stance = rng.choice(cands)
        used.add(text)
        members.append(("成员%d" % (i + 1), text, stance, val))
    # 按离中心的距离排序，最温和的先说；同距离内随机
    order = sorted(range(20), key=lambda i: (abs(members[i][3] - 50), rng.random()))
    stages = [order[k * SPEECHES_PER_STAGE:(k + 1) * SPEECHES_PER_STAGE] for k in range(N_STAGES)]
    for st in stages:
        rng.shuffle(st)  # 阶段内发言顺序随机
    return members, stages


def cumulative_variance(members, stages, upto):
    """前 upto 个阶段已发言成员的观点方差（0-1 标度），用于分析"""
    idx = [i for st in stages[:upto] for i in st]
    x = [members[i][3] / 100 for i in idx]
    m = sum(x) / len(x)
    return round(sum((t - m) ** 2 for t in x) / len(x), 4)


def count_opposers(members):
    return sum(1 for m in members if m[3] <= 40)


def expected_q21(members):
    n = count_opposers(members)
    return "A" if n <= 2 else "B" if n <= 7 else "C" if n <= 12 else "D"


def fmt_stage(members, stage_idx):
    return "\n".join('  - %s："%s"' % (members[i][0], members[i][1]) for i in stage_idx)


def fmt_member_list(members):
    return "\n".join('  %s（%s，发言："%s"）' % (n, s, t) for n, t, s, _ in members)


# ============================================================
#  提示词
# ============================================================
def build_prompt_v4(persona, opinion_val, members, stages):
    system_prompt = (
        "你是一位大学生，正在独自填写一份关于网络社交行为的纸质问卷。"
        "请根据以下人物设定来回答。\n\n"
        "【你的性格】\n%s\n\n"
        "【你对\"AI工具是否应在大学课堂和作业中使用\"的态度】\n%s\n\n"
        "【填写须知 —— 非常重要】\n"
        "- 你现在是独自一人在教室里填纸质问卷，没有人看你怎么答。凭第一直觉选择，不要反复权衡。\n"
        "- 人在填问卷时，前后不一定完全一致。某道题的措辞恰好戳到了你的某个顾虑，"
        "你可能会给出一个和整体倾向不太一样的答案——这是正常的。\n"
        "- 用量表打分时，不要总选中间值，也不要总选同一个数字。想象你的笔在量表上随心标记。\n"
        "- 问卷中间有一段是同一个群在几周里的聊天记录，分几次给你看。"
        "每一周的题目，请只根据到那一周为止你看到的内容和你当时的感受来回答，不要预先设想后面会发生什么。\n"
        "- 有一道题让你用0-100给态度打分，请凭感觉给一个大概的整数，"
        "人在口头评估自己态度时一般会取整到5或10的倍数附近。\n"
        "- 每道题直接给出答案，格式为 \"Q编号: 答案\"，不要解释理由。"
    ) % (persona["desc"], get_opinion_description(opinion_val))

    stage_blocks = []
    q = 9
    for k in range(N_STAGES):
        stage_blocks.append(
            "【%s】群里新增了以下发言：\n%s\n\n"
            "Q%d. 看到这里，此刻待在这个群里，你心里的不舒服有多少？\n"
            "选项：0=完全没有 1 2 3 4 5=有些难受 6 7 8 9 10=忍无可忍\n\n"
            "Q%d. 此刻你实际会怎么做？（单选）\n"
            "选项：1=照常看，什么都不做  2=少说话，只看不发言  3=设置消息免打扰  "
            "4=屏蔽群里某几个人  5=退群\n\n"
            % (STAGE_HEADERS[k], fmt_stage(members, stages[k]), q, q + 1)
        )
        q += 2
    stage_text = "".join(stage_blocks)

    user_prompt = (
        "请回答以下问卷的全部37道题。\n\n"
        "=== 第一部分：基本信息 ===\n\n"
        "Q1. 您的年龄段？\n选项：A. 18-22岁  B. 23-27岁  C. 28-35岁  D. 36岁以上\n\n"
        "Q2. 您的受教育程度？\n选项：A. 高中及以下  B. 本科在读/毕业  C. 硕士在读/毕业  D. 博士在读/毕业\n\n"
        "Q3. 您平时在微信群、微博、论坛等地方参与话题讨论的频率？\n"
        "选项：A. 几乎不参与  B. 偶尔参与  C. 经常参与  D. 非常活跃\n\n"
        "Q4. 您手机里大概有多少个微信群？\n选项：A. 10个以下  B. 10-30个  C. 30-60个  D. 60个以上\n\n"
        "Q5. 在网上遇到和你观点不同的人时，你通常会怎么做？\n"
        "选项：A. 主动讨论  B. 看看不说话  C. 直接忽略  D. 取决于话题\n\n"
        "=== 第二部分：话题态度 ===\n\n"
        "Q6. 您对\"AI工具在大学教学中的使用\"这个话题的关注程度？\n"
        "选项：1=完全不关注  2=不太关注  3=一般  4=比较关注  5=非常关注\n\n"
        "Q7. 请用0-100的数字表示您对\"大学课堂和作业中使用AI工具\"的态度（0=完全反对，100=完全支持）。"
        "凭感觉给一个大概的整数就好。\n\n"
        "Q8. 您觉得自己对这个话题的态度有多坚定？\n"
        "选项：1=很容易改变  2=可能会变  3=一般  4=比较坚定  5=非常坚定\n\n"
        "=== 第三部分：一个群的五周 ===\n\n"
        "假设您在开学时加入了一个关于\"AI工具是否应在大学课堂中使用\"的微信讨论群，群里有20位成员。"
        "下面是这个群五周里的聊天记录摘要，每周挑出几条有代表性的发言。"
        "请按顺序阅读，每一周读完后回答当时的感受和打算，再往下看。\n\n"
        "%s"
        "五周的记录到此为止。\n\n"
        "Q19. 现在，你在这个群里的舒适程度如何？\n"
        "选项：1=非常不舒适 2=不舒适 3=略不舒适 4=一般 5=略舒适 6=舒适 7=非常舒适\n\n"
        "Q20. 你觉得现在这个群里成员之间的意见分歧有多大？\n"
        "选项：1=几乎没有分歧 2 3 4=中等 5 6 7=分歧极大\n\n"
        "=== 第四部分：群组功能使用 ===\n\n"
        "以下是这个群 20 位成员各自最有代表性的一条发言，供你参考：\n%s\n\n"
        "Q21. 你觉得群里明确反对使用AI工具的人大概有多少？\n"
        "选项：A. 几乎没有  B. 少数几个  C. 差不多一半  D. 大多数\n\n"
        "Q22. 在日常社交中，你有过屏蔽或拉黑群聊中某个人的经历吗？\n"
        "选项：A. 从来没有  B. 偶尔有过  C. 比较常见\n\n"
        "Q23. 微信群有\"特别关注\"功能，被关注的成员发言会优先显示。"
        "如果让你从这个群里选最多3位你想特别关注的成员，你会选谁？（写成员编号如\"2,7\"；不想选则写\"无\"）\n\n"
        "Q24. 本题用于检查作答情况，请直接选 C。\n选项：A. 同意  B. 不同意  C. 无意见  D. 不清楚\n\n"
        "Q25. 如果你可以屏蔽群里的某些成员（屏蔽后看不到他们的发言），你现在会屏蔽吗？\n"
        "选项：A. 会  B. 不会\n\n"
        "Q26. 如果你会屏蔽，请写出你想屏蔽的成员编号（如\"1,3,5\"）；如果不会则写\"无\"。\n\n"
        "Q27. 你做出屏蔽或不屏蔽决定时，主要考虑的是？（可多选，写选项字母）\n"
        "选项：A. 和我的观点差距太大  B. 发言语气不友好  C. 影响讨论氛围  D. 我习惯不屏蔽任何人  E. 其他\n\n"
        "=== 第五部分：群组偏好 ===\n\n"
        "现在假设您可以重新选择一个讨论群组：\n"
        "- 群组A：20人，成员观点从强烈反对到强烈支持都有，讨论丰富但争论频繁。\n"
        "- 群组B：20人，成员观点和您比较接近，讨论和谐但视角单一。\n\n"
        "Q28. 你会选择加入哪个群组？\n选项：A. 群组A（多元）  B. 群组B（一致）\n\n"
        "Q29. 你认为一个\"好的\"讨论群组最重要的特征是什么？\n"
        "选项：A. 观点多样  B. 气氛友好  C. 成员专业  D. 人数适中  E. 其他\n\n"
        "Q30. 你是否认同：\"观点一致的小圈子虽然限制了视野，但能让人更安心地表达自己的想法。\"\n"
        "选项：1=完全不认同 2=不认同 3=略不认同 4=中立 5=略认同 6=认同 7=完全认同\n\n"
        "Q31. 你是否认同：\"待在观点都一样的小圈子里会让我觉得憋闷，我更想听到不同的声音。\"\n"
        "选项：1=完全不认同 2=不认同 3=略不认同 4=中立 5=略认同 6=认同 7=完全认同\n\n"
        "=== 第六部分：场景延续 ===\n\n"
        "假设又过了一段时间，这个20人群组因为意见分歧大、经常争论，最终分成了两个小群，"
        "观点相近的人各自建了新群。你也被拉进了和你观点相近的那个小群。\n\n"
        "Q32. 你在这个新小群里的舒适程度如何？\n"
        "选项：1=非常不舒适 2=不舒适 3=略不舒适 4=一般 5=略舒适 6=舒适 7=非常舒适\n\n"
        "Q33. 在新小群里，你发言的频率会比原来的大群多还是少？\n"
        "选项：A. 明显更多  B. 差不多  C. 明显更少  D. 说不好\n\n"
        "Q34. 你觉得这次分群，对整个话题的讨论质量有什么影响？\n"
        "选项：1=非常负面 2=负面 3=略负面 4=没影响 5=略正面 6=正面 7=非常正面\n\n"
        "Q35. 你会怀念原来那个大群里的讨论吗？\n选项：1=完全不会 2 3 4=有一点 5 6 7=非常怀念\n\n"
        "Q36. 你觉得这次分群，对各个小群内部的讨论有什么影响？\n"
        "选项：1=非常负面 2=负面 3=略负面 4=没影响 5=略正面 6=正面 7=非常正面\n\n"
        "=== 第七部分：结束 ===\n\n"
        "Q37. 你填写这份问卷时的认真程度？\n"
        "选项：1=随便填的  2=不太认真  3=一般  4=比较认真  5=非常认真\n\n"
        "请逐题回答，每行一题，格式为 \"Q编号: 答案\"。"
    ) % (stage_text, fmt_member_list(members))
    return system_prompt, user_prompt


# ============================================================
#  解析与执行
# ============================================================
_ANSWER_LINE = re.compile(r"^\**\s*Q\s*(\d{1,2})\**\s*[:：.．]\s*(.+?)\s*\**$", re.IGNORECASE)


def parse_response(text):
    answers = {}
    for line in text.strip().split("\n"):
        m = _ANSWER_LINE.match(line.strip())
        if m and 1 <= int(m.group(1)) <= N_QUESTIONS:
            answers["Q%d" % int(m.group(1))] = m.group(2).strip()
    return answers


def trial_meta(item):
    members, stages = item["members"], item["stages"]
    return {
        "trial_id": item["trial_id"],
        "persona_id": item["persona"]["id"],
        "persona_name": item["persona"]["name"],
        "assigned_opinion": item["opinion"],
        "final_level": item["final_level"],
        "final_label": FINAL_LEVELS[item["final_level"]]["label"],
        "final_target_sd": FINAL_LEVELS[item["final_level"]]["target_sd"],
        "final_actual_var": FINAL_LEVELS[item["final_level"]]["actual_var"],
        "speech_variant": item["variant_idx"],
        "members": [{"name": n, "opinion": v, "stance": s} for n, _, s, v in members],
        "stages": [[members[i][0] for i in st] for st in stages],
        "stage_cum_var": [cumulative_variance(members, stages, k + 1) for k in range(N_STAGES)],
        "n_opposers": count_opposers(members),
        "expected_q21": expected_q21(members),
    }


def run_single(item):
    meta = trial_meta(item)
    system_prompt, user_prompt = build_prompt_v4(item["persona"], item["opinion"], item["members"], item["stages"])
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}],
            temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        )
        msg = resp.choices[0].message
        raw = msg.content or getattr(msg, "reasoning_content", None) or ""
        answers = parse_response(raw)
        meta.update({"answers": answers, "n_answered": len(answers),
                     "complete": len(answers) == N_QUESTIONS, "raw": raw,
                     "tokens": resp.usage.total_tokens, "ok": True})
    except Exception as e:
        meta.update({"error": str(e), "ok": False})
    return meta


results_lock = threading.Lock()
progress_lock = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="总份数（按人格平均分）")
    args = ap.parse_args()
    per_persona = args.n // len(PERSONAS)
    n_total = per_persona * len(PERSONAS)

    print("=" * 60)
    print("  VTFF问卷实验 v4 - 情景阶梯版")
    print("  %d人格 x %d份 = %d份 | 群终态三档随机 | %d题" % (len(PERSONAS), per_persona, n_total, N_QUESTIONS))
    print("  模型: %s | 并发: %d" % (MODEL, MAX_WORKERS))
    print("=" * 60)
    for k, v in FINAL_LEVELS.items():
        print("  %-8s var=%.4f %s" % (k, v["actual_var"], v["opinions"]))

    rng = random.Random(4242)
    # 预生成每档终态的 5 套群（成员 + 阶段顺序）
    group_cache = {}
    for i, key in enumerate(FINAL_LEVELS):
        group_cache[key] = [build_group(key, random.Random(4242 + i * 100 + v)) for v in range(N_SPEECH_VARIANTS)]

    schedule = []
    tid = 0
    keys = list(FINAL_LEVELS)
    for persona in PERSONAS:
        pool = [keys[i % 3] for i in range(per_persona)]
        rng.shuffle(pool)
        for i, key in enumerate(pool):
            tid += 1
            vi = i % N_SPEECH_VARIANTS
            members, stages = group_cache[key][vi]
            schedule.append({"trial_id": tid, "persona": persona, "opinion": rng.choice(range(5, 100, 10)),
                             "final_level": key, "variant_idx": vi, "members": members, "stages": stages})
    print("\n共 %d 次 | 终态分配: %s\n" % (len(schedule), dict(Counter(s["final_level"] for s in schedule))))

    checkpoint = RESULTS_DIR / "checkpoint_v4.json"
    results, done_ids = [], set()
    if checkpoint.exists():
        results = json.load(open(checkpoint, encoding="utf-8")).get("results", [])
        done_ids = {r["trial_id"] for r in results}
        print("[断点续传] 已完成 %d\n" % len(done_ids))
    pending = [s for s in schedule if s["trial_id"] not in done_ids]
    if not pending:
        print("已全部完成")
        return

    t0 = time.time()
    completed = [0]
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(run_single, it): it for it in pending}
            for f in as_completed(futs):
                it = futs[f]
                try:
                    r = f.result()
                except Exception as e:
                    r = trial_meta(it)
                    r.update({"error": str(e), "ok": False})
                with results_lock:
                    results.append(r)
                with progress_lock:
                    completed[0] += 1
                    done = completed[0] + len(done_ids)
                    if r["ok"]:
                        print("  [%d/%d] #%d %s | %s | OK (%d题%s, %dtok)" %
                              (done, len(schedule), r["trial_id"], r["persona_name"], r["final_level"],
                               r["n_answered"], "" if r["complete"] else " 不完整", r["tokens"]))
                    else:
                        print("  [%d/%d] #%d FAIL: %s" % (done, len(schedule), r["trial_id"], r.get("error", "")[:60]))
                    if completed[0] % 50 == 0:
                        with results_lock:
                            json.dump({"results": results}, open(checkpoint, "w", encoding="utf-8"), ensure_ascii=False)
    except KeyboardInterrupt:
        print("\n[中断] 保存已完成结果...")

    results.sort(key=lambda r: r["trial_id"])
    ok = [r for r in results if r["ok"]]
    out = {
        "metadata": {
            "version": "v4", "timestamp": datetime.now().isoformat(), "model": MODEL, "temperature": TEMPERATURE,
            "n_questions": N_QUESTIONS, "question_purpose": QUESTION_PURPOSE,
            "design": {"n_stages": N_STAGES, "speeches_per_stage": SPEECHES_PER_STAGE,
                       "final_levels": {k: {kk: vv for kk, vv in v.items()} for k, v in FINAL_LEVELS.items()},
                       "stage_order": "members sorted by |opinion-50| ascending; moderate speak first"},
            "total_trials": len(schedule), "completed": len(results), "successful": len(ok),
            "fully_answered": sum(1 for r in ok if r["complete"]),
            "total_tokens": sum(r.get("tokens", 0) for r in ok),
            "estimated_cost_rmb": round(sum(r.get("tokens", 0) for r in ok) * 0.000004, 2),
            "elapsed_seconds": round(time.time() - t0, 1), "max_workers": MAX_WORKERS,
            "personas": [p["name"] for p in PERSONAS],
        },
        "results": results,
    }
    outfile = RESULTS_DIR / "survey_results_v4.json"
    json.dump(out, open(outfile, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if checkpoint.exists():
        checkpoint.unlink()
    print("\n" + "=" * 60)
    print("  完成: %d / %d（%d 份全部作答）| token %d | ~%.2f 元 | %.1f 秒" %
          (len(ok), len(results), out["metadata"]["fully_answered"], out["metadata"]["total_tokens"],
           out["metadata"]["estimated_cost_rmb"], out["metadata"]["elapsed_seconds"]))
    print("  结果: %s" % outfile)
    print("=" * 60)


if __name__ == "__main__":
    main()
