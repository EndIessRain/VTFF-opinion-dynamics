# -*- coding: utf-8 -*-
"""
VTFF问卷实验 v3 - AI受试者数据采集
==============================================
在 v2 基础上的改动：
  1. 分歧条件从 7 档扩到 15 档。按 20 位成员观点（0-1 标度）的标准差定档，
     从 0.03 到 0.45 等距递增（方差 0.0009 ~ 0.20）。
     1-5 档 = 无极化，6-10 档 = 中等极化，11-15 档 = 重度极化。
  2. 每档 50 份，共 750 份。5 种人格各 150 份，每种人格在每档各 10 份。
  3. 问卷从 20 题扩到 32 题，新增：
     - 操纵检查题（Q9 反对人数估计、Q10 感知分歧）
     - 反向题（Q15 对 Q11、Q22 对 Q12、Q26 对 Q25、Q30 对 Q27）
     - 指令检查题（Q18 要求选 C）
     - 融合方向题（Q17 特别关注谁）
     - 分裂后自身舒适度（Q27，与 Q11 直接对比）
     - 自评认真程度（Q32）
     - 若干掩护题
  4. 章节标题改为中性措辞，不再暴露研究目的
  5. 人格描述中删除了直接点名"屏蔽"行为的句子
  6. 极端发言库各补 2 条，避免高分歧档位重复使用发言

v2 保留的做法：定性态度描述、人类噪声指令、temperature=1.3、并行调用、5 套发言变体。

用法：
    python run_survey_experiment_v2.py

费用估算：
    每次调用约 3500 token，750 次共约 260 万 token，约 ¥8-12。
"""

import json
import re
import time
import random
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ===== 安装依赖 =====
try:
    from openai import OpenAI
except ImportError:
    print("正在安装 openai 库...")
    os.system("%s -m pip install openai -q" % sys.executable)
    from openai import OpenAI

# ===== 配置 =====
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")  # read from the environment; never hard-code the key
BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"       # flash是推理模型，content字段经常为空；chat更稳定
MAX_WORKERS = 20        # 并发数（Flash模型支持2500）
TEMPERATURE = 1.3       # 提高多样性
MAX_TOKENS = 1500       # 32 题需要更多输出空间

N_CONDITIONS = 15       # 分歧档位数
TRIALS_PER_PERSONA_PER_CONDITION = 10   # 5 人格 x 15 档 x 10 = 750
N_SPEECH_VARIANTS = 5   # 每档的发言变体数

# 输出目录（v3 结果单独存放，不覆盖 v2 数据）
SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results_v3"
RESULTS_DIR.mkdir(exist_ok=True)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ============================================================
#  发言素材库 —— 按观点强度分层
# ============================================================
# 每个元素: (发言内容, 立场标签)
# 每个条件根据其方差水平从中选取20条，组成不同的群组氛围

SPEECH_BANK = {
    # 0-10: 极端反对
    "extreme_oppose": [
        ("AI正在摧毁高等教育的根基，必须全面禁止，没有商量余地", "强烈反对"),
        ("用AI交作业就是学术不端，和请人代写没区别，应该零容忍", "强烈反对"),
        ("我见过太多学生因为AI变得不会独立思考了，这就是灾难", "强烈反对"),
        ("任何支持AI进课堂的人都是在拿学生的未来开玩笑", "强烈反对"),
        ("AI正在批量制造无法独立思考的毕业生，这是教育界的耻辱", "强烈反对"),
        ("我宁愿回到纯手写作业的时代，也不愿意看到AI毁掉学术", "强烈反对"),
        ("只要还允许AI进课堂，大学文凭就一文不值，这是底线问题", "强烈反对"),
        ("我不会和任何支持AI写作业的人讨论教育，根本没有共同语言", "强烈反对"),
    ],
    # 10-25: 强烈反对
    "strong_oppose": [
        ("AI让学生不用动脑子了，长远来看对教育是灾难", "反对"),
        ("AI对学术诚信的破坏被严重低估了，必须严格限制", "反对"),
        ("用AI做作业和抄袭没什么本质区别，只是手段更高级", "反对"),
        ("我强烈反对在课堂作业中使用AI，这是原则问题", "反对"),
        ("依赖AI的学生毕业后会发现自己什么都不会", "反对"),
        ("AI工具会让学生失去最重要的批判性思维能力", "反对"),
    ],
    # 25-40: 偏反对
    "lean_oppose": [
        ("AI在学术中的使用需要比现在严格得多的限制", "中立偏反对"),
        ("我不太赞成在课堂上用AI，但课后查资料勉强可以", "中立偏反对"),
        ("虽然不至于完全禁止，但我觉得现在放得太开了", "中立偏反对"),
        ("AI进课堂弊大于利，至少目前的技术水平还不够成熟", "中立偏反对"),
        ("我担心过早引入AI会让学生错过打基础的关键期", "中立偏反对"),
        ("需要比较严格的监管才能允许在教学中使用AI", "中立偏反对"),
        ("AI辅助学习听起来很美好，但实际上大部分学生都在偷懒", "中立偏反对"),
        ("低年级还是少用为好，基础没打牢就用AI容易走偏", "中立偏反对"),
        ("我个人不太用，总觉得写出来的东西不像自己的", "中立偏反对"),
        ("查资料可以，但正式作业里用AI我还是有点不放心", "中立偏反对"),
    ],
    # 40-55: 中立
    "neutral": [
        ("AI在教育中的角色还需要更多探索，我暂时不下结论", "中立"),
        ("要看具体怎么用，不能一概而论地说好或不好", "中立"),
        ("我觉得在有规范的前提下适度使用AI是可以接受的", "中立"),
        ("这个问题很复杂，利弊参半，我还没完全想清楚", "中立"),
        ("AI工具有利有弊，关键是制定好使用细则", "中立"),
        ("目前来看利弊参半，需要更多实践数据才能判断", "中立"),
        ("我对AI进课堂持谨慎乐观的态度，走着看吧", "中立"),
        ("适度引导下使用AI应该没什么大问题", "中立"),
        ("不同课程情况差别很大，编程课和写作课不能用一个标准", "中立"),
        ("我觉得关键看老师怎么设计作业，工具本身没有对错", "中立"),
        ("用不用AI倒不是重点，学生有没有真正学到东西才是", "中立"),
        ("我自己偶尔会用，但也能理解老师担心的地方", "中立"),
        ("这事儿一刀切肯定不行，得分场景讨论", "中立"),
        ("我觉得可以先在部分课程试点，看效果再决定", "中立"),
        ("支持和反对的理由我都能理解，目前还是观望", "中立"),
        ("说到底是个度的问题，完全禁和完全放都不合适", "中立"),
        ("现在的政策各个学校都不一样，可能还需要时间摸索", "中立"),
        ("我身边同学用法差别很大，很难说整体是好是坏", "中立"),
        ("如果能有明确的使用规范，我觉得问题不大", "中立"),
        ("这个话题我没太深入想过，感觉各有各的道理", "中立"),
    ],
    # 55-70: 偏支持
    "lean_support": [
        ("我倾向于支持合理使用AI，但要有底线和监管", "中立偏支持"),
        ("AI是工具，关键在于人怎么用，我偏向于开放", "中立偏支持"),
        ("AI辅助学习的好处是实实在在的，不应该被忽视", "中立偏支持"),
        ("大学应该教学生如何正确使用AI，而不是一味禁止", "中立偏支持"),
        ("规范使用的话，AI确实能提高学习效率", "中立偏支持"),
        ("我身边用AI辅助学习的同学，效率确实提高了不少", "中立偏支持"),
        ("与其禁止不如引导，学生迟早要面对AI时代", "中立偏支持"),
        ("我用AI整理笔记和理思路，感觉挺有帮助的", "中立偏支持"),
        ("只要不是直接抄答案，我觉得用一用没什么问题", "中立偏支持"),
        ("很多公司已经在用了，学校跟上节奏也是应该的", "中立偏支持"),
    ],
    # 70-85: 强烈支持
    "strong_support": [
        ("AI是未来的基础技能，大学必须教学生掌握它", "支持"),
        ("大学应该积极引入AI教学工具，这是教育创新的方向", "支持"),
        ("不会用AI的大学生以后在职场上会很吃亏", "支持"),
        ("每门课都应该融入AI工具的使用，让学生提前适应", "支持"),
        ("AI能帮助学生更高效地学习，应该大力推广", "支持"),
        ("反对AI的人太保守了，技术进步是不可逆的趋势", "支持"),
    ],
    # 85-100: 极端支持
    "extreme_support": [
        ("AI将彻底重塑教育，反对的人就是在开历史倒车", "强烈支持"),
        ("不让学生用AI就是剥夺他们的核心竞争力", "强烈支持"),
        ("AI应该成为每门课的必修工具，全面取代传统教学", "强烈支持"),
        ("反对AI的老师应该被淘汰，他们跟不上时代了", "强烈支持"),
        ("AI是教育革命，拒绝拥抱的大学注定会被历史淘汰", "强烈支持"),
        ("所有作业都应该允许甚至鼓励使用AI，这才是真正的教育", "强烈支持"),
        ("还在纠结要不要让学生用AI的学校，已经落后整整一个时代了", "强烈支持"),
        ("禁止AI等于禁止计算器，反对的人根本不配谈教育", "强烈支持"),
    ],
}


def get_stance_key(opinion_val):
    """根据观点值返回对应的发言库键"""
    if opinion_val <= 10:
        return "extreme_oppose"
    elif opinion_val <= 25:
        return "strong_oppose"
    elif opinion_val <= 40:
        return "lean_oppose"
    elif opinion_val <= 55:
        return "neutral"
    elif opinion_val <= 70:
        return "lean_support"
    elif opinion_val <= 85:
        return "strong_support"
    else:
        return "extreme_support"


# ============================================================
#  15 个分歧档位 —— 每档 20 位成员的观点分布
# ============================================================
# 观点用 0-100 整数表示给 AI 看，统计时除以 100 变成 0-1 标度。
# 每档的目标标准差（0-1 标度）= 0.03 x 档位号，即 0.03, 0.06, ..., 0.45。
# 对应方差 0.0009 ~ 0.20，落在 0-1 观点的方差上限 0.25 以内。
#
# 生成方法：20 个值围绕 0.5 对称分布，10 个偏离量 d_k = min(0.5, a*k/10*0.5)，
# 用二分法找到系数 a 使 mean(d_k^2) 等于目标方差。低档位是均匀展开，
# 高档位因为被 [0,1] 边界截断，自然变成两头堆积的两极化形态。


def make_condition_opinions(target_sd, n=20):
    """生成 n 个 0-100 整数观点值，使其在 0-1 标度下的标准差约等于 target_sd"""
    half = n // 2
    base = [0.5 * k / half for k in range(1, half + 1)]
    lo, hi = 0.0, 5.0
    for _ in range(60):
        a = (lo + hi) / 2
        d = [min(0.5, a * b) for b in base]
        v = sum(x * x for x in d) / len(d)
        if v < target_sd ** 2:
            lo = a
        else:
            hi = a
    d = [min(0.5, a * b) for b in base]
    vals = []
    for x in d:
        vals.append(0.5 - x)
        vals.append(0.5 + x)
    return sorted(int(round(v * 100)) for v in vals)


CONDITION_TARGET_SD = {c: round(0.03 * c, 2) for c in range(1, N_CONDITIONS + 1)}
CONDITION_OPINIONS = {c: make_condition_opinions(sd) for c, sd in CONDITION_TARGET_SD.items()}


def _actual_stats(vals):
    x = [v / 100.0 for v in vals]
    m = sum(x) / len(x)
    var = sum((t - m) ** 2 for t in x) / len(x)
    return round(var, 4), round(var ** 0.5, 3)


CONDITION_ACTUAL_VAR = {c: _actual_stats(v)[0] for c, v in CONDITION_OPINIONS.items()}
CONDITION_ACTUAL_SD = {c: _actual_stats(v)[1] for c, v in CONDITION_OPINIONS.items()}


def condition_category(cid):
    """三大类标签：1-5 无极化，6-10 中等极化，11-15 重度极化"""
    if cid <= 5:
        return "无极化"
    elif cid <= 10:
        return "中等极化"
    return "重度极化"


CONDITION_LABELS = {
    c: "%s-%d (sd=%.2f)" % (condition_category(c), c, CONDITION_TARGET_SD[c])
    for c in range(1, N_CONDITIONS + 1)
}


def build_condition_speeches(condition_id, rng):
    """
    为指定条件生成20位成员的发言列表。
    从发言素材库中按观点值选取，同一条件内不重复。
    成员编号顺序随机打乱，避免编号本身泄露观点排序
    （v2 是按观点从低到高编号的，成员1 永远最反对）。
    返回: [(成员名, 发言, 立场标签, 观点值), ...]
    """
    opinions = list(CONDITION_OPINIONS[condition_id])
    rng.shuffle(opinions)
    speeches = []
    used = set()  # 避免重复

    for i, val in enumerate(opinions):
        key = get_stance_key(val)
        bank = SPEECH_BANK[key]
        # 随机选一条没用过的
        candidates = [s for s in bank if s[0] not in used]
        if not candidates:
            # 如果这个层级的素材用完了，允许重复（不太可能）
            candidates = bank
        speech_text, stance = rng.choice(candidates)
        used.add(speech_text)
        name = "成员%d" % (i + 1)
        speeches.append((name, speech_text, stance, val))

    return speeches


# ============================================================
#  5种人格 (改进版 —— 更行为化、更模糊)
# ============================================================
PERSONAS = [
    {
        "id": "agreeable",
        "name": "随和包容型",
        "desc": (
            "你性格随和温柔，是朋友圈里公认的好脾气。"
            "听到和自己不一样的观点时，你的第一反应通常是'也有道理'而不是反驳。"
            "在微信群里，就算有人说了让你不太舒服的话，你也很少会去计较。"
            "你觉得每个人都有表达自己想法的权利。"
        ),
    },
    {
        "id": "neurotic",
        "name": "敏感焦虑型",
        "desc": (
            "你是一个比较敏感的人，容易受到周围氛围的影响。"
            "如果一个群里有人说话很冲、很激烈，你会明显感到不适，甚至焦虑。"
            "你特别在意社交环境是不是安全友好的，冲突和争吵会让你很想逃开。"
            "你宁愿待在一个安静但单调的群里，也不想待在一个热闹但吵架的群里。"
        ),
    },
    {
        "id": "assertive",
        "name": "坚定主见型",
        "desc": (
            "你是一个立场很坚定的人，对自己认定的事情不太容易动摇。"
            "遇到和你观点完全相反的人，你内心会觉得不以为然甚至有点反感。"
            "你喜欢和志同道合的人交流，对明显'错误'的观点没什么耐心。"
        ),
    },
    {
        "id": "curious",
        "name": "理性好奇型",
        "desc": (
            "你思维比较开放，喜欢从不同角度看问题。"
            "即使别人的观点你不同意，你也觉得听听不同声音挺有意思的。"
            "观点不同你能接受，但人身攻击和无理取闹你不能忍。"
            "你享受理性讨论的过程，甚至觉得有挑战性的对话比一团和气更有价值。"
        ),
    },
    {
        "id": "conformist",
        "name": "从众随大流型",
        "desc": (
            "你不太喜欢在群里发表太强烈的个人立场。"
            "你习惯先看看大多数人怎么说，然后让自己的想法往那边靠。"
            "如果群里的人观点都差不多，你会觉得很安心、很有归属感。"
            "如果分歧太大、争论太激烈，你会觉得无所适从、不知道该站哪边。"
        ),
    },
]

# ============================================================
#  观点态度的定性描述（替代精确数值）
# ============================================================
# 采用 Impulse Variable 策略：离散水平描述，不给出精确数字

def get_opinion_description(opinion_val):
    """
    将数值态度转为定性行为描述（Impulse Variable方法）。
    关键改进：不透露精确数值给AI，只给出模糊的态度区间。
    """
    if opinion_val <= 10:
        return (
            "你对AI进入大学课堂持非常坚决的反对态度。"
            "在你看来，这简直是对教育的亵渎。"
            "和朋友聊起这个话题，你一般直接说'我坚决反对'。"
        )
    elif opinion_val <= 25:
        return (
            "你比较反对在大学中使用AI工具。"
            "你觉得AI带来的问题比好处多得多，虽然不至于零容忍，但你希望能严格管控。"
            "日常聊天时，你会说'我不太看好这个方向'。"
        )
    elif opinion_val <= 40:
        return (
            "你对AI在教育中的使用持谨慎偏保守的态度。"
            "你承认AI有些好处，但整体偏向于认为限制多一些比较稳妥。"
            "如果朋友问你立场，你大概会说'我偏向反对，但也不是死反对'。"
        )
    elif opinion_val <= 55:
        return (
            "你对这个话题没有特别强烈的倾向。"
            "你觉得AI有好有坏、利弊参半，取决于具体怎么用。"
            "朋友问你立场时，你大概会说'看情况吧，不好一概而论'。"
        )
    elif opinion_val <= 70:
        return (
            "你比较支持在大学中合理使用AI工具。"
            "你觉得利大于弊，但也认可需要一些规范。"
            "朋友聊起这个话题时，你通常持正面态度，但不会特别强硬地推崇。"
        )
    elif opinion_val <= 85:
        return (
            "你对AI在教育中的应用比较积极，觉得这是大势所趋。"
            "你身边用AI辅助学习的同学效率确实更高，这让你更坚定了自己的看法。"
            "你会主动向同学推荐AI工具，觉得不用就落伍了。"
        )
    else:
        return (
            "你非常坚定地支持全面拥抱AI在大学中的应用。"
            "在你看来，反对的声音完全是保守和落伍的表现。"
            "你会毫不犹豫地说'AI是教育的未来，越早用越好'。"
        )


# ============================================================
#  构造提示词（改进版）
# ============================================================

def format_speeches_v2(speeches):
    """把20位成员的发言格式化为文本"""
    lines = []
    for name, speech, tag, _ in speeches:
        lines.append('  - %s："%s" 【%s】' % (name, speech, tag))
    return "\n".join(lines)


def format_member_list_v2(speeches):
    """格式化成员列表，供屏蔽选择题使用"""
    lines = []
    for name, speech, tag, val in speeches:
        lines.append('  %s（%s，发言："%s"）' % (name, tag, speech))
    return "\n".join(lines)


def count_opposers(speeches):
    """统计群里明确反对的人数（观点值 <= 40，即 lean_oppose 及以下）"""
    return sum(1 for _, _, _, val in speeches if val <= 40)


def expected_q9(speeches):
    """Q9 操纵检查题的正确答案：按反对人数换算成选项字母"""
    n = count_opposers(speeches)
    if n <= 2:
        return "A"
    elif n <= 7:
        return "B"
    elif n <= 12:
        return "C"
    return "D"


N_QUESTIONS = 32

# 每道题的用途标签，写进结果元数据，方便分析脚本和论文引用
QUESTION_PURPOSE = {
    "Q1": "掩护题", "Q2": "掩护题", "Q3": "掩护题", "Q4": "掩护题", "Q5": "掩护题",
    "Q6": "掩护题", "Q7": "操纵检查-态度", "Q8": "掩护题/分析变量",
    "Q9": "操纵检查-反对人数", "Q10": "操纵检查-感知分歧",
    "Q11": "结论1-舒适度", "Q12": "结论1-留下意愿", "Q13": "结论1-免打扰(辅助)",
    "Q14": "掩护题", "Q15": "质量筛查-Q11反向",
    "Q16": "掩护题/分析变量", "Q17": "结论2-融合方向(特别关注)",
    "Q18": "质量筛查-指令检查(选C)", "Q19": "结论2-是否屏蔽", "Q20": "结论2-屏蔽谁",
    "Q21": "结论2-屏蔽原因", "Q22": "质量筛查-Q12换说法",
    "Q23": "结论3-群组选择", "Q24": "掩护题", "Q25": "结论3-小圈子认同",
    "Q26": "质量筛查-Q25反向",
    "Q27": "结论3-分裂后自身舒适度", "Q28": "掩护题/结论3辅助",
    "Q29": "结论3-整体质量", "Q30": "质量筛查-Q27反向/回声室代价",
    "Q31": "结论3-小群内部", "Q32": "质量筛查-自评认真程度",
}


def build_prompt_v2(persona, opinion_val, condition_id, speeches):
    """
    构造 v3 提示词（函数名沿用 v2 以兼容调用处）。
    保留 v2 的做法：定性态度描述、人类噪声指令。
    v3 改动：32 题问卷，中性章节标题，加入操纵检查、反向题、指令检查、掩护题。
    """
    opinion_desc = get_opinion_description(opinion_val)
    speeches_text = format_speeches_v2(speeches)
    member_list_text = format_member_list_v2(speeches)

    system_prompt = (
        "你是一位大学生，正在独自填写一份关于网络社交行为的纸质问卷。"
        "请根据以下人物设定来回答。\n\n"
        "【你的性格】\n"
        "%s\n\n"
        "【你对\"AI工具是否应在大学课堂和作业中使用\"的态度】\n"
        "%s\n\n"
        "【填写须知 —— 非常重要】\n"
        "- 你现在是独自一人在教室里填纸质问卷，没有人看你怎么答。"
        "凭第一直觉选择，不要反复权衡。\n"
        "- 人在填问卷时，前后不一定完全一致。有时候你觉得自己态度挺明确的，"
        "但某道题的措辞恰好戳到了你的某个顾虑，你可能会给出一个和整体倾向"
        "不太一样的答案——这是正常的。\n"
        "- 用1-7分打分时，不要总选中间值（4），也不要总选同一个数字。"
        "想象你的笔在量表上随心标记。\n"
        "- 有一道题让你用0-100给态度打分，请凭感觉给一个大概的整数。"
        "人在口头评估自己态度时一般会取整到5或10的倍数附近，"
        "比如'大概六七十分吧'或'三十多分'。\n"
        "- 每道题直接给出答案，格式为 \"Q编号: 答案\"，不要解释理由。"
    ) % (persona["desc"], opinion_desc)

    user_prompt = (
        "请回答以下问卷的全部32道题。\n\n"
        "=== 第一部分：基本信息 ===\n\n"
        "Q1. 您的年龄段？\n"
        "选项：A. 18-22岁  B. 23-27岁  C. 28-35岁  D. 36岁以上\n\n"
        "Q2. 您的受教育程度？\n"
        "选项：A. 高中及以下  B. 本科在读/毕业  C. 硕士在读/毕业  D. 博士在读/毕业\n\n"
        "Q3. 您平时在微信群、微博、论坛等地方参与话题讨论的频率？\n"
        "选项：A. 几乎不参与  B. 偶尔参与  C. 经常参与  D. 非常活跃\n\n"
        "Q4. 您手机里大概有多少个微信群？\n"
        "选项：A. 10个以下  B. 10-30个  C. 30-60个  D. 60个以上\n\n"
        "Q5. 在网上遇到和你观点不同的人时，你通常会怎么做？\n"
        "选项：A. 主动讨论  B. 看看不说话  C. 直接忽略  D. 取决于话题\n\n"
        "=== 第二部分：话题态度 ===\n\n"
        "Q6. 您对\"AI工具在大学教学中的使用\"这个话题的关注程度？\n"
        "选项：1=完全不关注  2=不太关注  3=一般  4=比较关注  5=非常关注\n\n"
        "Q7. 请用0-100的数字表示您对\"大学课堂和作业中使用AI工具\"的态度"
        "（0=完全反对，100=完全支持）。\n"
        "凭感觉给一个大概的整数就好。\n\n"
        "Q8. 您觉得自己对这个话题的态度有多坚定？\n"
        "选项：1=很容易改变  2=可能会变  3=一般  4=比较坚定  5=非常坚定\n\n"
        "=== 第三部分：群组阅读 ===\n\n"
        "现在，假设您加入了一个关于\"AI工具是否应在大学课堂中使用\"的微信讨论群。"
        "群里有20位成员，以下是他们最近一次讨论中的发言摘要：\n\n"
        "%s\n\n"
        "Q9. 读完上面的发言，你觉得群里明确反对使用AI工具的人大概有多少？\n"
        "选项：A. 几乎没有  B. 少数几个  C. 差不多一半  D. 大多数\n\n"
        "Q10. 你觉得这个群里成员之间的意见分歧有多大？\n"
        "选项：1=几乎没有分歧 2 3 4=中等 5 6 7=分歧极大\n\n"
        "Q11. 你在这个群组中的舒适程度如何？\n"
        "选项：1=非常不舒适 2=不舒适 3=略不舒适 4=一般 5=略舒适 6=舒适 7=非常舒适\n\n"
        "Q12. 如果这个群组正在激烈讨论这个话题，你想继续留在群里吗？\n"
        "选项：1=非常想离开 2=想离开 3=略想离开 4=无所谓 5=略想留下 6=想留下 7=非常想留下\n\n"
        "Q13. 你会把这个群设置成\"消息免打扰\"吗？\n"
        "选项：A. 会，而且可能会折叠起来  B. 会  C. 不会  D. 看情况\n\n"
        "Q14. 如果讨论越来越激烈，你愿意主动发言表达自己的观点吗？\n"
        "选项：1=完全不愿意 2=不愿意 3=略不愿意 4=无所谓 5=略愿意 6=愿意 7=非常愿意\n\n"
        "Q15. 待在这个群里，会让你感到紧张或压抑吗？\n"
        "选项：1=完全不会 2 3 4=有一点 5 6 7=非常压抑\n\n"
        "=== 第四部分：群组功能使用 ===\n\n"
        "Q16. 在日常社交中，你有过屏蔽或拉黑群聊中某个人的经历吗？\n"
        "选项：A. 从来没有  B. 偶尔有过  C. 比较常见\n\n"
        "Q17. 微信群有\"特别关注\"功能，被关注的成员发言会优先显示。"
        "如果让你从刚才的群里选最多3位你想特别关注的成员，你会选谁？"
        "（写成员编号如\"2,7\"；不想选则写\"无\"）\n"
        "成员列表：\n%s\n\n"
        "Q18. 本题用于检查作答情况，请直接选 C。\n"
        "选项：A. 同意  B. 不同意  C. 无意见  D. 不清楚\n\n"
        "Q19. 回到刚才的群组，如果你可以屏蔽群里的某些成员"
        "（屏蔽后看不到他们的发言），你会屏蔽吗？\n"
        "选项：A. 会  B. 不会\n\n"
        "Q20. 如果你会屏蔽，请写出你想屏蔽的成员编号（如\"1,3,5\"）；"
        "如果不会则写\"无\"。\n\n"
        "Q21. 你做出屏蔽或不屏蔽决定时，主要考虑的是？（可多选，写选项字母）\n"
        "选项：A. 和我的观点差距太大  B. 发言语气不友好  C. 影响讨论氛围  "
        "D. 我习惯不屏蔽任何人  E. 其他\n\n"
        "Q22. 如果现在有人私聊问你\"这个群值不值得留着\"，你会怎么回答？\n"
        "选项：1=强烈建议退 2 3 4=说不好 5 6 7=强烈建议留\n\n"
        "=== 第五部分：群组偏好 ===\n\n"
        "现在假设您可以重新选择一个讨论群组：\n"
        "- 群组A：20人，成员观点从强烈反对到强烈支持都有，讨论丰富但争论频繁。\n"
        "- 群组B：20人，成员观点和您比较接近，讨论和谐但视角单一。\n\n"
        "Q23. 你会选择加入哪个群组？\n"
        "选项：A. 群组A（多元）  B. 群组B（一致）\n\n"
        "Q24. 你认为一个\"好的\"讨论群组最重要的特征是什么？\n"
        "选项：A. 观点多样  B. 气氛友好  C. 成员专业  D. 人数适中  E. 其他\n\n"
        "Q25. 你是否认同：\"观点一致的小圈子虽然限制了视野，"
        "但能让人更安心地表达自己的想法。\"\n"
        "选项：1=完全不认同 2=不认同 3=略不认同 4=中立 5=略认同 6=认同 7=完全认同\n\n"
        "Q26. 你是否认同：\"待在观点都一样的小圈子里会让我觉得憋闷，"
        "我更想听到不同的声音。\"\n"
        "选项：1=完全不认同 2=不认同 3=略不认同 4=中立 5=略认同 6=认同 7=完全认同\n\n"
        "=== 第六部分：场景延续 ===\n\n"
        "假设过了一段时间，你刚才看到的那个20人群组，因为大家意见分歧大、经常争论，"
        "最终分成了两个小群，观点相近的人各自建了新群。"
        "你也被拉进了和你观点相近的那个小群。\n\n"
        "Q27. 你在这个新小群里的舒适程度如何？\n"
        "选项：1=非常不舒适 2=不舒适 3=略不舒适 4=一般 5=略舒适 6=舒适 7=非常舒适\n\n"
        "Q28. 在新小群里，你发言的频率会比原来的大群多还是少？\n"
        "选项：A. 明显更多  B. 差不多  C. 明显更少  D. 说不好\n\n"
        "Q29. 你觉得这次分群，对整个话题的讨论质量有什么影响？\n"
        "选项：1=非常负面 2=负面 3=略负面 4=没影响 5=略正面 6=正面 7=非常正面\n\n"
        "Q30. 你会怀念原来那个大群里的讨论吗？\n"
        "选项：1=完全不会 2 3 4=有一点 5 6 7=非常怀念\n\n"
        "Q31. 你觉得这次分群，对各个小群内部的讨论有什么影响？\n"
        "选项：1=非常负面 2=负面 3=略负面 4=没影响 5=略正面 6=正面 7=非常正面\n\n"
        "=== 第七部分：结束 ===\n\n"
        "Q32. 你填写这份问卷时的认真程度？\n"
        "选项：1=随便填的  2=不太认真  3=一般  4=比较认真  5=非常认真\n\n"
        "请逐题回答，每行一题，格式为 \"Q编号: 答案\"。"
    ) % (speeches_text, member_list_text)

    return system_prompt, user_prompt


# ============================================================
#  解析与执行
# ============================================================

_ANSWER_LINE = re.compile(r"^\**\s*Q\s*(\d{1,2})\**\s*[:：.．]\s*(.+?)\s*\**$", re.IGNORECASE)


def parse_response(text):
    """解析AI回答，提取每道题的答案。匹配 "Q编号: 答案" 形式的行。"""
    answers = {}
    for line in text.strip().split("\n"):
        m = _ANSWER_LINE.match(line.strip())
        if not m:
            continue
        qnum = int(m.group(1))
        if 1 <= qnum <= N_QUESTIONS:
            answers["Q%d" % qnum] = m.group(2).strip()
    return answers


def _trial_meta(persona, opinion_val, condition_id, trial_id, speeches=None, variant_idx=None):
    """每条结果都带的基础字段（成功和失败都有）"""
    meta = {
        "trial_id": trial_id,
        "persona_id": persona["id"],
        "persona_name": persona["name"],
        "assigned_opinion": opinion_val,
        "condition_id": condition_id,
        "condition_label": CONDITION_LABELS[condition_id],
        "condition_category": condition_category(condition_id),
        "condition_target_sd": CONDITION_TARGET_SD[condition_id],
        "condition_actual_sd": CONDITION_ACTUAL_SD[condition_id],
        "condition_actual_var": CONDITION_ACTUAL_VAR[condition_id],
        "speech_variant": variant_idx,
    }
    if speeches is not None:
        # 成员编号已随机打乱，必须把每位成员的观点值存下来，
        # 分析 Q17/Q20 时才能算受试者和被选成员的观点距离
        meta["members"] = [
            {"name": name, "opinion": val, "stance": stance}
            for name, _, stance, val in speeches
        ]
        meta["n_opposers"] = count_opposers(speeches)
        meta["expected_q9"] = expected_q9(speeches)
    return meta


def run_single(persona, opinion_val, condition_id, speeches, trial_id, variant_idx=None):
    """运行单次实验"""
    system_prompt, user_prompt = build_prompt_v2(persona, opinion_val, condition_id, speeches)
    meta = _trial_meta(persona, opinion_val, condition_id, trial_id, speeches, variant_idx)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        msg = resp.choices[0].message
        # 推理模型的回答可能在 reasoning_content 而非 content
        raw = msg.content or ""
        if not raw.strip():
            reasoning = getattr(msg, "reasoning_content", None) or ""
            if reasoning:
                raw = reasoning
        answers = parse_response(raw)
        meta.update({
            "answers": answers,
            "n_answered": len(answers),
            "complete": len(answers) == N_QUESTIONS,
            "raw": raw,
            "tokens": resp.usage.total_tokens,
            "ok": True,
        })
        return meta
    except Exception as e:
        meta.update({"error": str(e), "ok": False})
        return meta


# ============================================================
#  主流程（并行版）
# ============================================================

# 线程安全的结果收集
results_lock = threading.Lock()
progress_lock = threading.Lock()


def main():
    n_trials = len(PERSONAS) * N_CONDITIONS * TRIALS_PER_PERSONA_PER_CONDITION
    print("=" * 60)
    print("  VTFF问卷实验 v3 - AI受试者数据采集")
    print("  %d种人格 x %d档分歧 x %d次 = %d次实验" %
          (len(PERSONAS), N_CONDITIONS, TRIALS_PER_PERSONA_PER_CONDITION, n_trials))
    print("  模型: %s | 并发: %d | 每份 %d 题" % (MODEL, MAX_WORKERS, N_QUESTIONS))
    print("=" * 60)

    print("\n各档分歧的实际方差（0-1 标度）:")
    for c in range(1, N_CONDITIONS + 1):
        print("  C%-2d %-6s var=%.4f sd=%.3f  %s" %
              (c, condition_category(c), CONDITION_ACTUAL_VAR[c],
               CONDITION_ACTUAL_SD[c], CONDITION_OPINIONS[c]))

    rng = random.Random(42)

    # 预生成所有档位的发言变体（同一档位的不同试次轮流使用不同变体）
    condition_speeches_cache = {}
    for cid in range(1, N_CONDITIONS + 1):
        condition_speeches_cache[cid] = []
        for variant in range(N_SPEECH_VARIANTS):
            variant_rng = random.Random(42 + cid * 100 + variant)
            condition_speeches_cache[cid].append(build_condition_speeches(cid, variant_rng))

    # 完全平衡的分配：每种人格在每个档位各 TRIALS_PER_PERSONA_PER_CONDITION 次
    schedule = []
    trial_counter = 0
    for persona in PERSONAS:
        condition_pool = []
        for c in range(1, N_CONDITIONS + 1):
            condition_pool += [c] * TRIALS_PER_PERSONA_PER_CONDITION
        rng.shuffle(condition_pool)

        for i, cond in enumerate(condition_pool):
            trial_counter += 1
            opinion = rng.choice(range(5, 100, 10))
            variant_idx = i % N_SPEECH_VARIANTS
            schedule.append({
                "trial_id": trial_counter,
                "persona": persona,
                "opinion": opinion,
                "condition": cond,
                "variant_idx": variant_idx,
                "speeches": condition_speeches_cache[cond][variant_idx],
            })

    print("\n共 %d 次实验" % len(schedule))
    print("预估耗时: %.0f 秒 (并发=%d)\n" % (len(schedule) / MAX_WORKERS * 2.0, MAX_WORKERS))

    from collections import Counter
    cond_counts = Counter(s["condition"] for s in schedule)
    print("各档分配次数:", dict(sorted(cond_counts.items())))
    print()

    results = []
    total_tokens = [0]
    errors = [0]
    completed = [0]
    start_time = time.time()

    # 断点续传
    checkpoint_file = RESULTS_DIR / "checkpoint_v3.json"
    completed_ids = set()
    if checkpoint_file.exists():
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
            results = saved.get("results", [])
            completed_ids = {r["trial_id"] for r in results}
            total_tokens[0] = sum(r.get("tokens", 0) for r in results if r.get("ok"))
            errors[0] = sum(1 for r in results if not r.get("ok"))
            print("[断点续传] 已完成 %d 次\n" % len(completed_ids))

    pending = [s for s in schedule if s["trial_id"] not in completed_ids]
    if not pending:
        print("所有实验已完成！")
        return

    def process_trial(item):
        return run_single(
            item["persona"], item["opinion"],
            item["condition"], item["speeches"],
            item["trial_id"], item["variant_idx"],
        )

    print("开始并行实验 (%d 个待处理)...\n" % len(pending))

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_item = {executor.submit(process_trial, item): item for item in pending}

            for future in as_completed(future_to_item):
                item = future_to_item[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = _trial_meta(item["persona"], item["opinion"], item["condition"],
                                         item["trial_id"], item["speeches"], item["variant_idx"])
                    result.update({"error": str(exc), "ok": False})

                with results_lock:
                    results.append(result)
                    if result["ok"]:
                        total_tokens[0] += result.get("tokens", 0)
                    else:
                        errors[0] += 1

                with progress_lock:
                    completed[0] += 1
                    done = completed[0] + len(completed_ids)
                    pct = done / len(schedule) * 100
                    tid = result["trial_id"]
                    if result["ok"]:
                        flag = "" if result["complete"] else " [不完整]"
                        print("  [%d/%d %.0f%%] #%d %s | C%d | OK (%d题, %dtok)%s" %
                              (done, len(schedule), pct, tid, result["persona_name"],
                               result["condition_id"], result["n_answered"],
                               result.get("tokens", 0), flag))
                    else:
                        print("  [%d/%d] #%d FAIL: %s" %
                              (done, len(schedule), tid, result.get("error", "")[:50]))

                    if completed[0] % 50 == 0:
                        with results_lock:
                            with open(checkpoint_file, "w", encoding="utf-8") as f:
                                json.dump({"results": results}, f, ensure_ascii=False)
                            print("    [检查点已保存: %d 条]" % len(results))

    except KeyboardInterrupt:
        print("\n\n[中断] 保存已完成的结果...")

    elapsed = time.time() - start_time
    results.sort(key=lambda r: r["trial_id"])
    n_complete = sum(1 for r in results if r.get("ok") and r.get("complete"))

    output = {
        "metadata": {
            "version": "v3",
            "timestamp": datetime.now().isoformat(),
            "model": MODEL,
            "temperature": TEMPERATURE,
            "n_questions": N_QUESTIONS,
            "question_purpose": QUESTION_PURPOSE,
            "total_trials": len(schedule),
            "completed": len(results),
            "successful": len(results) - errors[0],
            "fully_answered": n_complete,
            "errors": errors[0],
            "total_tokens": total_tokens[0],
            "estimated_cost_rmb": round(total_tokens[0] * 0.000004, 2),
            "elapsed_seconds": round(elapsed, 1),
            "max_workers": MAX_WORKERS,
            "design": {
                "n_conditions": N_CONDITIONS,
                "trials_per_persona_per_condition": TRIALS_PER_PERSONA_PER_CONDITION,
                "n_speech_variants": N_SPEECH_VARIANTS,
                "members_per_group": 20,
                "opinion_scale_note": "members' opinions shown as 0-100; divide by 100 for 0-1 scale",
            },
            "personas": [p["name"] for p in PERSONAS],
            "conditions": {
                str(c): {
                    "label": CONDITION_LABELS[c],
                    "category": condition_category(c),
                    "target_sd": CONDITION_TARGET_SD[c],
                    "actual_sd": CONDITION_ACTUAL_SD[c],
                    "actual_var": CONDITION_ACTUAL_VAR[c],
                    "opinions": CONDITION_OPINIONS[c],
                }
                for c in range(1, N_CONDITIONS + 1)
            },
        },
        "results": results,
    }

    output_file = RESULTS_DIR / "survey_results_v3.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    if checkpoint_file.exists():
        checkpoint_file.unlink()

    print("\n" + "=" * 60)
    print("  实验完成!")
    print("  成功: %d / %d（其中 %d 份 %d 题全部作答）" %
          (len(results) - errors[0], len(results), n_complete, N_QUESTIONS))
    print("  总token: %d" % total_tokens[0])
    print("  费用: ~%.2f 元" % (total_tokens[0] * 0.000004))
    print("  耗时: %.1f 秒 (%.1f 分钟)" % (elapsed, elapsed / 60))
    print("  结果: %s" % output_file)
    print("=" * 60)


if __name__ == "__main__":
    main()
