# -*- coding: utf-8 -*-
"""
VTFF 问卷实验 v4 补充批次：只用"极端"档的第 0 套群（与真人问卷逐字相同）
=====================================================================
v4 主批次（run_survey_experiment_v4.py）在每个档位下生成 5 套群（成员编号与观点的对应、
部分发言、周内顺序不同），轮流分配给 AI 受试者；真人问卷只用"极端"档的第 0 套。
本脚本补做一批 AI 问卷，全部使用与真人问卷相同的那一套群，其余设置与 v4 完全相同：
同一模型与 temperature、同一提示词（build_prompt_v4）、5 种人格各占五分之一、
每份随机分配 AI 自己的态度值（5, 15, ..., 95）。

不修改 v4 脚本与 v4 结果。

用法（仓库根目录或本目录）：
    python run_survey_variant0.py            # 默认 200 份（每种人格 40 份）
    python run_survey_variant0.py --n 200
输出：results_v4_variant0/survey_results_v4_variant0.json（中断后再运行会断点续跑）
"""
import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import run_survey_experiment_v4 as v4

LEVEL = "extreme"
VARIANT = 0
SCHEDULE_SEED = 20261025        # 人格顺序与 AI 态度值的随机种子（新批次专用）
SCRIPT_DIR = Path(__file__).parent
OUT_DIR = SCRIPT_DIR / "results_v4_variant0"
HUMAN_Q = SCRIPT_DIR / "results_v4" / "人类问卷" / "问卷星导入_V4_极端.txt"


def human_group():
    """与 export_wjx_v4.py 相同的构造：第 i 档、第 0 套。并核对与真人问卷逐字一致。"""
    i = list(v4.FINAL_LEVELS).index(LEVEL)
    members, stages = v4.build_group(LEVEL, random.Random(4242 + i * 100 + VARIANT))
    text = HUMAN_Q.read_text(encoding="utf-8")
    for name, speech, stance, _ in members:
        assert '%s（%s）："%s"' % (name, stance, speech) in text, (name, speech)
    weeks = re.findall(r"第 (\d) 周，群里新增了以下发言：\n((?:成员\d+：\"[^\"]+\"\n)+)", text)
    assert len(weeks) == v4.N_STAGES
    for (_, block), st in zip(weeks, stages):
        assert re.findall(r"(成员\d+)：", block) == [members[k][0] for k in st]
    return members, stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="总份数（按人格平均分）")
    args = ap.parse_args()
    personas = v4.PERSONAS
    per_persona = args.n // len(personas)
    members, stages = human_group()
    print("群：%s 档第 %d 套，已核对与真人问卷逐字一致" % (LEVEL, VARIANT))

    rng = random.Random(SCHEDULE_SEED)
    schedule, tid = [], 0
    for persona in personas:
        for _ in range(per_persona):
            tid += 1
            schedule.append({"trial_id": tid, "persona": persona, "opinion": rng.choice(range(5, 100, 10)),
                             "final_level": LEVEL, "variant_idx": VARIANT, "members": members, "stages": stages})

    OUT_DIR.mkdir(exist_ok=True)
    checkpoint = OUT_DIR / "checkpoint_variant0.json"
    results = json.load(open(checkpoint, encoding="utf-8"))["results"] if checkpoint.exists() else []
    done = {r["trial_id"] for r in results}
    pending = [s for s in schedule if s["trial_id"] not in done]
    lock = threading.Lock()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(v4.MAX_WORKERS, len(pending) or 1)) as ex:
        futs = {ex.submit(v4.run_single, it): it for it in pending}
        for k, f in enumerate(as_completed(futs), 1):
            it = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = v4.trial_meta(it)
                r.update({"error": str(e), "ok": False})
            with lock:
                results.append(r)
                print("  [%d/%d] #%d %s" % (k + len(done), len(schedule), r["trial_id"],
                                            "OK" if r["ok"] else "FAIL " + r.get("error", "")[:60]))
                if k % 25 == 0:
                    json.dump({"results": results}, open(checkpoint, "w", encoding="utf-8"), ensure_ascii=False)

    results.sort(key=lambda r: r["trial_id"])
    ok = [r for r in results if r["ok"]]
    out = {
        "metadata": {
            "version": "v4-variant0", "timestamp": datetime.now().isoformat(), "model": v4.MODEL,
            "temperature": v4.TEMPERATURE, "n_questions": v4.N_QUESTIONS, "level": LEVEL, "variant": VARIANT,
            "schedule_seed": SCHEDULE_SEED, "total_trials": len(schedule), "successful": len(ok),
            "fully_answered": sum(1 for r in ok if r["complete"]),
            "total_tokens": sum(r.get("tokens", 0) for r in ok),
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "results": results,
    }
    outfile = OUT_DIR / "survey_results_v4_variant0.json"
    json.dump(out, open(outfile, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if checkpoint.exists():
        checkpoint.unlink()
    print("完成 %d/%d（全部作答 %d），token %d，%.1f 秒 → %s" %
          (len(ok), len(results), out["metadata"]["fully_answered"], out["metadata"]["total_tokens"],
           out["metadata"]["elapsed_seconds"], outfile))


if __name__ == "__main__":
    main()
