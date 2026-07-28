# -*- coding: utf-8 -*-
"""Multi-strategy intent recognition."""
from __future__ import annotations

import re

from config_env import fuzz, lazy_pinyin

KW_UNIT = 25     # 每命中1个关键词 +25 分
KW_CAP  = 50     # 关键词最高加分
RE_HIT  = 35     # 命中正则 +35
W_FUZZ, W_KW, W_RE = 0.50, 0.35, 0.15
FUZZY_PASS = 88  # 模糊得分高于该值直接命中

INTENTS = {
    "HEART_RATE": {
        "phrases": ["心率检测", "测心率", "查看心率", "心跳检测", "测心跳", "看看心跳", "测脉搏", "心跳", "心率"],
        "keywords": ["心率", "心跳", "脉搏", "心律"],
        "regex": r"(心(率|跳)|脉搏)",
        "th": 50,
    },
    "SLEEP_SUMMARY": {
        "phrases": ["昨晚睡眠情况", "睡眠报告", "昨夜睡眠报告", "睡眠质量", "昨晚睡得怎么样", "昨晚的睡眠统计", "睡眠", "昨晚"],
        "keywords": ["昨晚", "昨夜", "睡眠", "报告", "质量", "统计"],
        "regex": r"(昨(晚|夜).*(睡|眠)|睡眠.*(报告|质量|统计)|睡眠)",
        "th": 55,
    },
    "LEAVE_BED": {
        "phrases": ["离床提醒", "离床检测", "下床提醒", "有没有下床", "落床报警", "离床", "下床", "落床"],
        "keywords": ["离床", "下床", "落床", "报警", "提醒", "记录"],
        "regex": r"((离|下|落)床|报警|提醒)",
        "th": 55,
    },
    "POSTURE": {
        "phrases": ["睡姿识别", "姿势检测", "体位识别", "看看睡姿", "仰卧还是侧卧", "有没有翻身", "睡姿", "姿势", "体位"],
        "keywords": ["睡姿", "姿势", "体位", "仰卧", "侧卧", "俯卧", "趴", "翻身"],
        "regex": r"(睡姿|体位|仰卧|侧卧|俯卧|翻身|姿势)",
        "th": 55,
    },
    "SNORE": {
        "phrases": ["鼾声分析", "鼾声检测", "打呼情况", "打呼明显吗", "鼾声趋势", "鼾声", "打鼾", "打呼"],
        "keywords": ["鼾", "打呼", "鼾声", "打鼾"],
        "regex": r"(鼾|打呼|打鼾)",
        "th": 50,
    },
}
PHRASE_PINYIN = {k: [" ".join(lazy_pinyin(p)) for p in v["phrases"]] for k, v in INTENTS.items()}
def _kw_hits(text: str, kws): return sum(1 for w in kws if w in text)

def score_intent_all(text: str):
    res = {}
    if not text:
        for k, cfg in INTENTS.items():
            res[k] = {"fuzzy":0.0, "kw":0, "re":0, "final":0.0, "th":cfg["th"], "kw_hits":0, "re_hit":0}
        return res
    q_py = " ".join(lazy_pinyin(text))
    for k, py_list in PHRASE_PINYIN.items():
        res.setdefault(k, {})
        res[k]["fuzzy"] = max(fuzz.token_set_ratio(q_py, py) for py in py_list)
    for k, cfg in INTENTS.items():
        hits = _kw_hits(text, cfg["keywords"])
        res[k]["kw_hits"] = hits
        res[k]["kw"] = min(hits * KW_UNIT, KW_CAP)
        hit = 1 if re.search(cfg["regex"], text) else 0
        res[k]["re_hit"] = hit
        res[k]["re"] = RE_HIT if hit else 0
        res[k]["final"] = W_FUZZ*res[k]["fuzzy"] + W_KW*res[k]["kw"] + W_RE*res[k]["re"]
        res[k]["th"] = cfg["th"]
    return res

def decide_intent(text: str):
    scores = score_intent_all(text)
    short_utt = len(text) <= 4
    regex_hits = [(k, v) for k, v in scores.items() if v["re_hit"] == 1]
    if regex_hits and (short_utt or max(v["kw_hits"] for _, v in regex_hits) >= 1):
        regex_hits.sort(key=lambda kv: (kv[1]["kw_hits"], kv[1]["final"]), reverse=True)
        k, v = regex_hits[0]
        top_all = sorted(scores.items(), key=lambda kv: kv[1]["final"], reverse=True)[:3]
        return k, v["final"], v["th"], top_all, scores
    top_fuzzy = sorted(scores.items(), key=lambda kv: kv[1]["fuzzy"], reverse=True)[0]
    if top_fuzzy[1]["fuzzy"] >= FUZZY_PASS:
        top_all = sorted(scores.items(), key=lambda kv: kv[1]["final"], reverse=True)[:3]
        return top_fuzzy[0], top_fuzzy[1]["final"], scores[top_fuzzy[0]]["th"], top_all, scores
    top = sorted(scores.items(), key=lambda kv: kv[1]["final"], reverse=True)
    best_intent, best_detail = top[0]
    chosen = best_intent if best_detail["final"] >= best_detail["th"] else "CHAT"
    return chosen, best_detail["final"], best_detail["th"], top[:3], scores

def parse_intent(text: str):
    final_intent, _, _, _, _ = decide_intent(text)
    return final_intent

def get_mock_sleep_summary():
    return "总时长七小时二十八分，深睡比例二十八百分点，入睡潜伏期十二分钟，睡眠效率八十六百分点。"

