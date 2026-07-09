#!/usr/bin/env python3
"""
TF-IDF 词权重计算器  v2.0  (工程: 寇豆码 / Kou)

相对 v1 的关键升级 (P2b: 打破自举):
  1) 实时从 classify.py 导入真实关键词表 (FEMALE/MALE/NON_PORTRAIT_STRONG/
     NON_PORTRAIT_KEYWORDS/PORTRAIT_CONTEXT)，不再维护过期硬编码副本。
     import 失败时退回一份最小硬编码副本，保证脚本可独立运行。
  2) 新增 --gold-labels <path>：金标准文件 record_id -> 人像/非人像/待确认。
     提供时，P(人像|词) / P(非人像|词) 完全由金标签计算 => 打破自举偏差。
  3) 金标签模式下放开单边 cap：strong / non_portrait 不再强压在 1.0 以下，
     而是允许双向浮动（若金标签里某"非人像信号"词其实更像人像，权重可 >1.0），
     但整体仍 clamp 到安全范围 [0.2, 3.0]。
     未提供金标签时保持原自举行为（非人像词 cap 1.0）以向后兼容，
     但输出仍写到 weights_v18.json。
  4) 保留原 CLI，新增 --gold-labels 与 --output(默认 weights_v18.json)。
     打印清晰统计：人像/非人像计数，以及来源(金标签 or 自举结果)。
"""

import json
import math
import sys
import os
import argparse
from collections import Counter

# ============================================================
# 0. 实时导入 classify.py 关键词表（核心升级点）
# ============================================================
_CLASSIFY_CANDIDATES = [
    "/Users/da/.workbuddy/skills/feishu-portrait-classifier",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "feishu-portrait-classifier"),
    os.environ.get("FEISHU_CLASSIFY_DIR", ""),
]
for _p in _CLASSIFY_CANDIDATES:
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from classify import (
        FEMALE_KEYWORDS,
        MALE_KEYWORDS,
        NON_PORTRAIT_STRONG,
        NON_PORTRAIT_KEYWORDS,
        PORTRAIT_CONTEXT,
    )
    KEYWORDS_SOURCE = "live:classify.py"
except Exception as _e:  # 兜底：仅保底，优先用上面的 live import 以保持与 v18 同步
    KEYWORDS_SOURCE = f"fallback:hardcoded (import error: {_e})"
    FEMALE_KEYWORDS = ["女性", "woman", "女孩", "girl", "美女", "lady", "her", "she", "women",
                        "锁骨", "长发", "连衣裙", "口红", "回眸", "性感", "优雅"]
    MALE_KEYWORDS = ["男性", "man", "男人", "male", "boy", "男士", "胡须", "西装", "肌肉"]
    NON_PORTRAIT_STRONG = ["产品", "product", "食物", "food", "咖啡", "coffee", "建筑",
                           "architecture", "插画", "illustration", "logo", "anime", "动漫",
                           "3d render", "landscape", "midjourney", "sticker", "贴纸"]
    NON_PORTRAIT_KEYWORDS = ["静物摄影", "产品棚拍", "蔬菜", "水果", "美食摄影", "ins风摆拍"]
    PORTRAIT_CONTEXT = ["真人", "人物", "人像", "肖像", "portrait", "模特", "model",
                        "person", "people", "face", "摄影", "写真", "全身", "半身"]

# 所有需要计算权重的词表（顺序无关，仅用于分组输出）
WORD_LISTS = {
    "female": FEMALE_KEYWORDS,
    "male": MALE_KEYWORDS,
    "strong": NON_PORTRAIT_STRONG,
    "non_portrait": NON_PORTRAIT_KEYWORDS,
    "portrait_context": PORTRAIT_CONTEXT,
}

# 安全 clamp 范围（金标签模式放开单边 cap 后仍受此约束）
SAFE_MIN, SAFE_MAX = 0.2, 3.0


# ============================================================
# 1. 文本提取与匹配
# ============================================================
def extract_text_from_prompt(prompt_value) -> str:
    """从提示词字段提取可搜索文本（兼容 str/dict/list 嵌套）"""
    if not prompt_value:
        return ""
    if isinstance(prompt_value, str):
        return prompt_value
    elif isinstance(prompt_value, dict):
        return " ".join(extract_text_from_prompt(v) for v in prompt_value.values()
                        if isinstance(v, (str, dict, list)))
    elif isinstance(prompt_value, list):
        return " ".join(extract_text_from_prompt(item) for item in prompt_value)
    return str(prompt_value)


def build_category_map(records, results_map, gold_labels):
    """
    返回 (category_map, source_desc)
      category_map: record_id -> "人像"/"非人像"/"待确认"
      - 金标签优先：若提供 gold_labels，则以其为权威来源（打破自举）
      - 否则用 bootstrap 的 results_map(image_category)
    同时返回来源描述，供统计打印。
    """
    if gold_labels is not None:
        cmap = {}
        used = 0
        for rec in records:
            rid = rec.get("_record_id", "")
            lbl = gold_labels.get(rid)
            if lbl in ("人像", "非人像", "待确认"):
                cmap[rid] = lbl
                used += 1
        return cmap, f"gold-labels ({used} 条有金标签)"
    # bootstrap：用自举分类结果
    cmap = {}
    for rec in records:
        rid = rec.get("_record_id", "")
        res = results_map.get(rid)
        if res:
            cmap[rid] = res.get("image_category", "")
    return cmap, "bootstrap:results_v17_fixed.json"


# ============================================================
# 2. TF-IDF 权重计算（金标签 / 自举 共用，仅 cap 策略不同）
# ============================================================
def compute_tfidf_weights(records, category_map, gold_mode):
    total_portrait = sum(1 for c in category_map.values() if c == "人像")
    total_nonportrait = sum(1 for c in category_map.values() if c == "非人像")
    total_pending = sum(1 for c in category_map.values() if c == "待确认")

    source_tag = "金标签(已打破自举)" if gold_mode else "自举结果(向后兼容)"
    print(f"\n📊 语料统计 [{source_tag}]:")
    print(f"   人像: {total_portrait}")
    print(f"   非人像: {total_nonportrait}")
    print(f"   待确认: {total_pending}")
    print(f"   有效总计: {total_portrait + total_nonportrait + total_pending}")

    # 预提取每条记录的可搜索文本
    text_cache = {}
    for rec in records:
        rid = rec.get("_record_id", "")
        if rid not in category_map:
            continue
        prompt = extract_text_from_prompt(rec.get("提示词", ""))
        prompt_trans = extract_text_from_prompt(rec.get("提示词翻译对照", ""))
        text_cache[rid] = (prompt + " " + prompt_trans).lower()

    all_weights = {}
    for list_name, keywords in WORD_LISTS.items():
        print(f"\n{'='*60}")
        print(f"📋 词表: {list_name} ({len(keywords)} 词)")
        print(f"{'='*60}")

        weights = {}
        for kw in keywords:
            kw_lower = kw.lower()
            p_hits = 0
            np_hits = 0
            for rid, text in text_cache.items():
                cat = category_map[rid]
                if cat not in ("人像", "非人像"):
                    continue
                if kw_lower in text:
                    if cat == "人像":
                        p_hits += 1
                    else:
                        np_hits += 1

            if p_hits + np_hits == 0:
                weights[kw] = 1.0
                continue

            total_hits = p_hits + np_hits
            p_p = (p_hits + 1) / (total_portrait + 2) if total_portrait > 0 else 0.001
            p_np = (np_hits + 1) / (total_nonportrait + 2) if total_nonportrait > 0 else 0.001

            ratio = (p_p + 0.001) / (p_np + 0.001)
            log_ratio = math.log2(ratio)
            dampened = math.copysign(math.sqrt(abs(log_ratio)), log_ratio)
            confidence = min(1.0, total_hits / 30.0)

            weight = 1.0 + dampened * confidence
            weight = max(SAFE_MIN, min(SAFE_MAX, weight))

            # 单边 cap 策略：
            # - 自举模式：strong/non_portrait 是非人像信号，权重不应 >1.0（保持 v17 行为）
            # - 金标签模式：放开单边 cap，允许双向浮动（打破自举，词可据金数据变为人像信号）
            if (not gold_mode) and list_name in ("strong", "non_portrait"):
                weight = min(1.0, weight)

            weights[kw] = round(weight, 3)

        all_weights[list_name] = weights

        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        print(f"\n  🔼 最强人像信号 (权重>1.5):")
        for kw, w in sorted_weights[:10]:
            if w > 1.5:
                print(f"    {kw}: {w}")
        print(f"\n  🔽 最强非人像信号 (权重<0.5):")
        for kw, w in sorted_weights[-10:]:
            if w < 0.5:
                print(f"    {kw}: {w}")
        neutral_count = sum(1 for w in weights.values() if 0.8 <= w <= 1.2)
        print(f"\n  ➡️ 中性词 (0.8~1.2): {neutral_count} 个")

    return all_weights


# ============================================================
# 3. CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="TF-IDF 词权重计算器 v2 (打破自举)")
    ap.add_argument("--input", default="records_all_v16.json", help="原始记录 JSON")
    ap.add_argument("--results", default="results_v17_fixed.json", help="自举分类结果 JSON")
    ap.add_argument("--gold-labels", default=None, help="金标准 JSON: record_id -> 人像/非人像/待确认")
    ap.add_argument("--output", default="weights_v18.json", help="权重输出文件")
    args = ap.parse_args()

    print("=" * 60)
    print("TF-IDF 词权重计算器 v2.0  (P2b: 打破自举)")
    print("=" * 60)
    print(f"🔑 关键词表来源: {KEYWORDS_SOURCE}")

    print(f"\n📂 读取原始记录: {args.input}")
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    records = data["records"] if isinstance(data, dict) and "records" in data else data
    print(f"   共 {len(records)} 条")

    gold_labels = None
    results_map = {}
    if args.gold_labels:
        print(f"\n📂 读取金标签: {args.gold_labels}")
        with open(args.gold_labels, encoding="utf-8") as f:
            gold_labels = json.load(f)
        print(f"   共 {len(gold_labels)} 条金标签")
    else:
        print(f"\n📂 读取自举分类结果: {args.results}")
        with open(args.results, encoding="utf-8") as f:
            results = json.load(f)
        for r in results:
            rid = r.get("record_id", "")
            if rid:
                results_map[rid] = r
        print(f"   映射 {len(results_map)} 条")

    category_map, source_desc = build_category_map(records, results_map, gold_labels)
    gold_mode = gold_labels is not None
    print(f"🏷️  分类来源: {source_desc}")

    weights = compute_tfidf_weights(records, category_map, gold_mode)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(weights, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 权重已保存: {args.output}")
    print(f"   词表数: {len(weights)}  总词数: {sum(len(k) for k in weights.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
