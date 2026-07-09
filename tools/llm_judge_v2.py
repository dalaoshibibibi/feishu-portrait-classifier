#!/usr/bin/env python3
"""
llm_judge_v2.py  (P2a: 语义 LLM 直接主体判定)
---------------------------------------------
对低置信 / 待确认记录，仅用文本（原始完整提示词 + 引擎 _prompt_snippet）
调用 LLM 直接判定主体 + 性别。基于分类规则，不依赖视觉。

不覆盖原 llm_judge.py。自包含实现。

用法:
    python3 llm_judge_v2.py \
        --results results_v17_fixed.json \
        --records records_all_v16.json \
        --output llm_corrections.json \
        --sample 15
"""
import argparse
import json
import os
import re
import sys
import time

try:
    import requests
except ImportError:
    print("❌ 缺少 requests 库，请先安装: pip install requests", file=sys.stderr)
    sys.exit(2)

DEFAULT_API_BASE = "https://geeknow.ai/v1"
DEFAULT_API_KEY = "sk-TIqzkf76L2XFZnzQx68uSog2bLkz2eExlsgxsZqgpb4DcIKl"
DEFAULT_MODEL = "minimax-m2.7-highspeed"

SYSTEM_PROMPT = """你是一个 AI 图像提示词分类专家。请根据用户提供的 AI 图像生成提示词，直接判断该提示词描述的图像「主体是谁」。

分类规则：
1. 人像：图像的主要主体是真实人物（真人或看起来像真人的写实人像）。
2. 非人像：图像主要内容是产品、风景、建筑、食物、插画、3D 渲染、动漫、概念艺术等，不含真实人物。
3. 待确认：无法明确判断。

关键判定原则（务必遵守）：
- 主体判定看「谁占画面主导」，而不是看词汇有没有出现"人"。若人物只是点缀 / 配角，主体是产品，则归非人像。
- "海报 / 拼贴 / 杂志封面 / 九宫格"是呈现格式，不是内容。如果是人物海报，仍属人像；如果是产品海报，仍属非人像。
- "CGI / 3D / Unreal / Octane / Blender / 渲染"等若描述的是制作过程 / 技术手段而非内容主体，不意味着非人像；若画面是一个 3D 角色人像，仍归人像。
- "避免 / 不要 / 无 / 禁止"后面的词是负向约束（否定其后内容），不应参与主体判断。
- 提示词中出现"女性 / 男性 / 女孩 / 男孩 / 模特"等词时，若整体描述确实是人物，则归人像；若整体描述的是产品 / 概念设计只是顺带提人称，则归非人像。

最终以 JSON 格式回复，不要输出多余文字：
{"is_person_subject": true/false, "gender": "女性/男性/不确定", "judgment": "人像/非人像/待确认", "reason": "简要理由"}"""


def log(msg):
    print(msg, flush=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_target(rec):
    cat = rec.get("image_category", "")
    try:
        conf = float(rec.get("confidence", 1.0))
    except (TypeError, ValueError):
        conf = 1.0
    return cat == "待确认" or (0.5 <= conf < 0.6)


def clean_and_extract_json(text):
    if text is None:
        return None
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def call_llm(api_base, api_key, model, system, user, max_retries=3):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.1,
        "max_tokens": 500,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{api_base}/chat/completions", json=payload, headers=headers,
                timeout=60, proxies={"http": None, "https": None},
            )
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None, last_err
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = clean_and_extract_json(content)
            if parsed is None:
                return None, f"非JSON响应: {content[:120]}"
            return parsed, ""
        except Exception as e:
            last_err = f"异常: {e}"
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
    return None, last_err


def build_user_prompt(rec, rec_full):
    snippet = rec.get("_prompt_snippet", "")
    full_prompt = rec_full.get("提示词", "") or rec_full.get("提示词翻译对照", "")
    cat = rec.get("image_category", "")
    gender = rec.get("gender", "")
    conf = rec.get("confidence", 0)
    parts = [
        f"【引擎原始分类】类别: {cat}  性别: {gender}  置信度: {conf}",
        f"【引擎提示词片段 _prompt_snippet】\n{snippet}",
    ]
    if full_prompt and full_prompt != snippet:
        parts.append(f"【完整提示词】\n{full_prompt}")
    parts.append("请基于以上提示词直接判定主体类别与性别，只返回规定 JSON。")
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description="语义 LLM 直接主体判定 (P2a)")
    ap.add_argument("--results", default="results_v17_fixed.json")
    ap.add_argument("--records", default="records_all_v16.json")
    ap.add_argument("--output", default="llm_corrections.json")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    if not args.api_key:
        log("❌ 请设置 --api-key 参数")
        return 1

    results = load_json(args.results)
    if not isinstance(results, list):
        results = results.get("results", [])
    log(f"📂 读取引擎结果 {len(results)} 条")

    raw_records = load_json(args.records)
    rec_list = raw_records.get("records", []) if isinstance(raw_records, dict) else raw_records
    rec_map = {r.get("_record_id"): r for r in rec_list}

    targets = [r for r in results if is_target(r)]
    if args.sample:
        targets = targets[:args.sample]
    log(f"🎯 目标记录(待确认/低置信): {len(targets)} 条 (阈值<{args.threshold})")

    corrections = {}
    agreed = 0
    disagreed = 0
    errors = 0

    for idx, rec in enumerate(targets):
        rid = rec.get("record_id", "?")
        eng_cat = rec.get("image_category", "")
        eng_gender = rec.get("gender", "")
        rec_full = rec_map.get(rid, {})
        log(f"\n[{idx+1}/{len(targets)}] {rid} 引擎={eng_cat}/{eng_gender}")

        user = build_user_prompt(rec, rec_full)
        parsed, err = call_llm(args.api_base, args.api_key, args.model, SYSTEM_PROMPT, user)
        if parsed is None:
            log(f"   ❌ API错误: {err}")
            corrections[rid] = {"status": "error", "reason": err, "method": "llm_text"}
            errors += 1
            continue

        judgment = parsed.get("judgment", "待确认")
        gender = parsed.get("gender", "不确定")
        reason = parsed.get("reason", "")
        is_person = parsed.get("is_person_subject")

        agree = (judgment == eng_cat)
        if agree:
            agreed += 1
        else:
            disagreed += 1
        log(f"   LLM: {judgment}/{gender} "
            f"{'✅一致' if agree else '⚠️分歧'} reason={reason[:60]}")
        corrections[rid] = {
            "corrected_category": judgment,
            "corrected_gender": gender,
            "reason": reason,
            "is_person_subject": is_person,
            "method": "llm_text",
        }

    total = len(targets)
    out = {
        "method": "llm_text",
        "model": args.model,
        "threshold": args.threshold,
        "total": total,
        "agreed": agreed,
        "disagreed": disagreed,
        "errors": errors,
        "corrections": corrections,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    log("\n" + "=" * 60)
    log("📊 LLM 语义判定完成")
    if total > 0:
        log(f"   总处理: {total}  一致: {agreed} ({agreed/total*100:.1f}%)  "
            f"分歧: {disagreed} ({disagreed/total*100:.1f}%)  错误: {errors}")
    log(f"✅ 结果已保存: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
