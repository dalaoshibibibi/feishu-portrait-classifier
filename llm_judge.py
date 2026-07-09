#!/usr/bin/env python3
"""
v17: LLM 二次判定脚本
对低置信度记录调用 LLM 进行复核

用法：
    python3 llm_judge.py --results results_v17.json --output llm_judged.json --api-key <key>

可选参数：
    --model <model>       模型名（默认 minimax-m2.7-highspeed）
    --threshold <float>   置信度阈值（默认 0.6）
    --sample <int>        只处理前 N 条（测试用）
"""

import argparse
import json
import sys
import time
import os
import re

import requests

API_BASE = "https://geeknow.ai/v1"

# 系统提示词
SYSTEM_PROMPT = """你是一个 AI 图像提示词分类专家。请根据用户提供的 AI 图像生成提示词，判断该提示词描述的图像内容。

分类规则：
1. 人像：图像的主要主体是真实人物（真人或看起来像真人的写实人像）
2. 非人像：图像主要内容是产品、风景、建筑、食物、插画、3D渲染、动漫、概念艺术等，不含真实人物
3. 待确认：无法明确判断

特别注意事项：
- "海报/拼贴/杂志封面"是呈现格式，不改变内容本质。如果是人物海报，仍属人像
- "CGI/3D/Unreal/Octane"等词如果描述的是制作过程而非内容，不意味着非人像
- "避免/不要/无"后面的词是负向提示，不应参与判断
- 有时候提示词包含"女性/男性/女孩/男孩"等词，但如果整体描述的是产品/概念设计，仍归非人像

请以 JSON 格式回复：
{"judgment": "人像/非人像/待确认", "gender": "女性/男性/不确定", "reason": "简要判断理由"}"""


def build_user_prompt(record: dict) -> str:
    """构建用户提示词"""
    prompt = record.get("_prompt_snippet", "")
    cat = record.get("image_category", "")
    gender = record.get("gender", "")
    confidence = record.get("confidence", 0)
    
    return f"""【原始分类】
类别: {cat}
性别: {gender}
置信度: {confidence:.3f}

【提示词片段】
{prompt}

请基于以上提示词，判断它描述的是一张什么类型的图片。"""


def call_llm(api_key: str, model: str, system: str, user: str, max_retries: int = 3) -> dict:
    """调用 LLM API（使用 requests，规避 urllib 代理卡住问题）"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "temperature": 0.1,
        "max_tokens": 500,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{API_BASE}/chat/completions",
                json=payload,
                headers=headers,
                timeout=30,
                proxies={"http": None, "https": None},   # 绕过系统代理
            )
            resp.raise_for_status()
            result = resp.json()
            content = result["choices"][0]["message"]["content"]
            # 清理思考标签（MiniMax 等模型会在 content 里返回 <think>...</think>）
            content_clean = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
            # 提取 JSON（支持换行）
            json_match = re.search(r'\{.*\}', content_clean, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {"judgment": "待确认", "gender": "不确定", "reason": f"LLM返回非JSON: {content[:100]}"}
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return {"judgment": "待确认", "gender": "不确定", "reason": f"API调用失败: {str(e)}"}


def main():
    parser = argparse.ArgumentParser(description="LLM二次判定")
    parser.add_argument("--results", default="results_v17.json")
    parser.add_argument("--output", default="llm_judged.json")
    parser.add_argument("--api-key", default=os.environ.get("GEEKOW_API_KEY", ""))
    parser.add_argument("--model", default="minimax-m2.7-highspeed")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--sample", type=int, default=None)
    args = parser.parse_args()
    
    if not args.api_key:
        print("❌ 请设置 --api-key 参数或 GEEKOW_API_KEY 环境变量")
        return 1
    
    # 读取分类结果
    with open(args.results) as f:
        results = json.load(f)
    print(f"📂 读取 {len(results)} 条分类结果")
    
    # 筛选低置信度记录
    targets = [r for r in results if r.get("confidence", 0) < args.threshold]
    if args.sample:
        targets = targets[:args.sample]
    
    print(f"🎯 低置信度记录: {len(targets)} 条 (阈值 < {args.threshold})")
    if args.sample:
        print(f"   样本限制: 前 {args.sample} 条")
    
    # 逐条调用 LLM
    judgments = []
    costs = {"total_tokens": 0, "total_calls": 0, "errors": 0}
    
    for i, rec in enumerate(targets):
        rid = rec.get("record_id", "?")
        print(f"\n[{i+1}/{len(targets)}] {rid} (conf={rec.get('confidence',0):.3f})")
        print(f"  原始: {rec.get('image_category','?')}/{rec.get('gender','?')}")
        
        user_prompt = build_user_prompt(rec)
        llm_result = call_llm(args.api_key, args.model, SYSTEM_PROMPT, user_prompt)
        
        judgment = llm_result.get("judgment", "待确认")
        gender = llm_result.get("gender", "不确定")
        reason = llm_result.get("reason", "")
        
        print(f"  LLM:  {judgment}/{gender}")
        print(f"  理由: {reason}")
        
        # 判断是否与原始一致
        agreed = (judgment == rec.get("image_category", ""))
        if not agreed:
            print(f"  ⚠️ 分歧！LLM说 {judgment}，引擎说 {rec.get('image_category','?')}")
        
        judgments.append({
            "record_id": rid,
            "engine_category": rec.get("image_category", ""),
            "engine_gender": rec.get("gender", ""),
            "engine_confidence": rec.get("confidence", 0),
            "llm_judgment": judgment,
            "llm_gender": gender,
            "llm_reason": reason,
            "agreed": agreed,
        })
        
        costs["total_calls"] += 1
    
    # 汇总
    print(f"\n{'='*60}")
    print(f"📊 LLM 二次判定完成")
    print(f"{'='*60}")
    
    total = len(judgments)
    agreed = sum(1 for j in judgments if j["agreed"])
    disagreed = total - agreed
    
    print(f"   总处理: {total}")
    print(f"   一致:   {agreed} ({agreed/total*100:.1f}%)" if total > 0 else "")
    print(f"   分歧:   {disagreed} ({disagreed/total*100:.1f}%)" if total > 0 else "")
    print(f"   API调用: {costs['total_calls']}")
    print(f"   错误:    {costs['errors']}")
    
    # 输出分歧记录
    if disagreed > 0:
        print(f"\n⚠️  分歧记录:")
        for j in judgments:
            if not j["agreed"]:
                print(f"  {j['record_id']}: 引擎={j['engine_category']}/{j['engine_gender']} "
                      f"→ LLM={j['llm_judgment']}/{j['llm_gender']} ({j['llm_reason']})")
    
    # 保存
    output = {
        "threshold": args.threshold,
        "model": args.model,
        "total": total,
        "agreed": agreed,
        "disagreed": disagreed,
        "judgments": judgments,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存: {args.output}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
