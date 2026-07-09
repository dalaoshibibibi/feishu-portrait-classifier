#!/usr/bin/env python3
"""
TF-IDF 词权重计算器
基于v16分类结果，统计每个关键词的区分度权重
输出 weights_v17.json 供 classify.py 加载

核心思想：一个词如果在"人像"中出现频率远高于"非人像"，权重>1
         如果在"非人像"中出现频率更高，权重<1
"""

import json
import math
import sys
import re
from collections import Counter, defaultdict

# ============================================================
# 从 classify.py 中提取关键词表
# 这里不做 import 以防路径问题，直接硬编码核心词表
# ============================================================

# 需要计算权重的词表
FEMALE_KEYWORDS = [
    "女性", "女孩", "女士", "年轻女性",
    "woman", "female", "girl", "lady", "her", "she", "women",
    "成年女性", "少女", "女性角色", "女性模特", "女模特", "美女",
    "五官", "锁骨", "盘发", "碎发", "披肩发", "香肩", "高马尾", "丸子头",
    "麻花辫", "发髻", "刘海", "辫子", "卷发", "长发", "直发",
    "发饰", "头饰",
    "吊带", "抹胸", "披帛", "薄纱", "蕾丝",
    "高跟鞋", "裙装", "连衣裙", "短裙", "长裙", "迷你裙", "百褶裙",
    "旗袍", "比基尼", "泳装",
    "腮红", "淡妆", "口红", "唇膏", "眼影", "美甲", "红唇",
    "眼线", "粉底", "睫毛", "指甲油", "高光", "修容",
    "回眸", "侧身", "撩发", "托腮", "倚靠", "跪坐", "双腿交叠",
    "双手托脸", "侧坐", "腿部交叉", "手抚头发", "手扶腰",
    "翘腿", "侧躺", "躺姿", "卧姿", "俯身",
    "甜美", "温柔", "性感", "魅惑", "优雅", "妩媚",
    "可爱", "清纯", "知性", "慵懒", "元气", "活力",
    "撩人", "迷人", "风情", "妖娆",
    "身材", "曲线", "翘臀", "细腰", "大长腿", "美腿", "修长",
    "马甲线", "纤腰", "曼妙",
    "胸部", "乳沟", "酥胸", "丰满胸部",
    "白皙", "美肌", "嫩滑", "光滑", "肌肤",
    "大眼", "眼睛", "嘴唇", "微笑", "肌肤", "腰身",
    "站姿", "坐姿",
]

MALE_KEYWORDS = [
    "男性", "男人", "男士", "男孩", "绅士",
    "man", "male", "guy", "gentleman", "boy", "men",
    "胡须", "胡茬", "胡子", "胡渣",
    "西装", "领带", "马甲", "西裤",
    "肌肉", "腹肌", "胸肌", "肱二头肌", "健身",
    "寸头", "短发",
    "剃须", "古铜色",
]

NON_PORTRAIT_STRONG = [
    # 产品 & 食物
    "产品", "product", "商品", "食物", "food", "美食", "菜品", "dish", "餐盘",
    "饮料", "beverage", "咖啡", "coffee", "dessert", "甜点", "食材",
    "产品", "product photography", "packaging", "包装",
    # 植物
    "植物摄影", "花卉特写", "植物特写", "纯植物", "植物静物",
    "果树", "fruit tree",
    # 建筑
    "建筑", "architecture", "building", "室内设计", "interior design",
    # 概念 & UI
    "illustration", "插画", "ui", "ux", "interface", "dashboard",
    "logo", "品牌设计",
    # 3D
    "3d render", "3d rendering", "3d model",
    # 动漫/风格化
    "pixar", "cartoon", "卡通", "anime", "动漫", "manga", "漫画",
    "stylized", "风格化", "fantasy", "奇幻",
    "character portrait", "character design",
    "avatar", "头像",
    "digital art", "digital illustration",
    "semi-realistic", "半写实",
    # 风景
    "landscape", "scenery", "景色",
    # 微距
    "macro photograph", "macro photo", "微距",
    # 艺术概念
    "still life", "静物", "雕塑", "sculpture", "雕像",
    # 模板化
    "visualize input", "sample text",
    # 横幅
    "banner", "twitter banner", "social media banner",
    # Midjourney/Niji
    "midjourney", "niji", "--sref",
    "ai art", "stable diffusion", "dall-e",
    # 涂鸦
    "涂鸦", "graffiti", "doodle",
    "贴纸", "sticker", "自拍框",
    "手绘元素",
    # 古风角色海报
    "角色海报", "仙侠", "古偶",
    # v12新增
    "信息图", "infographic", "图形化视觉",
    "布光图", "布光方法", "摄影布光",
    "异形立牌", "互动打卡", "打卡装置", "头套式",
    "吉祥物", "mascot", "毛绒玩具",
    # v16新增：从ABSOLUTE下移
    "CGI", "cgi rendering", "octane", "octane render",
    # v17新增
    "unreal engine", "虚幻引擎", "unreal",
    "3DCG", "3D CG", "3d cg",
    "动画风格", "动画电影", "动画画面", "动画片",
    "movie scene", "sequence scene", "scene sequence",
]

NON_PORTRAIT_KEYWORDS = [
    "静物摄影", "产品棚拍", "蔬菜", "水果", "饮料",
    "interior", "exterior", "室外场景",
    "食物特写", "美食摄影", "视觉陈列",
    "护肤品的ins风摆拍", "种草封面",
    "纯摆拍", "ins风摆拍", "xhs种草",
]

PORTRAIT_CONTEXT = [
    "真人", "人物", "人像", "肖像", "portrait",
    "模特", "model", "person", "people",
    "角色人像", "人像摄影", "人像写真",
    "全身", "半身", "近景", "中景", "特写",
    "face", "facial", "headshot", "bust",
    "姿态", "pose", "posing", "姿势",
    "表情", "expression", "眼神", "eye contact",
    "photography", "照片", "摄影", "写真",
]

# 所有需要计算权重的词表
WORD_LISTS = {
    "female": FEMALE_KEYWORDS,
    "male": MALE_KEYWORDS,
    "strong": NON_PORTRAIT_STRONG,
    "non_portrait": NON_PORTRAIT_KEYWORDS,
    "portrait_context": PORTRAIT_CONTEXT,
}

# ============================================================
# TF-IDF 计算
# ============================================================

def extract_text_from_prompt(prompt_value) -> str:
    """从提示词字段提取可搜索文本"""
    if not prompt_value:
        return ""
    if isinstance(prompt_value, str):
        return prompt_value
    elif isinstance(prompt_value, dict):
        parts = []
        for k, v in prompt_value.items():
            if isinstance(v, (str, dict, list)):
                parts.append(extract_text_from_prompt(v))
        return " ".join(parts)
    elif isinstance(prompt_value, list):
        parts = [extract_text_from_prompt(item) for item in prompt_value]
        return " ".join(parts)
    else:
        return str(prompt_value)


def count_keyword_in_text(kw: str, text: str) -> bool:
    """检测关键词是否在文本中（小写匹配）"""
    return kw.lower() in text.lower()


def compute_tfidf_weights(records, results_map):
    """
    对每个关键词表计算TF-IDF权重。

    原理：
    - P(人像|词) = 该词出现在人像记录中的次数 / 人像记录总数
    - P(非人像|词) = 该词出现在非人像记录中的次数 / 非人像记录总数
    - 区分度 = P(人像|词) - P(非人像|词)
    - 权重 = 1.0 + 区分度 * 缩放因子（限制在 0.1 ~ 3.0 之间）
    """
    
    total_portrait = sum(1 for r in results_map.values() if r.get("image_category") == "人像")
    total_nonportrait = sum(1 for r in results_map.values() if r.get("image_category") == "非人像")
    total_pending = sum(1 for r in results_map.values() if r.get("image_category") == "待确认")
    
    print(f"\n📊 语料统计:")
    print(f"   人像: {total_portrait}")
    print(f"   非人像: {total_nonportrait}")
    print(f"   待确认: {total_pending}")
    print(f"   总计: {total_portrait + total_nonportrait + total_pending}")
    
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
            
            for rec in records:
                rid = rec.get("_record_id", "")
                result = results_map.get(rid)
                if not result:
                    continue
                    
                cat = result.get("image_category", "")
                if cat not in ("人像", "非人像"):
                    continue
                
                # 组合提示词文本
                prompt = extract_text_from_prompt(rec.get("提示词", ""))
                prompt_trans = extract_text_from_prompt(rec.get("提示词翻译对照", ""))
                text = (prompt + " " + prompt_trans).lower()
                
                if kw_lower in text:
                    if cat == "人像":
                        p_hits += 1
                    else:
                        np_hits += 1
            
            # TF-IDF 风格权重
            if p_hits + np_hits == 0:
                weights[kw] = 1.0
                continue
            
            total_hits = p_hits + np_hits
            
            # 出现概率（带拉普拉斯平滑）
            p_p = (p_hits + 1) / (total_portrait + 2) if total_portrait > 0 else 0.001
            p_np = (np_hits + 1) / (total_nonportrait + 2) if total_nonportrait > 0 else 0.001
            
            # 对数比率（log odds ratio）
            ratio = (p_p + 0.001) / (p_np + 0.001)
            log_ratio = math.log2(ratio)
            
            # 阻尼因子：平方根压缩极端值
            # log_ratio 范围可能是 -10 到 +10
            # dampened = sign(log_ratio) * sqrt(|log_ratio|)
            dampened = math.copysign(math.sqrt(abs(log_ratio)), log_ratio)
            
            # 置信度因子：低频词保守，高频词大胆
            confidence = min(1.0, total_hits / 30.0)
            
            # 权重: 1.0 + dampened_log_ratio * confidence
            weight = 1.0 + dampened * confidence
            
            # 限制在 0.2 ~ 3.0
            weight = max(0.2, min(3.0, weight))
            
            # v17约束：
            # - strong/non_portrait是"非人像信号"词表，权重不应>1.0（不能变成人像信号）
            # - female/male/portrait_context是"人像信号"词表，权重可以>1.0
            if list_name in ("strong", "non_portrait"):
                weight = min(1.0, weight)
            
            weight = round(weight, 3)
            weights[kw] = weight
        
        all_weights[list_name] = weights
        
        # 打印 Top 区分度词
        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        print(f"\n  🔼 最强人像信号 (权重>1.5):")
        for kw, w in sorted_weights[:10]:
            if w > 1.5:
                print(f"    {kw}: {w}")
        
        print(f"\n  🔽 最强非人像信号 (权重<0.5):")
        for kw, w in sorted_weights[-10:]:
            if w < 0.5:
                print(f"    {kw}: {w}")
        
        print(f"\n  ➡️ 中性词 (0.8~1.2):")
        neutral_count = sum(1 for w in weights.values() if 0.8 <= w <= 1.2)
        print(f"    {neutral_count} 个词权重接近 1.0（无显著区分度）")
    
    return all_weights


def main():
    print("=" * 60)
    print("TF-IDF 词权重计算器 v1.0")
    print("=" * 60)
    
    # 1. 读取原始记录
    records_path = "records_all_v16.json"
    results_path = "results_v16.json"
    
    print(f"\n📂 读取原始记录: {records_path}")
    with open(records_path) as f:
        data = json.load(f)
    records = data["records"]
    print(f"   共 {len(records)} 条")
    
    print(f"\n📂 读取分类结果: {results_path}")
    with open(results_path) as f:
        results = json.load(f)
    
    # 2. 建立 record_id → result 映射
    results_map = {}
    for r in results:
        rid = r.get("record_id", "")
        if rid:
            results_map[rid] = r
    print(f"   映射 {len(results_map)} 条")
    
    # 3. 计算权重
    weights = compute_tfidf_weights(records, results_map)
    
    # 4. 输出到文件
    output_path = "weights_v17.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(weights, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 权重已保存: {output_path}")
    print(f"   词表数: {len(weights)}")
    total_keywords = sum(len(kws) for kws in weights.values())
    print(f"   总词数: {total_keywords}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
