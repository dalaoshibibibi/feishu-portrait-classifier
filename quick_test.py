#!/usr/bin/env python3
"""
快速测试分类逻辑：直接用真实提示词文本测试
"""
import sys
sys.path.insert(0, "/Users/da/.workbuddy/skills/feishu-portrait-classifier")

from classify import classify, extract_text_from_prompt

# 测试用例：从你表里摘取的真实提示词文本
tests = [
    {
        "name": "金发工作室人像（记录1）",
        "prompt": '{"style": "ultra-realistic studio portrait", "subject": {"gender": "female", "age": "young adult", "pose": "leaning slightly forward"}}',
        "translation": "超写实工作室肖像，主体性别女性，年轻成人",
        "category": "金发, 俏皮, 人像, 时尚, 写实",
        "expected_category": "女性人像",
        "expected_type": "写实人像摄影",
    },
    {
        "name": "地中海对镜自拍（记录2）",
        "prompt": "Young woman early 20s, dark hair high ponytail, white two-piece set, mirror selfie, outdoor terrace, Mediterranean",
        "translation": "年轻女性20岁出头，深色头发高马尾，白色两件套，镜子自拍，户外露台，地中海",
        "category": "时尚博主, 对镜自拍, 地中海风, 超写实, 白色穿搭",
        "expected_category": "女性人像",
        "expected_type": "时尚商业模特",
    },
    {
        "name": "冬季雪林（记录3）",
        "prompt": "Ultra-realistic winter portrait of a young woman, platinum blonde, snowy forest, bright natural daylight",
        "translation": "超写实冬季年轻女性人像，铂金色，雪林，明亮自然日光",
        "category": "雪景, 人像, 时尚, 写实, 冬日",
        "expected_category": "女性人像",
        "expected_type": "写实人像摄影",
    },
    {
        "name": "健身房双人（记录4）",
        "prompt": '{"subjects": {"left_model": {}, "right_model": {}}, "environment": {"location": "modern gym"}, "shot": {"composition": "mirror selfie, dual full-body shot"}}',
        "translation": "两个模特，现代健身房，镜子自拍双全身镜头",
        "category": "对镜自拍, 健身房, 超写实, 运动穿搭",
        "expected_category": "多人/双人",
        "expected_type": "",
    },
    {
        "name": "赛博朋克水彩（记录5）",
        "prompt": "preserve facial features of the person, neon cyberpunk watercolor fusion illustration, face painted softly in watercolor",
        "translation": "保留人物面部特征，霓虹赛博朋克水彩融合插画，面部柔和水彩",
        "category": "水彩风, 赛博感, 霓虹光, 未来感, 艺术照",
        "expected_category": "女性人像",  # 实际是人像，但表里标记为非人像
        "expected_type": "艺术写真",
    },
    {
        "name": "男性人像测试",
        "prompt": "A handsome man in suit, professional headshot, office background, confident expression",
        "translation": "穿着西装的帅气男性，专业头像，办公室背景，自信表情",
        "category": "男性, 职场, 西装",
        "expected_category": "男性人像",
        "expected_type": "",
    },
    {
        "name": "产品非人像测试",
        "prompt": "Product photography of a coffee cup on wooden table, soft natural lighting, minimalist style",
        "translation": "木桌上咖啡杯产品摄影，柔和自然光，极简风格",
        "category": "产品, 静物, 咖啡",
        "expected_category": "非人像",
        "expected_type": "",
    },
]

print("=" * 60)
print("🧪 分类逻辑测试")
print("=" * 60)

correct_cat = 0
correct_type = 0

for t in tests:
    result = classify(t["prompt"], t["translation"], t["category"])
    cat_ok = result["image_category"] == t["expected_category"]
    type_ok = result["portrait_type"] == t["expected_type"]

    if cat_ok:
        correct_cat += 1
    if type_ok or not t["expected_type"]:
        correct_type += 1

    status_cat = "✅" if cat_ok else "❌"
    status_type = "✅" if type_ok else "❌"

    print(f"\n📌 {t['name']}")
    print(f"   图片大类: {result['image_category']} {status_cat} (期望: {t['expected_category']})")
    print(f"   人像类型: {result['portrait_type'] or '—'} {status_type} (期望: {t['expected_type'] or '—'})")
    print(f"   风格标签: {result['style_labels'] or '—'}")

print(f"\n" + "=" * 60)
print(f"准确率: 图片大类 {correct_cat}/{len(tests)} | 人像类型 {correct_type}/{len(tests)}")
print("=" * 60)
