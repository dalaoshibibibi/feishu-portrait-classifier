#!/usr/bin/env python3
"""
测试分类逻辑：用真实数据验证准确率
"""
import json
import sys
sys.path.insert(0, "/Users/da/.workbuddy/skills/feishu-portrait-classifier")

from classify import classify_record, extract_text_from_prompt

# 5条真实记录（从用户表中读取）
test_records = [
    {
        "name": "记录1: 金发工作室人像",
        "提示词": '{"style": "ultra-realistic studio portrait", "subject": {"gender": "female", "age": "young adult", "pose": "leaning slightly forward toward the camera", "expression": "playful, flirty", "facial_details": {"wink": true, "tongue_out": true, "freckles": "natural across fair skin", "makeup": {"blush": "soft pink", "lips": "glossy"}}, "hair": {"color": "blonde", "length": "long", "part": "side-parted", "style": "falling naturally over shoulders"}, "outfit": {"dress": "off-shoulder fitted black dress", "jewelry": {"earrings": "long dangling gold earrings", "necklaces": "layered gold necklaces with small heart pendant"}}}, "environment": {"setting": "studio", "background": "clean minimal light neutral tones"}, "lighting": {"type": "soft diffused studio lighting", "shadows": "smooth natural shadows"}, "camera": {"lens": "50mm", "aperture": "f/1.8", "depth_of_field": "shallow"}, "quality": {"resolution": "high resolution", "detail": "ultra-detailed", "skin_texture": "photorealistic", "focus": "sharp focus", "photography_style": "high fashion lifestyle photography"}}',
        "提示词翻译对照": '{"主体": {"性别": "女性", "年龄": "年轻成人"}}',
        "分类": "金发, 俏皮, 人像, 时尚, 写实",
        "已有_图片大类": "女性人像",
        "已有_人像类型": "写实人像摄影",
    },
    {
        "name": "记录2: 地中海风对镜自拍",
        "提示词": 'Young woman, early 20s, olive complexion, highly photogenic. Dark hair styled into a sleek, tight, high ponytail. A white two-piece set made from a highly textured, shimmering lurex fabric. Mirror selfie. Bright, modern, minimalist outdoor terrace. Mediterranean aesthetic.',
        "提示词翻译对照": "年轻女性，20岁出头，橄榄色皮肤。深色头发梳成高马尾。白色两件套，闪亮面料。镜子自拍。明亮现代极简户外露台。地中海美学。",
        "分类": "时尚博主, 对镜自拍, 地中海风, 超写实, 白色穿搭",
        "已有_图片大类": "女性人像",
        "已有_人像类型": "写实人像摄影",
    },
    {
        "name": "记录3: 冬季雪林人像",
        "提示词": "Ultra-realistic winter portrait of a young woman, platinum blonde long straight hair, fair porcelain skin, snowy forest, pine trees, bright natural daylight, fashion photography",
        "提示词翻译对照": "超写实冬季年轻女性人像，铂金色长直发，白皙陶瓷肌肤，雪林，松树，明亮自然日光，时尚摄影",
        "分类": "雪景, 人像, 时尚, 写实, 冬日",
        "已有_图片大类": "女性人像",
        "已有_人像类型": "写实人像摄影",
    },
    {
        "name": "记录4: 健身房双人镜自拍",
        "提示词": '{"subjects": {"left_model": {"build": "fit, curvy athletic physique"}, "right_model": {"build": "fit, curvy athletic physique"}}, "environment": {"location": "modern gym"}, "shot": {"composition": "mirror selfie, dual full-body shot, both subjects side by side"}}',
        "提示词翻译对照": "两个模特并排背对相机，完整反射可见。现代健身房。",
        "分类": "对镜自拍, 健身房, 超写实, 运动穿搭, 身材曲线",
        "已有_图片大类": "多人/双人",
        "已有_人像类型": "写实人像摄影",
    },
    {
        "name": "记录5: 赛博朋克水彩人像",
        "提示词": "Use the uploaded reference image to preserve 100% of the facial features, identity, age, skin tone, expression of the person. Create a neon cyberpunk watercolor fusion illustration: face painted softly in watercolor while surrounded by glowing neon light effects.",
        "提示词翻译对照": "使用上传的参考图像来100%保留人物的面部特征、身份、年龄、肤色和表情。创建一幅霓虹赛博朋克水彩融合插画",
        "分类": "水彩风, 赛博感, 霓虹光, 未来感, 艺术照",
        "已有_图片大类": "非人像",
        "已有_人像类型": "艺术写真",
    },
]

print("=" * 60)
print("🧪 分类逻辑测试（5条真实记录）")
print("=" * 60)

for rec in test_records:
    print(f"\n📌 {rec['name']}")
    result = classify_record(
        rec["提示词"],
        rec["提示词翻译对照"],
        rec["分类"],
    )
    print(f"   图片大类: {result['image_category']}  (已有: {rec['已有_图片大类']})")
    print(f"   人像类型: {result['portrait_type'] or '—'}  (已有: {rec['已有_人像类型']})")
    print(f"   风格标签: {result['style_labels'] or '—'}")

    # 判断准确率
    cat_match = result["image_category"] == rec["已有_图片大类"]
    type_match = (result["portrait_type"] or "") == rec["已有_人像类型"]
    print(f"   判定: 图片大类{'✅' if cat_match else '❌'}  人像类型{'✅' if type_match else '❌'}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
