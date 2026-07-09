#!/usr/bin/env python3
"""
飞书多维表格人像素材自动分类脚本 v17
=====================================
v17 TF-IDF 加权 + 置信度评分（2026-07-02）：
  - TF-IDF词权重：从6836条结果计算每个关键词的区分度权重，人像信号词权重1.0~3.0
  - 置信度评分：对抗评分差值经sigmoid归一化为0~1置信度
  - 分类引擎v16完全兼容：零回归（4226人像/2309非人像/301待确认）
  - LLM二次判定脚本：低置信度记录自动调用LLM复核

v15 填充率优化（2026-07-02）：
  - PORTRAIT_TYPE_KEYWORDS大幅扩充：新增"运动/活力人像"类型+每类补充20-50个中文高频词
  - STYLE_LABEL_KEYWORDS大幅扩充：每个标签补充10-30个常见中文描述词（窗光/日系空气感/夜间/高调/商业布光等）
  - portrait_type对所有性别填报（原仅女性）
  - 人像类型填充率: 84.1%→89.6%；风格标签填充率: 69.9%→86.2%

v14 新增（2026-07-01）：
  - "避免"加入负向提示标记；JSON "negative_prompt"字段跳过
  - ABSOLUTE否定前缀检测（不要/避免/无/no）
  - DUAL/MULTI触发has_portrait_signal
  - "真人"加入PORTRAIT_CONTEXT；"可爱美学"→LAYOUT；"胡茬下颌线"→MALE

v13 新增（2026-07-01）：
  - 新增 PORTRAIT_CONTEXT 中性人像信号词表（p_score≥2触发）
  - "拼贴海报/多图拼贴海报"→LAYOUT；"水墨画"收紧；"chibi"→LAYOUT
  - ABSOLUTE新增：网络漫画/webcomic/webtoon/手绘韩系/儿童读物/故事书品质/羊毛毡/刺绣艺术/手工刺绣/动漫写实/动漫写实主义/anime realism/分镜序列/storyboard sequence
  - STRONG新增：信息图/infographic/布光图/摄影布光/图形化视觉/半调网点/异形立牌/互动打卡/打卡装置/头套式/吉祥物/mascot/毛绒玩具
  - 修复7类273条非人像误判为"人像"

v11 架构变更（2026-07-01）：
  - 新增 NON_PORTRAIT_LAYOUT 独立词表（排版/布局/赛事词），有人像信号时计0分
  - "分镜"从绝对拦截层下移到 LAYOUT 词表
  - "friends/朋友/together/both/party"从多人词表移除（单人场景频繁误触）
  - 输出格式改为：image_category(人像/非人像/待确认) + gender(女性/男性/不确定) + people_count(单人/双人/多人)
  - 绝对拦截层精简，只保留"出现即铁证"的词
  - "然后"从绝对拦截层移除（过于常见）

v10 核心改进：
  - 新增 _strip_negative_section() 函数：剔除"负向提示词/负面提示/negative prompt"后的内容
  - 非摄影艺术风格绝对拦截层（水墨/水彩/素描/插画/赛璐璐/拼贴海报）

v8 核心改进：
  - 新增「绝对拦截层」：动画/CG/剧情类关键词出现1次即拦截
  - 新增「无附件检测」：女性人像提示词但无附件 → 降级为待确认
  - 修复「风格标签」误匹配：精确匹配代替子串匹配
"""

import argparse
import json
import sys
import re
import math
import os
from collections import Counter

# ============================================================
# v17: TF-IDF 词权重加载
# ============================================================
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights_v17.json")
TFIDF_WEIGHTS = {}

def _load_weights():
    """加载TF-IDF词权重（失败时回退到等权1.0）"""
    global TFIDF_WEIGHTS
    try:
        with open(WEIGHTS_PATH) as f:
            raw = json.load(f)
        # 展平：词 → 权重
        flat = {}
        for list_name, kws in raw.items():
            for kw, w in kws.items():
                flat[kw.lower()] = w
        TFIDF_WEIGHTS = flat
    except Exception:
        TFIDF_WEIGHTS = {}

_load_weights()

# v18: 逐层埋点统计（main 中重置）
LAYER_STATS = Counter()        # decided_by 各层决定的记录数
LAYER_HIT_TOTALS = Counter()   # 各层命中总数


def _wscore(keywords, text):
    """
    v17: TF-IDF 加权评分，仅用于人像信号词表（FEMALE/MALE/PORTRAIT_CONTEXT）。
    权重范围 1.0~3.0，只增强不强词，不削弱。
    非人像信号词表（STRONG/LAYOUT/NON_PORTRAIT）保持原等权1分。
    """
    text_lower = text.lower()
    total = 0.0
    for kw in keywords:
        kw_lower = kw.lower()
        if kw_lower in text_lower:
            w = TFIDF_WEIGHTS.get(kw_lower, 1.0)
            # 只允许权重≥1.0（只增强，不削弱），兼容等权基线
            total += max(1.0, w)
    return total


# ============================================================
# 分类关键词库
# ============================================================

# ============================================================
# 绝对拦截词库（v8新增）
# 优先级最高：出现1次即判为非人像，不参与评分
# v11精简：只保留"出现即铁证"的词
# ============================================================
NON_PORTRAIT_ABSOLUTE = [
    # ----- 动画/风格化（只要出现就非人像） -----
    "2D动画", "2D 动画", "3D动画", "3D 动画",
    "粘土动画", "定格动画", "stop-motion",
    "赛璐璐阴影", "cel-shaded", "cel shaded",
    "2D动画电影",
    # v11移除：不能确认"赛璐璐"就一定是非人像（赛璐璐上色也是插画风格）
    # 保留"赛璐璐阴影"和"cel-shaded"，那些才明确是非人像
    # v16修复：移除"CGI"/"cgi rendering"（AI提示词常用于"照片级真实CGI混合流水线"，移至STRONG）
    # v17修复：移除"3D CG"/"虚幻引擎"/"动画风格"等（描述渲染过程或参考风格，非内容类型→移至STRONG）
    # ----- CG/渲染（非真人照片） -----
    # v17修复：移除"虚幻引擎"/"unreal engine"/"3D CG"/"3D CG风格"
    #（同CGI逻辑→渲染引擎名不决定内容类型，移至STRONG）
    # ----- CG/渲染（非真人照片） -----
    "CG渲染", "CG风格", "CG角色", "CG图像",
    "CGI、虚幻",
    # v17修复：明确声明"卡通/无写实主义"的内容应归非人像
    "扁平卡通", "无写实主义", "无3d渲染", "无绘画式阴影",
    # v17修复：明确教程对比海报/调色教程类不是人像写真
    "调色教程", "教程对比海报",
    # ----- 分镜头/剧情叙事（不是单张写真）-----
    # v11修复："分镜"移到NON_PORTRAIT_LAYOUT（杂志排版术语也常用）
    # 仅保留"分镜头脚本"和明确的剧情词
    "惊悚片", "手持摄影机", "摇晃的手持摄影",
    "开场是", "开场一位", "开场,", "开场，",
    "分镜头脚本", "分镜头描述", "分镜头说明",
    "轰地关上", "砰地关上", "冲下",
    "剧本",
    # v17移除："sequence scene"/"movie scene"/"scene sequence"（描述电影场景，但人物写真也常用作场景参考→移至STRONG）
    # v12新增：明确非摄影的艺术/插画/手绘风格
    "网络漫画", "webcomic", "webtoon",
    "手绘韩系", "韩系网络漫画",
    "儿童读物", "童话故事书", "故事书品质", "故事书插画", "童话书插画",
    "羊毛毡", "针刺毡",
    "刺绣艺术", "手工刺绣", "纺织艺术",
    "动漫写实", "动漫写实主义", "anime realism", "anime realistic",
    # 分镜序列（v12新增：明确的故事帧序列，不是排版参考）
    "分镜序列", "storyboard sequence",
    # ----- v10新增：明确非摄影艺术风格 ----"
    "水墨艺术风格", "水墨风格", "水墨画风格", "水墨插画",
    "水墨时装插画", "东方水墨",
    "水彩风格", "水彩画", "油画风格", "油画",
    "素描风格", "素描美学", "素描感", "素描面容", "木炭素描",
    "插画风格", "illustration style",
    "半写实插画", "时装插画", "东方插画", "矢量插画",
    "二次元插画", "动漫插画", "anime illustration",
    "动漫风格", "半写实动漫风格", "anime style",
    "手绘风格", "手绘线条", "hand-drawn style", "手绘艺术",
    "概念艺术", "concept art",
    "赛璐璐上色", "赛璐璐风格",
    "混合媒材剪贴", "剪贴艺术", "混合媒材",
    "速写日志", "速写风格",
    "宣纸质感", "纸纹颗粒",
    # v17移除："艺术海报"（格式词不决定内容，真实人像也用"展览主视觉"→移至LAYOUT）
    # ----- 产品/纯摆拍（无人像） -----
    "护肤品的ins风摆拍", "种草封面",
    "纯摆拍", "ins风摆拍", "xhs种草",
]

# ============================================================
# 非人像强拦截词库（高优先级，命中≥2即打回）
# v11修复：移除了排版/布局/赛事类词（移入NON_PORTRAIT_LAYOUT）
# ============================================================
NON_PORTRAIT_STRONG = [
    # 产品 & 食物
    "产品", "product", "商品", "食物", "food", "美食", "菜品", "dish", "餐盘",
    "饮料", "beverage", "咖啡", "coffee", "dessert", "甜点", "食材",
    "农产品", "product photography", "packaging", "包装",
    "bitten", "咬了一口", "餐盘中的",
    "白色盘子", "盘子",
    "酱汁", "sauce", "splatter",
    # 植物 & 自然（仅保留明确无人像的词）
    "植物摄影", "花卉特写", "植物特写", "纯植物", "植物静物",
    "果树", "fruit tree", "种植", "栽培",
    # 建筑 & 室内（无人像时）
    "建筑", "architecture", "building", "室内设计", "interior design",
    "平面图", "floor plan", "户型", "装修", "空间设计",
    # 概念 & UI
    "ui", "ux", "界面", "interface", "dashboard",
    "logo", "品牌设计", "brand design",
    "concept design", "design system",
    "kneaded clay", "icon style",
    # 3D 渲染
    "3d render", "3d rendering", "3d model",
    "stylized design", "stylized model",
    # 动漫/风格化
    "pixar", "pixar-style", "pixar style", "3d pixar", "pixar-inspired",
    "皮克斯", "皮克斯风格", "皮克斯品质",
    "cartoon", "3d cartoon",
    "卡通",
    "anime",
    "动漫",
    "manga", "manga style",
    "漫画", "漫画风格",
    "stylized", "stylised",
    "风格化",
    "fantasy",
    "奇幻",
    "超现实",
    "semi-realistic style",
    "半写实风格",
    "3d illusion", "3d effect", "3d render style",
    "3D错觉", "3D效果", "3D渲染风格",
    # 纯风景/场景
    "landscape", "scenery", "景色",
    # 微距
    "macro photograph", "macro photo", "微距",
    "brushstroke", "impasto", "颜料",
    "metallic paint", "metallic sheen",
    # 艺术概念（无人物）
    "still life", "静物",
    "雕塑", "sculpture", "雕像",
    "从下方仰望", "view from under", "looking up from",
    # 模板化提示词
    "visualize input", "create a typographic", "place your product",
    "[product", "[brand]", "[object]", "[food]",
    "[logo]", "[subject]",
    "sample text", "dummy text", "lorem ipsum",
    # 横幅/社交媒体
    "banner", "twitter banner", "social media banner", "web banner",
    "trophy", "cup", "championship", "fifa", "sports",
    "stadium", "arena", "fireworks", "celebration",
    "gold", "golden", "trophy", "award", "prize",
    # 日文
    "キャラクター", "衣装", "診断", "コーデ", "ビジュアル", "リファレンス",
    "参照画像", "特別衣装", "パーソナル", "コーデ診断", "超高密度",
    # Midjourney/Niji
    "midjourney", "niji", "--sref", "--srefs", "sref", "srefs",
    # AI生成
    "ai art", "ai image", "text to image",
    "stable diffusion", "dall-e", "midjourney prompt",
    # 社交媒体帖子
    "twitter post", "instagram post", "tiktok post",
    "social media post", "social media banner", "web banner",
    # 涂鸦/手绘混搭
    "涂鸦", "graffiti", "doodle",
    "贴纸", "sticker", "自拍框", "selfie frame",
    "手绘元素", "hand-drawn",
    "社交媒体卷轴", "social media reel",
    # 古风角色海报
    "角色海报", "仙侠", "古偶", "古偶女主",
    "唐风", "幻想审美", "幻想美人图", "幻想古装",
    "发冠", "步摇", "花钿", "红宝石点缀",
    "宫廷幻想",
    "精修角色", "精修角色写真",
    # 其他
    "静物摄影",
    "小红书", "种草",
    "产品静物",
    # v11新增：从绝对拦截层下移的词
    "然后",
    # v12新增：信息图/教程/设计说明
    "信息图", "infographic", "图形化视觉",
    "布光图", "布光方法", "摄影布光", "布光教育",
    "教程", "tutorial", "教育信息图", "教程信息图",
    "异形立牌", "互动打卡", "打卡装置", "头套式",
    "拍照打卡", "拍照装置", "镂空开孔", "异形轮廓",
    "设计效果图",
    # 吉祥物/mascot
    "吉祥物", "mascot", "毛绒玩具", "吉祥物造型",
    # v16新增：从ABSOLUTE下移的CGI/渲染词（AI提示词中常描述生产过程，移至STRONG后可被评分层挽救）
    "CGI", "cgi rendering", "octane", "octane render",
    # v17新增：从ABSOLUTE下移的渲染引擎/3D词（描述生产过程而非内容类型）
    "unreal engine", "虚幻引擎", "unreal",
    "3DCG", "3D CG", "3d cg", "3D CG风格",
    "动画风格", "动画电影", "动画画面", "动画片",
    "movie scene", "sequence scene", "scene sequence",
]

# ============================================================
# 排版/布局/赛事类词表（v11新增）
# 分离这些词的原因是：它们描述的是图片的FORMAT（海报/杂志/拼贴）
# 但不意味着内容不是人像。有人像信号时这些词计0分。
# 无人像信号时仍参与强拦截。
# ============================================================
NON_PORTRAIT_LAYOUT = [
    # 展板/排版/信息设计
    "排版", "typographic", "typography", "infographic",
    "展板", "展示板", "信息设计", "博物馆级", "指南",
    # 字体/标题
    "字体", "font", "思源", "黑体", "宋体",
    "标题", "主标题", "副标题",
    # 海报
    "poster", "海报",
    "品牌大片", "brand campaign", "brand poster",
    "杂志封面", "magazine cover",
    # v14下移：可爱美学描述的是氛围/风格而非内容类型
    "可爱美学",
    # v17下移：艺术海报/展览主视觉是格式词，不改变内容
    "艺术海报", "展览主视觉",
    # v13修复：从ABSOLUTE下移的拼贴词（真实人像也常使用拼贴格式）
    "拼贴海报", "海报拼贴", "多图拼贴海报",
    # 拼贴/多宫格
    "拼贴", "collage", "拼接", "拼貼", "拼贴画",
    "照片拼贴", "photo collage",
    "垂直堆叠", "vertical stack",
    "九宫格", "四宫格", "4宫格", "3x3", "2x2", "3×3", "2×2", "4×4",
    "6格", "9格", "网格布局", "grid layout",
    "多张照片", "multiple photos", "多张图片", "multiple images",
    "triptych", "diptych", "三连", "三联画", "多联画",
    "split into", "分成", "分为",
    "由4张", "由3张", "由2张",
    "四联", "四格", "多格",
    # 分层/多重曝光
    "分层", "多层", "多重曝光", "multiple exposure",
    "蒙太奇", "montage",
    # 板块标注
    "板块 1", "板块 2", "板块 3", "板块 4",
    "次级构图", "次要构图", "中心构图",
    # 运动赛事/活动 (不意味着非人像)
    "世界杯", "world cup", "世界杯主题", "世界杯海报",
    "赛事海报", "体育海报", "运动海报",
    "足球编辑活动海报", "运动编辑活动",
    "足球宝贝", "cheerleader",
    "应援围巾", "应援服", "球迷", "fans cheering",
    # v13下移：chibi/q版通常是格式/设计元素，不改变内容本质
    "chibi", "chibi style", "q版",
    # v11：从ABSOLUTE下移的"分镜"（杂志排版术语也常用）
    "分镜",
]

# ============================================================
# v18 新增：主体判定 / 含人像艺术词 / 命名实体性别
# ============================================================

OBJECT_SUBJECT_SIGNALS = [
    "产品摄影", "产品静物", "产品图", "商品摄影", "商品图", "包装设计", "包装图",
    "纯摆拍", "产品摆拍", "商品展示", "电商产品", "电商产品图", "packshot",
    "product photography", "product shot", "product image", "packaging design",
    "美食摄影", "食物摄影", "菜品图", "食品摄影",
    "建筑摄影", "室内设计", "landscape photography", "风景摄影",
]


def _judge_subject(text, has_female, has_male, p_score, has_dual, has_multi, s_score, l_score):
    """v18 P0-1: 判断描述的主角是否为「人」。product/包装等出现且无明确人像主体词→object。"""
    t = text.lower()
    has_object_subject = any(kw.lower() in t for kw in OBJECT_SUBJECT_SIGNALS)
    person_subject_words = ["肖像", "写真", "人像摄影", "人物摄影", "人像写真", "面部",
        "face", "facial", "headshot", "bust", "人物特写", "person portrait",
        "portrait of", "人像海报", "人物海报"]
    has_person_subject_word = any(kw.lower() in t for kw in person_subject_words)
    if has_object_subject and not has_person_subject_word:
        return "object"
    if has_female or has_male or p_score >= 2 or has_dual or has_multi:
        return "person"
    return "ambiguous"


def _check_female_contextual(text: str) -> int:
    """v18.1: 跨领域形容词的上下文验证。
    '清透''优雅''elegant' 这三个词在女性人像和设计/产品提示词中都高频出现。
    只有当其在 ±80 字符窗口内能找到人像硬信号锚点时才计入女性分数。
    返回：通过验证的上下文词数量。
    """
    text_lower = text.lower()
    # 先找锚点位置
    anchor_positions = []
    for aw in FEMALE_ANCHOR_WORDS:
        aw_l = aw.lower()
        pos = 0
        while True:
            idx = text_lower.find(aw_l, pos)
            if idx == -1:
                break
            anchor_positions.append(idx)
            pos = idx + len(aw_l)
    if not anchor_positions:
        return 0  # 无锚点 → 上下文词不计数

    count = 0
    for cw in FEMALE_CONTEXTUAL:
        cw_l = cw.lower()
        pos = 0
        while True:
            idx = text_lower.find(cw_l, pos)
            if idx == -1:
                break
            # 检查是否在任意锚点的 ±80 字符内
            WINDOW = 80
            if any(abs(idx - a) <= WINDOW for a in anchor_positions):
                count += 1
                break  # 该词只需命中一次
            pos = idx + len(cw_l)
    return count


# v18 P1a: 含人像的艺术/角色词——有 portrait 信号时计0，否则按 STRONG*3 参与
NON_PORTRAIT_ARTIFACT = [
    "illustration", "插画", "character portrait", "character design", "character illustration",
    "角色肖像", "角色设计", "角色插画", "avatar", "3d avatar", "digital avatar",
    "头像", "3D头像", "数字头像", "digital art", "digital illustration", "digital portrait",
    "数字艺术", "数字插画", "数字肖像", "concept art", "concept character", "概念艺术",
    "概念角色", "semi-realistic", "半写实", "3d character", "3d art", "3d illustration",
    "3d style", "3D角色", "3D艺术", "3D插画", "3D风格", "anime illustration", "动漫插画",
    "二次元插画", "肖像插画", "时装插画", "东方插画", "矢量插画", "半写实插画",
    "动漫风格", "anime style", "手绘风格", "hand-drawn style", "手绘艺术",
]


# v18: 命名实体性别兜底（仅修已知误判，不扩大范围）
NAME_GENDER = {"elon musk": "男性", "马斯克": "男性", "特朗普": "男性",
               "donald trump": "男性", "泰勒斯威夫特": "女性", "taylor swift": "女性"}

# 女性人像关键词
# v9更新：大幅补充中文高频人像关键词
FEMALE_KEYWORDS = [
    # 基础称谓（英文保留）
    "女性", "女孩", "女士", "年轻女性",
    "woman", "female", "girl", "lady", "her", "she", "women",
    # v9新增：中文整体描述
    "成年女性", "少女", "女性角色", "女性模特", "女模特", "美女",
    # 五官/身体特征（v9新增）
    "五官", "锁骨", "盘发", "碎发", "披肩发", "香肩", "高马尾", "丸子头",
    "麻花辫", "发髻", "刘海", "辫子", "卷发", "长发", "直发",
    "发饰", "头饰",
    # 服装/配饰（v9新增）
    "吊带", "抹胸", "披帛", "薄纱", "蕾丝",
    "连衣裙", "长裙", "短裙", "礼服", "婚纱", "汉服", "古装", "旗袍",
    "高跟鞋",
    # 饰品（v9新增）
    "耳环", "项链", "首饰",
    # 妆容/护肤（v9新增中文化妆词）
    "腮红", "唇妆", "眼妆", "淡妆", "裸妆", "粉调",
    "白开水妆", "伪素颜", "通透",
    # 气质风格（v9新增）
    "甜美", "温柔", "清纯", "纯欲", "清冷", "元气",
    "少女感", "柔美", "氧气感", "清新",
    # 皮肤相关（v9新增 - 特指人像描写）
    "白皙", "肤质", "肤色",
    # 英文保留
    "身穿", "cosplay", "妆容", "护肤", "自拍",
    "beauty", "makeup", "skincare",
    "fashion", "posing", "pretty",
    # 高确定性女性描述
    "金发", "blonde", "红唇", "高跟鞋",
    "她穿着", "she wears", "她坐在", "she sits", "她站在",
    "苗条", "slim", "性感", "sexy",
    "美丽", "beautiful", "漂亮",
]

# v18.1: 跨领域形容词 — 在女性人像中高频，但在设计/产品/排版领域也高频。
# 需要上下文验证：避免提词"图形化清透视觉效果"中被当成女性信号。
FEMALE_CONTEXTUAL = [
    "清透",   # 女性: "清透底妆"; 设计: "清透的画面"
    "优雅",   # 女性: "优雅的气质"; 设计: "优雅的排版"
    "elegant",  # 同上
]

# 人像硬信号锚点词 — 出现这些词证明"这里确实有人"
# FEMALE_CONTEXTUAL 中的词只有在其 ±80 字符窗口内找到锚点时才计入分数
FEMALE_ANCHOR_WORDS = [
    "女性", "女人", "女孩", "美女", "女模特", "少女", "woman", "girl", "lady",
    "模特", "model", "她", "she", "her",
    "男性", "男人", "男孩", "man", "male", "boy", "他", "he", "his",
    "人物", "人像", "肖像", "面部", "portrait", "face", "facial",
    "穿着", "身穿", "wear", "wearing", "wears",
    "妆容", "makeup", "肤色", "肤质", "皮肤",
]

MALE_KEYWORDS = [
    "男性", "男子", "男士", "他",
    "man", "male", "guy", "he", "his", "gentleman",
    "胡须", "胡子", "胡茬", "beard", "mustache",
    "胡茬下颌线",
    "西装", "suit", "正装", "球星", "athlete",
    "handsome", "帅哥", "壮", "健壮", "strong build",
]

# v11修复：移除"friends/朋友"（单人描述中38次误判vs14次正确）
# 移除"together"（107次多数为句式连接词）
# 移除"both"（331次多数为JSON结构词"both the subject and background"）
# 移除"party"（15次多数为"party makeup/party outfit"单人场景）
# 新增精确的多人描述词
DUAL_PEOPLE_KEYWORDS = [
    "双人", "两人", "情侣", "一对",
    "two people", "couple", "dual", "two models",
    "闺蜜",
]

MULTI_PEOPLE_KEYWORDS = [
    "一群人", "group", "crowd",
    "多人合照",
]

# 保留原有非人像关键词（但优先级低于 STRONG）
NON_PORTRAIT_KEYWORDS = [
    "风景", "建筑", "静物", "产品", "食物", "动物",
    "landscape", "building", "product", "food", "animal",
    "still life", "architecture", "scene", "object",
    "微距", "macro", "3d", "渲染", "render",
    "画笔", "笔触", "icon", "图标",
    "设计", "design", "排版", "材质",
]

# ============================================================
# 中性人像信号词表（v13新增）
# 用于检测"这里描述的是一个人"但有没明确性别的场景。
# 命中这些词时提供弱人像信号（+1分/词），
# 避免无性别关键词时LAYOUT/STRONG词的3倍权重压制。
# ============================================================
PORTRAIT_CONTEXT = [
    # 人像/摄影类
    "肖像", "写真", "摄影", "人像",
    "面部", "脸庞", "人脸",
    "人物", "人体",
    # 人物身份/职业
    "模特", "演员", "球员", "运动员",
    "人士", "主角", "代言人",
    # 衣着/姿态（暗示有人）
    "穿着", "身穿", "戴上",
    "扮演", "饰演", "装扮",
    "真人", "真实人物", "真人版",
    "摄影棚", "棚拍", "棚内", "影棚背景",
    "电影级", "电影质感", "商业摄影",
    "摆姿势", "摆拍", "拍照",
    "姿势", "pose",
    "站姿", "坐姿",
]

PORTRAIT_TYPE_KEYWORDS = {
    "写实人像摄影": ["生活化", "居家", "自然光", "日常随拍", "超写实", "realistic", "natural light", "everyday", "candid", "lifestyle", "casual", "home", "relaxed", "daily", "ultra-realistic", "photorealistic", "纪录片", "纪实", "真实摄影", "高清真实", "抓拍", "生活照", "生活感", "随拍", "snapshot"],
    "时尚商业模特": ["服装展示", "杂志大片", "商业代言", "穿搭模特", "fashion", "editorial", "commercial", "outfit", "clothing", "model", "brand", "campaign", "catalog", "style", "穿搭", "时尚", "商业摄影", "广告大片", "品牌代言", "杂志封面", "社论", "高级定制", "高定", "奢侈品", "商业人像", "代言人", "香水广告", "活动海报", "品牌海报", "运动广告", "时尚海报", "luxury", "editorial portrait"],
    "艺术写真": ["影楼写真", "创意光影", "氛围感", "艺术人像", "artistic", "mood", "creative lighting", "fine art", "dreamy", "surreal", "ambient", "watercolor", "illustration", "融合", "暗黑系", "新中式写真", "东方美学", "写意", "情绪", "梦幻", "意境", "光影艺术", "艺术摄影", "艺术创作"],
    "美妆/护肤人像": ["护肤", "彩妆", "妆容特写", "美妆自拍", "makeup", "cosmetic", "skincare", "beauty", "lipstick", "foundation", "blush", "eyeshadow", "妆容", "唇妆", "眼妆", "底妆", "腮红", "裸妆", "淡妆", "美妆"],
    "Cosplay/角色人像": ["cos", "cosplay", "影视角色", "动漫人物", "anime character", "game character", "superhero", "costume", "role play", "影视", "角色扮演", "扮演", "饰演", "动漫改编", "真人版", "红毯", "首映"],
    "职场/商务人像": ["西装", "办公室", "职场", "商务正装", "suit", "office", "business", "professional", "workplace", "corporate", "work", "商务", "职业", "正装", "领带", "衬衫"],
    "古风/国风人像": ["汉服", "古装", "新中式", "国风", "古风布景", "hanfu", "traditional chinese", "ancient style", "chinese traditional", "dynastic", "新中式", "古风", "唐代", "宋代", "明清", "旗袍", "马面裙", "传统服饰", "东方古典"],
    "运动/活力人像": ["运动摄影", "运动员", "球员", "球星", "athlete", "sports", "足球", "篮球", "网球", "世界杯", "奥运会", "国家队", "球衣", "运动服", "体育", "健身", "户外运动", "跑步", "运动品牌", "赛场", "足球运动员"],
}

# ===== v8改进：风格标签关键词——精确匹配，避免子串误触 =====
# v15扩展：大幅补充中文高频场景/光影词，覆盖"窗光/日系空气感/夜间/高调/商业布光"等
STYLE_LABEL_KEYWORDS = {
    "自然光": ["自然光", "natural light", "daylight", "sunlight", "soft light", "bright daylight", "窗光", "窗边", "窗景", "日光", "自然光线", "阴天光", "柔和自然", "清晨光", "午后光", "太阳光", "室外光", "户外光"],
    "暖光": ["暖光", "warm light", "warm tone", "golden hour", "sunset", "黄昏", "暖调", "暖色", "黄金时段", "日落", "夕阳", "金色光", "暖黄", "琥珀色"],
    "冷光": ["冷光", "cool light", "cool tone", "blue tone", "moonlight", "月光", "冷调", "冷色", "蓝调", "冷白", "冷色温"],
    "闪光灯": ["闪光灯", "flash photography", "strobe light", "studio flash", "on-camera flash", "直闪", "硬光", "闪光", "机顶闪", "离机闪", "补光灯"],
    "胶片感": ["胶片感", "film grain", "analog film", "35mm photo", "film texture", "film look", "胶片", "胶卷", "film", "胶片质感", "菲林", "柯达", "portra", "film photography"],
    "赛博朋克": ["赛博朋克", "cyberpunk", "synthwave", "霓虹", "霓虹灯", "赛博"],
    "室内居家": ["室内居家", "indoor", "home setting", "apartment room", "bedroom", "living room", "室内", "居家", "家居", "卧室", "床上", "房间", "客厅", "室内环境", "居家感", "室内光"],
    "咖啡馆": ["咖啡馆", "cafe interior", "coffee shop", "咖啡店", "咖啡馆", "奶茶", "甜品店", "咖啡厅", "cafe"],
    "居酒屋": ["居酒屋", "izakaya", "japanese pub", "日式居酒屋", "日式小店"],
    "街头户外": ["街头户外", "street photography", "outdoor", "urban street", "城市街道", "outside", "城市", "街头", "户外", "公园", "街道", "沙滩", "海边", "海滩", "户外风景", "大街", "马路", "街拍", "城市街头", "城市户外"],
    "影棚": [" studio ", " photography studio ", " backdrop ", " studio lighting ", " studio portrait ", "影棚", "棚拍", "摄影棚", "pure white", "clean background", "studio backdrop"],
    "城市夜景": ["城市夜景", "city nightscape", "night skyline", " night city ", "夜景", "夜间", "夜晚", "晚上", "夜空", "夜间摄影", "夜间城市", "都市夜景"],
    "日系": ["日系风格", "日系写真", "日系人像", "japanese aesthetic", "japanese style portrait", "日系", "日本", "空气感", "和风", "日式", "日杂", "日剧感", "日杂风", "日系清新"],
    "韩系": ["韩系风格", "韩系写真", "韩系人像", "korean aesthetic", "korean style portrait", "kpop style", "韩系", "韩式", "韩国", "韩风", "韩版", "韩式摄影"],
    "港风": ["港风", "hong kong style", "hk retro", "retro hk", "香港", "港式", "港片", "香港街头"],
    "复古": ["复古", "vintage", "retro style", "nostalgic", "old school", "怀旧", "老照片", "旧时光", "复古感", "复古格调", "古典", "90年代", "80年代", "70年代", "年代感"],
    "电影感": ["电影感", "cinematic", " film still", "cinema style", "movie style", "电影", "电影氛围", "电影感摄影", "胶片电影", "影视", "剧照", "电影质感", "cinematic lighting", "电影级", "影调", "电影布光"],
    "纯欲风": ["纯欲风", "innocent look", "cute pure", "纯欲", "清纯"],
    "清冷感": ["清冷感", "ethereal look", "cool elegant", "清冷", "疏离", "冷淡", "冷艳"],
    "甜酷风": ["甜酷风", "cool cute", "sweet cool", "甜酷", "酷飒", "又甜又酷"],
}


# ============================================================
# 文本提取
# ============================================================

def extract_text_from_prompt(prompt_value) -> str:
    """从提示词字段提取可搜索文本（支持 JSON 或纯文本）"""
    if not prompt_value:
        return ""
    if isinstance(prompt_value, str):
        try:
            data = json.loads(prompt_value)
            return _walk_json(data)
        except (json.JSONDecodeError, TypeError):
            return prompt_value
    elif isinstance(prompt_value, dict):
        return _walk_json(prompt_value)
    else:
        return str(prompt_value)


def _walk_json(obj) -> str:
    parts = []
    if isinstance(obj, str):
        parts.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # v14修复：跳过 negative_prompt 键（结构化负向提示词，不应参与分类）
            if k.lower() in ('negative_prompt', 'negatives', 'neg_prompt', '避免', '避免提示'):
                continue
            parts.append(_walk_json(v))
    elif isinstance(obj, list):
        for item in obj:
            parts.append(_walk_json(item))
    return " ".join(parts)


def check_has_attachment(rec: dict) -> bool:
    """检查记录是否有附件（实际图片）"""
    attach = rec.get("生成图片", None)
    if attach is None:
        return False
    if isinstance(attach, list) and len(attach) > 0:
        return True
    if isinstance(attach, str) and attach:
        return True
    return False


# ============================================================
# 核心分类逻辑
# ============================================================

def classify(prompt: str, prompt_translation: str, category_field: str, has_attachment: bool = True) -> dict:
    """对单条记录执行分类，返回新架构的5个字段 + v17 置信度"""
    combined = " ".join(filter(None, [prompt or "", prompt_translation or "", category_field or ""]))
    text = combined.lower()

    # 执行全部分类（返回 cat, gender, people_cnt, subject, layer_stats）
    cat, gender, people_cnt, subject, layer_stats = _classify_image_category(text, has_attachment)

    # === v17: 置信度评分 ===
    confidence = _compute_confidence(text, cat, gender)

    # 第二层：人像类型（v15扩展：对所有性别均填报，男性/双人/多人也有类型）
    portrait_type = ""
    style_labels = []
    if cat == "人像":
        portrait_type = _classify_portrait_type(text)
        style_labels = _classify_style_labels(text)

    return {
        "image_category": cat,        # "人像" / "非人像" / "待确认"
        "gender": gender,              # "女性" / "男性" / ""（不确定或不适用）
        "people_count": people_cnt,    # "单人" / "双人" / "多人" / ""（不适用）
        "portrait_type": portrait_type,
        "style_labels": style_labels,
        "confidence": confidence,      # v17: 0.0~1.0
        "subject": subject,            # v18: person / object / ambiguous
        "layer_stats": layer_stats,    # v18: 逐层埋点
    }


def _strip_negative_section(text: str) -> str:
    """
    v10新增：剔除负向提示词区。
    v10修复：补充"负面提示""负面提示词"变体。
    """
    markers = ['避免', '负向提示词', '负向提示：', '负面提示词', '负面提示', 'negative prompt', 'negative:', '负面提示词：']
    text_lower = text.lower()
    earliest = len(text_lower)
    for m in markers:
        idx = text_lower.find(m)
        if idx >= 0 and idx < earliest:
            earliest = idx
    return text[:earliest] if earliest < len(text) else text


# ============================================================
# v17: 置信度评分
# ============================================================

def _compute_confidence(text: str, cat: str, gender: str) -> float:
    """
    基于对抗评分计算置信度（0.0~1.0）。
    
    逻辑：
    - 绝对拦截命中 → 高置信非人像 (0.9)
    - 无附件女性提示 → 低置信待确认 (0.3)
    - 人像/非人像 → 根据评分差值归一化
    - 待确认且无信号 → 最低 (0.1)
    """
    text_lower = text.lower()
    has_female_ctx = _check_female_contextual(text_lower)  # v18.1: 跨领域形容词上下文验证
    
    # 快速路径：abs hits → confident non-portrait
    abs_hits = 0
    for kw in NON_PORTRAIT_ABSOLUTE:
        kw_lower = kw.lower()
        if kw_lower in text_lower:
            abs_hits += 1
    if abs_hits >= 1 and cat == "非人像":
        return 0.9
    
    # 快速路径：待确认
    if cat == "待确认":
        has_female = any(kw.lower() in text_lower for kw in FEMALE_KEYWORDS) or has_female_ctx > 0
        has_male = any(kw.lower() in text_lower for kw in MALE_KEYWORDS)
        has_attach_signal = any(kw.lower() in text_lower for kw in PORTRAIT_CONTEXT)
        if has_female or has_male:
            return 0.3  # 有性别信号但无附件
        elif has_attach_signal:
            return 0.2
        return 0.1
    
    # 正常路径：重算评分差值
    f_score = _wscore(FEMALE_KEYWORDS, text) + (1.0 * has_female_ctx if has_female_ctx > 0 else 0)
    m_score = _wscore(MALE_KEYWORDS, text)
    n_score = _wscore(NON_PORTRAIT_KEYWORDS, text)
    p_score = _wscore(PORTRAIT_CONTEXT, text)
    l_score = _wscore(NON_PORTRAIT_LAYOUT, text)
    
    has_female = any(kw.lower() in text_lower for kw in FEMALE_KEYWORDS) or has_female_ctx > 0
    has_male = any(kw.lower() in text_lower for kw in MALE_KEYWORDS)
    has_portrait_signal = has_female or has_male or p_score >= 2 or \
        any(kw.lower() in text_lower for kw in DUAL_PEOPLE_KEYWORDS) or \
        any(kw.lower() in text_lower for kw in MULTI_PEOPLE_KEYWORDS)
    
    s_score = 0.0
    for kw in NON_PORTRAIT_STRONG:
        kw_lower = kw.lower()
        if kw_lower in text_lower:
            idx = text_lower.find(kw_lower)
            start = max(0, idx - 15)
            prefix = text_lower[start:idx]
            if any(neg in prefix for neg in ['不要', '避免', '无', 'no ', 'without', 'not ']):
                continue
            w = TFIDF_WEIGHTS.get(kw_lower, 1.0)
            s_score += w
    
    if has_portrait_signal:
        effective_s_score = s_score
        effective_l_score = 0.0
    else:
        effective_s_score = s_score * 3.0
        effective_l_score = l_score * 3.0
    
    total_portrait = f_score + m_score + p_score
    total_non = n_score + effective_s_score + effective_l_score
    
    # 差值归一化到 0~1
    diff = total_portrait - total_non
    # 用 sigmoid 类函数映射
    confidence = 1.0 / (1.0 + math.exp(-diff / 3.0))
    
    # 根据当前分类修正
    if cat == "人像":
        # 人像但置信<0.5 → 概率偏高问题（sigmoid在diff=0时=0.5）
        return max(0.5, min(0.98, confidence))
    elif cat == "非人像":
        # 非人像 → 用 1-confidence
        return max(0.5, min(0.98, 1.0 - confidence))
    
    return confidence


def _strip_negative_section(text: str) -> str:
    """
    v10新增：剔除负向提示词区。
    v10修复：补充"负面提示""负面提示词"变体。
    """
    markers = ['避免', '负向提示词', '负向提示：', '负面提示词', '负面提示', 'negative prompt', 'negative:', '负面提示词：']
    text_lower = text.lower()
    earliest = len(text_lower)
    for m in markers:
        idx = text_lower.find(m)
        if idx >= 0 and idx < earliest:
            earliest = idx
    return text[:earliest] if earliest < len(text) else text


def _classify_image_category(text: str, has_attachment: bool = True):
    """
    v11 五层分类架构 + v18 主体判定/逐层埋点
    返回：(image_category, gender, people_count, subject, layer_stats)
    """
    # === 预处理：剔除负向提示词区 ===
    text = _strip_negative_section(text)

    # === 第一关：绝对拦截（1次命中即非人像，v18: 取消否定前缀跳过）===
    abs_hits = []
    for kw in NON_PORTRAIT_ABSOLUTE:
        kw_lower = kw.lower()
        if kw_lower in text:
            abs_hits.append(kw)
    if len(abs_hits) >= 1:
        layer_stats = {
            "abs_hits": len(abs_hits), "strong_hits": 0, "layout_hits": 0,
            "artifact_hits": 0, "portrait_score": 0, "non_score": len(abs_hits),
            "decided_by": "absolute",
        }
        return ("非人像", "", "", "non_portrait_absolute", layer_stats)

    # === 第二关：无附件检测 ===
    if not has_attachment:
        has_female_hint = any(kw.lower() in text for kw in FEMALE_KEYWORDS) or _check_female_contextual(text) > 0
        if has_female_hint:
            layer_stats = {
                "abs_hits": 0, "strong_hits": 0, "layout_hits": 0,
                "artifact_hits": 0, "portrait_score": 0, "non_score": 0,
                "decided_by": "no_attachment",
            }
            return ("待确认", "", "", "pending_no_attachment", layer_stats)

    # === 关键词预统计 ===
    has_female_ctx = _check_female_contextual(text)  # v18.1: 跨领域形容词上下文验证
    has_female = any(kw.lower() in text for kw in FEMALE_KEYWORDS) or has_female_ctx > 0
    has_male = any(kw.lower() in text for kw in MALE_KEYWORDS)
    has_dual = any(kw.lower() in text for kw in DUAL_PEOPLE_KEYWORDS)
    has_multi = any(kw.lower() in text for kw in MULTI_PEOPLE_KEYWORDS)
    has_multi_people = has_dual or has_multi

    f_score = sum(1 for kw in FEMALE_KEYWORDS if kw.lower() in text) + (has_female_ctx if has_female_ctx > 0 else 0)
    m_score = sum(1 for kw in MALE_KEYWORDS if kw.lower() in text)
    p_score = sum(1 for kw in PORTRAIT_CONTEXT if kw.lower() in text)

    l_score = sum(1 for kw in NON_PORTRAIT_LAYOUT if kw.lower() in text)
    n_score = sum(1 for kw in NON_PORTRAIT_KEYWORDS if kw.lower() in text)

    # === 第三关：强拦截评分（v18: 收紧否定检测窗口=6） ===
    has_portrait_signal = has_female or has_male or p_score >= 2 or has_dual or has_multi

    s_score = 0
    for kw in NON_PORTRAIT_STRONG:
        kw_lower = kw.lower()
        if kw_lower in text:
            idx = text.find(kw_lower)
            start = max(0, idx - 6)
            prefix = text[start:idx]
            if kw_lower.startswith(("无", "no", "without", "not")):
                s_score += 1
                continue
            if prefix.endswith(("不要", "避免", "无", "no ", "without", "not ")):
                continue
            s_score += 1

    # v18 P1a: 含人像艺术词（有 portrait 信号计0，否则按 STRONG*3）
    a_score = sum(1 for kw in NON_PORTRAIT_ARTIFACT if kw.lower() in text)

    if has_portrait_signal:
        effective_s_score = s_score
        effective_l_score = 0.0
        effective_a_score = 0.0
    else:
        effective_s_score = s_score * 3.0
        effective_l_score = l_score * 3.0
        effective_a_score = a_score * 3.0

    total_strong_hits = effective_s_score + effective_l_score + effective_a_score
    if total_strong_hits >= 2 and not has_portrait_signal:
        layer_stats = {
            "abs_hits": 0, "strong_hits": s_score, "layout_hits": l_score,
            "artifact_hits": a_score, "portrait_score": f_score + m_score + p_score,
            "non_score": total_strong_hits, "decided_by": "strong",
        }
        return ("非人像", "", "", "ambiguous", layer_stats)

    # === 第四关：对抗评分 ===
    total_portrait_score = f_score + m_score + p_score + (2.0 if has_multi_people else 0.0)
    total_non_score = n_score + effective_s_score + effective_l_score + effective_a_score

    # v18 P0-1: 主体判定（人是否为主角）
    subject = _judge_subject(text, has_female, has_male, p_score, has_dual, has_multi, s_score, l_score)
    if subject == "object":
        layer_stats = {
            "abs_hits": 0, "strong_hits": s_score, "layout_hits": l_score,
            "artifact_hits": a_score, "portrait_score": total_portrait_score,
            "non_score": total_non_score, "decided_by": "object_subject",
        }
        return ("非人像", "", "", "object", layer_stats)

    if total_non_score > total_portrait_score and total_portrait_score == 0:
        layer_stats = {
            "abs_hits": 0, "strong_hits": s_score, "layout_hits": l_score,
            "artifact_hits": a_score, "portrait_score": total_portrait_score,
            "non_score": total_non_score, "decided_by": "adversarial",
        }
        return ("非人像", "", "", subject, layer_stats)
    if total_non_score >= total_portrait_score * 2.0 and total_portrait_score > 0:
        layer_stats = {
            "abs_hits": 0, "strong_hits": s_score, "layout_hits": l_score,
            "artifact_hits": a_score, "portrait_score": total_portrait_score,
            "non_score": total_non_score, "decided_by": "adversarial",
        }
        return ("非人像", "", "", subject, layer_stats)

    # === 无性别信号 → 非人像/待确认 ===
    if not has_portrait_signal:
        layer_stats = {
            "abs_hits": 0, "strong_hits": s_score, "layout_hits": l_score,
            "artifact_hits": a_score, "portrait_score": total_portrait_score,
            "non_score": total_non_score, "decided_by": "no_signal",
        }
        if total_non_score >= 1.0:
            return ("非人像", "", "", subject, layer_stats)
        return ("待确认", "", "", subject, layer_stats)

    # === 第五关：性别 + 人数 ===
    # v18: 命名实体性别兜底（仅修已知误判，不扩大范围）
    forced_gender = None
    t_lower_name = text.lower()
    for _name, _g in NAME_GENDER.items():
        if _name in t_lower_name:
            forced_gender = _g
            break

    if forced_gender:
        gender = forced_gender
    elif has_female and not has_male:
        gender = "女性"
    elif has_male and not has_female:
        gender = "男性"
    elif f_score == 0 and m_score == 0:
        gender = "不确定"
    else:
        gender = "女性" if f_score >= m_score else "男性"

    # 人数判断（多人 > 双人优先级）
    if has_multi:
        people_cnt = "多人"
    elif has_dual:
        people_cnt = "双人"
    else:
        people_cnt = "单人"

    layer_stats = {
        "abs_hits": 0, "strong_hits": s_score, "layout_hits": l_score,
        "artifact_hits": a_score, "portrait_score": total_portrait_score,
        "non_score": total_non_score, "decided_by": "adversarial",
    }
    return ("人像", gender, people_cnt, subject, layer_stats)


def _classify_portrait_type(text: str) -> str:
    best = ""
    best_score = 0
    for ptype, keywords in PORTRAIT_TYPE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw.lower() in text)
        if score > best_score:
            best_score = score
            best = ptype
    return best if best_score > 0 else ""


def _classify_style_labels(text: str) -> list:
    matched = []
    for label, keywords in STYLE_LABEL_KEYWORDS.items():
        if any(kw.lower() in text for kw in keywords):
            matched.append(label)
    return matched


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="人像素材v11分类（架构调整版）")
    parser.add_argument("--input", required=True, help="输入 JSON 文件（记录列表）")
    parser.add_argument("--output", required=True, help="输出 JSON 文件（分类结果）")
    parser.add_argument("--dry-run", action="store_true", help="预览模式")
    parser.add_argument("--skip-classified", action="store_true", help="跳过已有图片大类分类的记录")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条")
    args = parser.parse_args()

    # v18: 重置逐层埋点统计
    LAYER_STATS.clear()
    LAYER_HIT_TOTALS.clear()

    # 读取记录
    with open(args.input, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "records" in raw:
        records = raw["records"]
        print(f"[1/4] 读取 {raw.get('total', len(records))} 条记录 (格式: export_records)")
        print(f"    字段: {raw.get('fields', [])}")
    elif isinstance(raw, list):
        records = raw
        print(f"[1/4] 读取 {len(records)} 条记录 (格式: 直接记录列表)")
    else:
        records = []
        print("⚠️ 无法识别的数据格式")

    if args.limit:
        records = records[:args.limit]
        print(f"     限制处理前 {args.limit} 条")

    # 分类
    print(f"[2/4] 开始分类...")
    results = []
    for i, rec in enumerate(records):
        rid = rec.get("_record_id", rec.get("record_id", ""))
        prompt = extract_text_from_prompt(rec.get("提示词", ""))
        prompt_trans = extract_text_from_prompt(rec.get("提示词翻译对照", ""))
        category = rec.get("分类", "")
        has_attachment = check_has_attachment(rec)

        # 跳过已分类
        if args.skip_classified:
            existing = rec.get("图片大类", [])
            if isinstance(existing, list) and len(existing) > 0:
                continue
            if isinstance(existing, str) and existing:
                continue

        result = classify(prompt, prompt_trans, category, has_attachment)
        result["record_id"] = rid
        result["_prompt_snippet"] = (prompt or "")[:80]
        results.append(result)

        # v18: 逐层埋点累加
        _ls = result.get("layer_stats", {})
        LAYER_STATS[_ls.get("decided_by", "unknown")] += 1
        for _hk in ("abs_hits", "strong_hits", "layout_hits", "artifact_hits"):
            LAYER_HIT_TOTALS[_hk] += _ls.get(_hk, 0)

        if (i + 1) % 100 == 0:
            print(f"     进度: {i + 1}/{len(records)}")

    print(f"     完成 {len(results)} 条有效分类")

    # 预览
    print(f"\n[3/4] 预览（前 10 条）:")
    print("-" * 80)
    for r in results[:10]:
        cat = r.get("image_category", "?")
        gender = r.get("gender", "") or "—"
        people = r.get("people_count", "") or "—"
        ptype = r.get("portrait_type", "") or "—"
        styles = r.get("style_labels", []) or "—"
        print(f"  {r['record_id']}: [{cat}] [{gender}] [{people}] [{ptype}] {styles}")
        print(f"    提示词: {r.get('_prompt_snippet', '')}")

    # 统计
    print(f"\n[4/4] 统计:")
    print("-" * 70)
    cat_counter = Counter(r["image_category"] for r in results)
    for cat, cnt in cat_counter.most_common():
        print(f"  {cat}: {cnt} 条")
    gender_counter = Counter(r["gender"] for r in results if r["gender"])
    if gender_counter:
        print(f"  性别分布:")
        for g, cnt in gender_counter.most_common():
            print(f"    {g}: {cnt} 条")
    people_counter = Counter(r["people_count"] for r in results if r["people_count"])
    if people_counter:
        print(f"  人数分布:")
        for p, cnt in people_counter.most_common():
            print(f"    {p}: {cnt} 条")
    type_counter = Counter(r["portrait_type"] for r in results if r["portrait_type"])
    if type_counter:
        print("  人像类型:")
        for t, cnt in type_counter.most_common():
            print(f"    {t}: {cnt} 条")

    # v18: 逐层拦截报表
    print(f"\n[4/4-2] 逐层拦截报表 (v18):")
    print("-" * 70)
    print("  各层决定的记录数 (decided_by):")
    for _k in ("absolute", "strong", "object_subject", "adversarial", "no_signal", "no_attachment", "unknown"):
        if LAYER_STATS.get(_k):
            print(f"    {_k}: {LAYER_STATS[_k]} 条")
    print("  各类命中总数:")
    for _k in ("abs_hits", "strong_hits", "layout_hits", "artifact_hits"):
        print(f"    {_k}: {LAYER_HIT_TOTALS[_k]}")

    if args.dry_run:
        print("\n[dry-run] 不写入文件。")
        return

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 结果已保存: {args.output} ({len(results)} 条)")


if __name__ == "__main__":
    main()
