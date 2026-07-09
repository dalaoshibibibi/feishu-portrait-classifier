# 飞书多维表格人像素材自动分类流水线

> 对飞书多维表格中的 AI 人像提示词素材进行批量标准化**五字段分类**，自动回写标签并生成统计报表。纯 Python 标准库实现，零第三方依赖。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](requirements.txt)

## ✨ 特性

- **五层分类引擎**：负向提示词剥离 → 绝对拦截 → 无附件检测 → 强拦截（排版词独立计分）→ 对抗评分 → 性别/人数判断
- **5 字段输出**：图片大类 / 性别 / 人数 / 人像类型 / 风格标签
- **数据驱动**：基于 6,836 条样本训练的 TF-IDF 关键词权重（`weights_v17.json`）
- **批量回写**：自动按分类分组 + 限流指数退避重试 + 单条 upsert 兜底 + checkpoint 断点续跑
- **零依赖**：`classify.py` 纯标准库，可完全离线运行；只有导出/回写需要飞书 CLI
- **安全红线**：只新增分类字段、只写入标签，绝不删除任何原有字段 / 记录 / 附件

## 🎯 适用场景

- Nano Banana / GPT-image 等 AI 案例库的提示词素材分类
- 电商 / 广告 / 设计团队的 AI 人像素材打标
- 任何「飞书多维表格 + 提示词 + 生成图片」结构的素材库

## 🔧 环境依赖

| 依赖 | 说明 | 安装 |
|---|---|---|
| Python 3.8+ | 运行分类引擎 | 系统自带 |
| `lark-cli` | 飞书官方命令行工具（本项目"必要插件"） | WorkBuddy 用户已内置；独立使用 `npm install -g @larksuite/cli` |

> `classify.py` **不依赖** `lark-cli`，可完全离线运行。只有**导出 / 回写**飞书时才需要 `lark-cli`。
> `lark-cli` 路径通过环境变量 `LARK_CLI` 或 `--lark-cli` 参数指定，默认回退到 WorkBuddy 内置路径。

## 📦 安装

```bash
git clone https://github.com/dalaoshibibibi/feishu-portrait-classifier.git
cd feishu-portrait-classifier

# classify.py 纯标准库，无需 pip install
# 仅导出/回写需要 lark-cli
lark-cli auth login --device-code   # 扫码授权飞书
```

## 🚀 快速开始

完整工作流：**导出 → 分类 → 回写**

```mermaid
flowchart LR
    A[飞书多维表格] -->|export_records.py| B[records.json]
    B -->|classify.py| C[results.json]
    C -->|batch_write.py| A
```

### Step 1 · 从飞书导出记录

```bash
python3 export_records.py \
  --base-token <BASE_TOKEN> \
  --table-id <TABLE_ID> \
  --output records.json
```

`<BASE_TOKEN>` 和 `<TABLE_ID>` 从飞书表 URL 解析：
`https://my.feishu.cn/base/<BASE_TOKEN>`，表 ID 在表设置中查看。

### Step 2 · 分类（先用 `--dry-run` 预览）

```bash
python3 classify.py \
  --input records.json \
  --output results.json \
  --dry-run          # 仅预览，不写文件

# 满意后去掉 --dry-run 正式生成 results.json
```

`classify.py` 自动识别 `export_records.py` 的输出格式，并从每条记录读取 `提示词` / `提示词翻译对照` / `分类` / `生成图片`（附件）字段。

### Step 3 · 回写到飞书

```bash
python3 batch_write.py \
  --results results.json \
  --base-token <BASE_TOKEN> \
  --table-id <TABLE_ID>
```

回写前，请确认飞书表中**已存在 5 个分类字段**（图片大类 / 性别 / 人数 / 人像类型 / 风格标签）。字段创建 JSON 见 [`references/lark-base-field-json.md`](references/lark-base-field-json.md)，也可在飞书 UI 手动创建。

## 📂 分类体系（5 字段）

| 字段 | 类型 | 选项 |
|---|---|---|
| **图片大类** | 单选 | 人像 / 非人像 / 待确认 |
| **性别** | 单选 | 女性 / 男性 / 不确定 |
| **人数** | 单选 | 单人 / 双人 / 多人 / 不适用 |
| **人像类型** | 单选（仅人像填充） | 写实人像摄影 / 时尚商业模特 / 艺术写真 / 美妆护肤人像 / Cosplay角色人像 / 职场商务人像 / 古风国风人像 / 运动活力人像 |
| **风格标签** | 多选 | 自然光 / 暖光 / 冷光 / 闪光灯 / 胶片感 / 赛博朋克 / 室内居家 / 咖啡馆 / 居酒屋 / 街头户外 / 影棚 / 城市夜景 / 日系 / 韩系 / 港风 / 复古 / 电影感 / 纯欲风 / 清冷感 / 甜酷风 |

> 人像类型与风格标签的完整关键词词表见 `classify.py` 中的 `PORTRAIT_TYPE_KEYWORDS` 与 `STYLE_LABEL_KEYWORDS`，可按你的素材特点自行扩展。

## 📁 目录结构

```
feishu-portrait-classifier/
├── classify.py                  # 分类引擎（纯标准库，核心）
├── batch_write.py               # 批量回写分类结果到飞书
├── export_records.py            # 从飞书多维表格导出记录为 JSON
├── llm_judge.py                 # 低置信度记录 LLM 二次判定（可选）
├── weights_v17.json             # TF-IDF 关键词权重
├── test_classify.py             # 单元测试
├── quick_test.py                # 快速验证脚本
├── SKILL.md                     # WorkBuddy Skill 文档（供 WorkBuddy 用户导入）
├── references/
│   ├── lark-base-field-json.md        # 5 个分类字段的创建 JSON
│   └── lark-base-view-set-filter.md    # 视图筛选创建参考
├── tools/                       # 可选开发工具
│   ├── compute_tfidf_weights_v2.py     # 基于标注数据重训 TF-IDF 权重
│   ├── compute_tfidf_weights.py        # 旧版权重计算
│   ├── visual_verify.py                # 多模态可视化验证
│   └── llm_judge_v2.py                 # LLM 复判 v2
├── README.md
├── LICENSE
└── requirements.txt
```

## ⚙️ 命令行参数

**`classify.py`**
| 参数 | 说明 |
|---|---|
| `--input` | 输入 JSON（记录列表，必填） |
| `--output` | 输出 JSON（分类结果，必填） |
| `--dry-run` | 预览模式，不写文件 |
| `--skip-classified` | 跳过已有「图片大类」分类的记录 |
| `--limit N` | 只处理前 N 条 |

**`export_records.py`**
| 参数 | 说明 |
|---|---|
| `--base-token` | 飞书 Base Token（必填） |
| `--table-id` | 表 ID（必填） |
| `--output` | 输出文件路径（默认 records.json） |
| `--limit N` | 限制导出条数 |
| `--field-ids` | 字段 ID 列表（逗号分隔），按需导出 |
| `--lark-cli` | lark-cli 路径（覆盖环境变量/默认） |

**`batch_write.py`**
| 参数 | 说明 |
|---|---|
| `--results` | 分类结果 JSON（必填） |
| `--base-token` | 飞书 Base Token（必填） |
| `--table-id` | 表 ID（必填） |
| `--fallback-upsert` | batch 持续失败时启用单条 upsert 兜底 |
| `--sleep` | 组间间隔秒数（默认 0.6） |
| `--max-retries` | 每批最大重试次数（默认 3） |
| `--checkpoint` | checkpoint 文件路径，支持断点续跑 |
| `--lark-cli` | lark-cli 路径（覆盖环境变量/默认） |

## 🔴 红线与注意事项

1. **只增不改**：仅新增分类字段、仅写入标签，**绝不删除**任何原有字段 / 记录 / 附件。
2. **字段选项齐备**：批量回写前，必须确认「人像类型」字段已包含分类脚本输出的全部选项（如「运动/活力人像」），否则该批次会整组失败。
3. **风格标签为多选**：写入格式为数组 `["自然光", "室内居家"]`；若飞书原字段为单选，需先改为多选。
4. **lark-cli 路径**：通过环境变量 `LARK_CLI` 或 `--lark-cli` 指定；未指定时回退 WorkBuddy 内置路径。
5. **限流**：大表回写可能触发飞书 API 限流（错误码 800004135）。`batch_write.py` 已内置指数退避重试；仍失败可加 `--fallback-upsert` 单条兜底，或用 `--checkpoint` 断点续跑。

## 🧩 在 WorkBuddy 中使用

本项目本身是一个 WorkBuddy Skill。将整个目录复制到 `~/.workbuddy/skills/feishu-portrait-classifier/`（或你的用户级 skills 目录）即可在 WorkBuddy 中调用，详见 [`SKILL.md`](SKILL.md)。

## 🛠 可选开发工具

| 工具 | 用途 | 依赖 |
|---|---|---|
| `llm_judge.py` | 对 `confidence < 0.5` 的记录调用 LLM 二次判定（人像 vs 非人像） | OpenAI 兼容 API key |
| `tools/compute_tfidf_weights_v2.py` | 基于标注数据重新训练 TF-IDF 权重，生成 `weights_*.json` | 标注数据集 |
| `tools/visual_verify.py` | 多模态可视化验证分类效果 | 视觉模型 API |
| `tools/llm_judge_v2.py` / `tools/compute_tfidf_weights.py` | 历史版本 / 对照实验 | — |

这些工具不参与核心「导出→分类→回写」流程，按需使用。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！分类词表、权重、字段选项都可在 `classify.py` 与 `weights_v17.json` 中扩展。如果你有新的素材类型或误判案例，也欢迎分享样本帮助改进词表。

## 📄 License

[MIT](LICENSE) © 2026 范大伸 (Fan Dashen)

---

## English

A Python pipeline that batch-classifies AI portrait prompt assets stored in Feishu (Lark) Base tables into a standardized 5-field schema (image category / gender / people count / portrait type / style tags), then writes the labels back via the `lark-cli` tool. The classifier (`classify.py`) is pure standard-library Python with zero third-party dependencies and can run fully offline; only export/write-back need `lark-cli` (Feishu's official CLI, installable via `npm install -g @larksuite/cli`). See the Chinese sections above for full usage.
