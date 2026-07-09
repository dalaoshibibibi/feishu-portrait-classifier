# 飞书视图筛选创建参考

配合 `lark-cli base +view-set-filter`（或 WorkBuddy 的 lark-base skill）使用，为分类结果创建一个「人像素材库」专属视图，便于筛选与浏览人像素材。

## 视图配置

| 配置项 | 值 |
|---|---|
| 视图名称 | `人像素材库` |
| 筛选条件 | `图片大类 = "人像"` |
| 排序 | 按 `性别` 升序，再按 `人数` 升序 |
| 可见字段顺序（靠前） | 生成图片、标题（如有）、性别、人数、人像类型、风格标签、提示词原文 |
| 注意事项 | 不修改原有默认视图；若视图已存在，先确认是否覆盖 |

## 示例命令（参数以 lark-cli 实际为准）

```bash
lark-cli base +view-set-filter \
  --base-token <BASE_TOKEN> \
  --table-id <TABLE_ID> \
  --view-name "人像素材库" \
  --filter '{"field": "图片大类", "operator": "is", "value": "人像"}'
```

> 具体参数格式请参考 `lark-cli base +view-set-filter --help`，或 WorkBuddy lark-base skill 文档。该步骤为可选增强，不影响分类与回写主流程。
