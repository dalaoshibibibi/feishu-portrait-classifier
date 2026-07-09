# 飞书字段创建 JSON 参考

配合 `lark-cli base +field-create`（或 WorkBuddy 的 lark-base skill）使用。下方为 5 个分类字段的完整创建 JSON，复制即可创建。

## 字段1：图片大类（单选）

```json
{
  "name": "图片大类",
  "type": "select",
  "multiple": false,
  "options": [
    {"name": "人像", "hue": "Blue", "lightness": "Lighter"},
    {"name": "非人像", "hue": "Gray", "lightness": "Lighter"},
    {"name": "待确认", "hue": "Orange", "lightness": "Lighter"}
  ]
}
```

## 字段2：性别（单选）

```json
{
  "name": "性别",
  "type": "select",
  "multiple": false,
  "options": [
    {"name": "女性", "hue": "Red", "lightness": "Lighter"},
    {"name": "男性", "hue": "Blue", "lightness": "Lighter"},
    {"name": "不确定", "hue": "Gray", "lightness": "Lighter"}
  ]
}
```

## 字段3：人数（单选）

```json
{
  "name": "人数",
  "type": "select",
  "multiple": false,
  "options": [
    {"name": "单人", "hue": "Green", "lightness": "Lighter"},
    {"name": "双人", "hue": "Turquoise", "lightness": "Lighter"},
    {"name": "多人", "hue": "Purple", "lightness": "Lighter"},
    {"name": "不适用", "hue": "Gray", "lightness": "Lighter"}
  ]
}
```

## 字段4：人像类型（单选，仅人像填充）

```json
{
  "name": "人像类型",
  "type": "select",
  "multiple": false,
  "options": [
    {"name": "写实人像摄影", "hue": "Carmine", "lightness": "Lighter"},
    {"name": "时尚商业模特", "hue": "Yellow", "lightness": "Lighter"},
    {"name": "艺术写真", "hue": "Gray", "lightness": "Lighter"},
    {"name": "美妆/护肤人像", "hue": "Turquoise", "lightness": "Lighter"},
    {"name": "Cosplay/角色人像", "hue": "Orange", "lightness": "Lighter"},
    {"name": "职场/商务人像", "hue": "Purple", "lightness": "Lighter"},
    {"name": "古风/国风人像", "hue": "Red", "lightness": "Lighter"}
  ]
}
```

> 注意：分类脚本（`classify.py`）可能输出更多「人像类型」值（如「运动/活力人像」）。**批量回写前，请确认飞书表中「人像类型」字段已包含脚本输出的全部选项**，否则该批次会整组失败。缺失的选项请在飞书 UI 手动补加，或在此 JSON 的 `options` 中追加。

## 字段5：风格标签（多选）

```json
{
  "name": "风格标签",
  "type": "select",
  "multiple": true,
  "options": [
    {"name": "自然光", "hue": "Red", "lightness": "Lighter"},
    {"name": "暖光", "hue": "Yellow", "lightness": "Lighter"},
    {"name": "冷光", "hue": "Blue", "lightness": "Lighter"},
    {"name": "闪光灯", "hue": "Lime", "lightness": "Lighter"},
    {"name": "胶片感", "hue": "Blue", "lightness": "Lighter"},
    {"name": "赛博朋克", "hue": "Purple", "lightness": "Lighter"},
    {"name": "室内居家", "hue": "Orange", "lightness": "Lighter"},
    {"name": "咖啡馆", "hue": "Carmine", "lightness": "Lighter"},
    {"name": "居酒屋", "hue": "Orange", "lightness": "Lighter"},
    {"name": "街头户外", "hue": "Green", "lightness": "Lighter"},
    {"name": "影棚", "hue": "Gray", "lightness": "Lighter"},
    {"name": "城市夜景", "hue": "Purple", "lightness": "Lighter"},
    {"name": "日系", "hue": "Red", "lightness": "Lighter"},
    {"name": "韩系", "hue": "Red", "lightness": "Lighter"},
    {"name": "港风", "hue": "Orange", "lightness": "Lighter"},
    {"name": "复古", "hue": "Gray", "lightness": "Lighter"},
    {"name": "电影感", "hue": "Blue", "lightness": "Lighter"},
    {"name": "纯欲风", "hue": "Carmine", "lightness": "Lighter"},
    {"name": "清冷感", "hue": "Blue", "lightness": "Lighter"},
    {"name": "甜酷风", "hue": "Purple", "lightness": "Lighter"}
  ]
}
```
