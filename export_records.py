#!/usr/bin/env python3
"""
飞书多维表格记录导出脚本（JSON 格式）
使用 lark-cli base +record-list --format json 导出结构化数据

用法：
    # 导出所有字段
    python3 export_records.py --base-token <token> --table-id <table_id> --output records.json --limit 50
    
    # 只导出分类相关字段（推荐）
    python3 export_records.py --base-token <token> --table-id <table_id> \
        --field-ids fldHw3DRIZ,fldGDPO18e,fld5LDaLd5,fldioeJXgW \
        --output records.json
"""

import argparse
import json
import os
import subprocess
import sys
import time


# lark-cli 路径可配置：优先环境变量 LARK_CLI，其次命令行 --lark-cli，最后回退 WorkBuddy 内置路径
DEFAULT_LARK_CLI = os.environ.get(
    "LARK_CLI",
    "/Users/da/.workbuddy/binaries/node/cli-connector-packages/bin/lark-cli",
)
LARK_CLI = DEFAULT_LARK_CLI


def run_cmd(cmd, desc=""):
    """Run a shell command and return parsed JSON output."""
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=120
    )
    if result.returncode != 0:
        print(f"❌ {desc or '命令'}失败: {result.stderr.strip()}", file=sys.stderr)
        sys.exit(1)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        print(f"❌ JSON 解析失败 ({desc}): {e}", file=sys.stderr)
        print(f"原始输出: {result.stdout[:500]}", file=sys.stderr)
        sys.exit(1)


def get_field_list(base_token, table_id, identity="user"):
    """获取字段列表，返回 {field_id: field_name} 映射。"""
    cmd = [
        LARK_CLI, "base", "+field-list",
        "--base-token", base_token,
        "--table-id", table_id,
        "--as", identity,
    ]
    data = run_cmd(cmd, "获取字段列表")
    fields = data.get("data", {}).get("fields", [])
    id_to_name = {f["id"]: f["name"] for f in fields}
    return id_to_name, fields


def export_records(base_token, table_id, output_path, limit=None,
                   field_ids=None, identity="user"):
    """分页导出全部记录为 JSON，使用 --field-id 控制字段顺序。"""
    
    # 获取字段名映射
    id_to_name, _ = get_field_list(base_token, table_id, identity)
    
    # 构建命令
    base_cmd = [
        LARK_CLI, "base", "+record-list",
        "--base-token", base_token,
        "--table-id", table_id,
        "--format", "json",
        "--as", identity,
    ]
    
    # 如果指定了 field_ids，添加到命令
    if field_ids:
        requested = [f.strip() for f in field_ids.split(",") if f.strip()]
        for fid in requested:
            base_cmd.extend(["--field-id", fid])
        field_names = [id_to_name.get(fid, fid) for fid in requested]
        print(f"📡 导出字段 ({len(field_names)}): {', '.join(field_names)}")
    else:
        # 不指定则导出全部字段
        field_names = list(id_to_name.values())
        print(f"📡 导出全部 {len(field_names)} 个字段")
    
    all_records = []
    page_size = min(limit or 200, 200)
    offset = 0
    page_num = 0
    
    print("📡 正在分页读取记录...")
    
    while True:
        page_num += 1
        cmd = base_cmd + ["--limit", str(page_size), "--offset", str(offset)]
        
        result = run_cmd(cmd, f"读取第 {page_num} 页")
        resp_data = result.get("data", {})
        records_raw = resp_data.get("data", [])
        has_more = resp_data.get("has_more", False)
        
        # 使用响应里的 fields 和 record_id_list 进行精确映射
        resp_fields = resp_data.get("fields", field_names)
        resp_record_ids = resp_data.get("record_id_list", [])
        for idx, row in enumerate(records_raw):
            record = {"_record_id": resp_record_ids[idx] if idx < len(resp_record_ids) else ""}
            for i, val in enumerate(row):
                if i < len(resp_fields):
                    record[resp_fields[i]] = val
            all_records.append(record)
        
        total = len(all_records)
        print(f"   第 {page_num} 页: {len(records_raw)} 条 (累计 {total} 条)")
        
        if limit and total >= limit:
            all_records = all_records[:limit]
            break
        if not has_more:
            break
        
        offset += len(records_raw)
        time.sleep(0.5)
    
    # 写出 JSON
    output = {
        "base_token": base_token,
        "table_id": table_id,
        "total": len(all_records),
        "fields": field_names,
        "records": all_records,
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 导出完成: {len(all_records)} 条记录 -> {output_path}")
    return output


def main():
    parser = argparse.ArgumentParser(description="导出飞书多维表格记录为 JSON")
    parser.add_argument("--base-token", required=True, help="Base token")
    parser.add_argument("--table-id", required=True, help="Table ID")
    parser.add_argument("--output", default="records.json", help="输出文件路径")
    parser.add_argument("--limit", type=int, default=None, help="限制条数")
    parser.add_argument("--field-ids", default=None,
                        help="字段 ID 列表，逗号分隔，控制按需导出")
    parser.add_argument("--as", dest="identity", default="user", help="身份: user|bot")
    parser.add_argument("--lark-cli", default=None, help="lark-cli 可执行文件路径（覆盖 $LARK_CLI 与默认路径）")
    args = parser.parse_args()

    # lark-cli 路径解析：命令行 > 环境变量 > 默认
    global LARK_CLI
    if args.lark_cli:
        LARK_CLI = args.lark_cli

    export_records(args.base_token, args.table_id, args.output,
                   args.limit, args.field_ids, args.identity)


if __name__ == "__main__":
    main()
