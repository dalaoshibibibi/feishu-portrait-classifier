#!/usr/bin/env python3
"""
批量将 v17 分类结果写回飞书多维表格
按分类结果分组，每组用 record-batch-update 批量写入

v11 变更：写 5 个字段（图片大类/性别/人数/人像类型/风格标签）
v17 变更：增加指数退避重试 + 单条 upsert 兜底选项

用法：
    python3 batch_write.py --results results.json --base-token <token> --table-id <table_id>
    python3 batch_write.py --results results.json --base-token <token> --table-id <table_id> --fallback-upsert
"""

import argparse
import json
import subprocess
import sys
import time
import os
from collections import defaultdict


# lark-cli 路径可配置：优先环境变量 LARK_CLI，其次命令行 --lark-cli，最后回退 WorkBuddy 内置路径
DEFAULT_LARK_CLI = os.environ.get(
    "LARK_CLI",
    "/Users/da/.workbuddy/binaries/node/cli-connector-packages/bin/lark-cli",
)
LARK_CLI = DEFAULT_LARK_CLI


def write_batch(base_token, table_id, record_ids, patch, identity="user"):
    """写入一批记录。"""
    payload = {
        "record_id_list": record_ids,
        "patch": patch,
    }
    cmd = [
        LARK_CLI, "base", "+record-batch-update",
        "--base-token", base_token,
        "--table-id", table_id,
        "--json", json.dumps(payload, ensure_ascii=False),
        "--as", identity,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        return False, result.stderr.strip()
    try:
        resp = json.loads(result.stdout)
        return resp.get("ok", False), result.stdout[:500]
    except json.JSONDecodeError:
        return False, result.stdout[:500]


def upsert_record(base_token, table_id, record_id, patch, identity="user"):
    """单条 record-upsert，用于 batch-update 持续限流时的兜底。"""
    payload = {
        "record_id": record_id,
        "patch": patch,
    }
    cmd = [
        LARK_CLI, "base", "+record-upsert",
        "--base-token", base_token,
        "--table-id", table_id,
        "--json", json.dumps(payload, ensure_ascii=False),
        "--as", identity,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        return False, result.stderr.strip()
    try:
        resp = json.loads(result.stdout)
        return resp.get("ok", False), result.stdout[:500]
    except json.JSONDecodeError:
        return False, result.stdout[:500]


def main():
    parser = argparse.ArgumentParser(description="批量写回v11分类结果到飞书")
    parser.add_argument("--results", required=True, help="分类结果 JSON 文件")
    parser.add_argument("--base-token", required=True, help="Base token")
    parser.add_argument("--table-id", required=True, help="Table ID")
    parser.add_argument("--as", dest="identity", default="user", help="身份")
    parser.add_argument("--max-retries", type=int, default=3, help="每批次最大重试次数")
    parser.add_argument("--sleep", type=float, default=0.6, help="组间间隔(秒)")
    parser.add_argument("--fallback-upsert", action="store_true", help="batch持续失败时启用单条upsert兜底")
    parser.add_argument("--checkpoint", default="", help="checkpoint文件路径，已完成的组跳过，每处理一组后更新")
    parser.add_argument("--lark-cli", default=None, help="lark-cli 可执行文件路径（覆盖 $LARK_CLI 与默认路径）")
    args = parser.parse_args()

    # lark-cli 路径解析：命令行 > 环境变量 > 默认
    global LARK_CLI
    if args.lark_cli:
        LARK_CLI = args.lark_cli

    # 读取分类结果
    with open(args.results, "r", encoding="utf-8") as f:
        results = json.load(f)

    print(f"📡 读取 {len(results)} 条分类结果")

    # ============================================================
    # v11 分组逻辑：按 5 个字段的组合分组
    # 图片大类 / 性别 / 人数 / 人像类型 / 风格标签
    # ============================================================
    groups = defaultdict(list)
    for r in results:
        cat = r.get("image_category", "")
        gender = r.get("gender", "")
        people = r.get("people_count", "")
        ptype = r.get("portrait_type", "")
        styles = tuple(sorted(r.get("style_labels", []) or []))
        key = (cat, gender, people, ptype, styles)
        groups[key].append(r["record_id"])

    print(f"📦 共 {len(groups)} 个分类组")

    # ============================================================
    # checkpoint: 已完成组索引集合
    # ============================================================
    checkpoint_path = args.checkpoint
    completed_groups = set()
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path) as f:
                completed_groups = set(json.load(f))
            print(f"♻️ 加载 checkpoint: 已跳过 {len(completed_groups)} 个组")
        except Exception as e:
            print(f"⚠️ checkpoint 加载失败: {e}")

    total_batches = 0
    total_success = 0
    total_fail = 0
    failed_records = []

    sorted_keys = sorted(groups.items())
    for group_idx, ((cat, gender, people, ptype, styles), record_ids) in enumerate(sorted_keys):
        # 跳过已完成组
        if group_idx in completed_groups:
            continue
        # 简短显示
        label = f"[{cat}]"
        if gender:
            label += f"[{gender}]"
        if people:
            label += f"[{people}]"
        if ptype:
            label += f"[{ptype}]"
        if styles:
            label += f" {list(styles)}"
        print(f"\n📋 组: {label} ({len(record_ids)} 条)")

        # ============================================================
        # v11 构建 patch：5 字段
        # ============================================================
        patch = {"图片大类": cat} if cat else {}

        if cat == "人像":
            # 人像类：写入性别 + 人数 + 人像类型 + 风格标签
            if gender:
                patch["性别"] = gender
            if people:
                patch["人数"] = people
            if ptype:
                patch["人像类型"] = ptype
            if styles:
                patch["风格标签"] = list(styles)
            # 清空其他不需要的字段（如果有旧值）
        else:
            # 非人像/待确认：清空性别/人数/人像类型/风格标签的旧值
            if "性别" not in patch:
                patch["性别"] = ""
            if "人数" not in patch:
                patch["人数"] = ""
            if "人像类型" not in patch:
                patch["人像类型"] = ""
            if "风格标签" not in patch:
                patch["风格标签"] = []

        # 按 200 条分批（API 上限）
        for i in range(0, len(record_ids), 200):
            batch = record_ids[i:i + 200]
            total_batches += 1
            ok = False
            msg = ""
            for attempt in range(args.max_retries + 1):
                ok, msg = write_batch(args.base_token, args.table_id, batch, patch, args.identity)
                if ok:
                    break
                if attempt < args.max_retries:
                    wait = 3 ** attempt  # 1s, 3s, 9s
                    print(f"  ⚠️ 批次 {total_batches} 失败，{wait}s 后重试 ({attempt+1}/{args.max_retries}): {msg[:80]}")
                    time.sleep(wait)

            if ok:
                total_success += len(batch)
                print(f"  ✅ 批次 {total_batches}: {len(batch)} 条写入成功")
            elif args.fallback_upsert:
                # batch 持续失败，逐条 upsert 兜底
                print(f"  🔄 批次 {total_batches}: batch 失败，启用单条 upsert 兜底 ({len(batch)} 条)")
                for rid in batch:
                    u_ok, u_msg = upsert_record(args.base_token, args.table_id, rid, patch, args.identity)
                    if u_ok:
                        total_success += 1
                        print(f"    ✅ {rid} upsert 成功")
                    else:
                        total_fail += 1
                        failed_records.append(rid)
                        print(f"    ❌ {rid} upsert 失败: {u_msg[:80]}")
                    time.sleep(2.5)
            else:
                total_fail += len(batch)
                failed_records.extend(batch)
                print(f"  ❌ 批次 {total_batches}: {len(batch)} 条最终失败: {msg[:100]}")

            time.sleep(args.sleep)  # 限流间隔

        # 保存 checkpoint
        if checkpoint_path:
            completed_groups.add(group_idx)
            try:
                with open(checkpoint_path, "w") as f:
                    json.dump(sorted(completed_groups), f)
            except Exception as e:
                print(f"  ⚠️ checkpoint 写入失败: {e}")

    # 输出汇总
    print(f"\n{'=' * 50}")
    print(f"📊 写入完成:")
    print(f"   成功: {total_success} 条")
    print(f"   失败: {total_fail} 条")
    if failed_records:
        with open("batch_write_failed_records.json", "w", encoding="utf-8") as f:
            json.dump(failed_records, f, ensure_ascii=False, indent=2)
        print(f"   失败记录 (前 20): {failed_records[:20]}")
        print(f"   完整失败列表已保存到 batch_write_failed_records.json ({len(failed_records)} 条)")

    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
