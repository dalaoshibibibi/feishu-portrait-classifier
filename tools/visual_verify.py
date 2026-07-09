#!/usr/bin/env python3
"""
visual_verify.py  (P1b: 视觉校验闭环)
--------------------------------
对图文分类引擎产出结果中的「待确认」或低置信记录，下载其附件图片，
调用视觉多模态 LLM (qwen-vl-chat) 核验主体与性别，产出 corrections。

不修改 classify.py，也不修改 skill 目录。自包含实现。

用法:
    python3 visual_verify.py \
        --results results_v17_fixed.json \
        --records records_all_v16.json \
        --output visual_corrections.json \
        --limit 15
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile

try:
    import requests
except ImportError:
    print("❌ 缺少 requests 库，请先安装: pip install requests", file=sys.stderr)
    sys.exit(2)

DEFAULT_API_BASE = "https://geeknow.ai/v1"
DEFAULT_API_KEY = "sk-TIqzkf76L2XFZnzQx68uSog2bLkz2eExlsgxsZqgpb4DcIKl"
DEFAULT_MODEL = "qwen-vl-chat"
LARK_CLI = "/Users/da/.workbuddy/binaries/node/cli-connector-packages/bin/lark-cli"

VISION_PROMPT = (
    "请仔细观察这张图片，判断图片内容与主体。严格只返回一个 JSON 对象，不要输出多余文字。\n"
    "JSON 字段:\n"
    "  is_real_photo: 布尔，true 表示真人实拍照片 / 写实人像，false 表示 AI 生成、插画、设计图、3D 渲染或产品图\n"
    "  gender: 字符串，取值 '女性' / '男性' / '不确定'（仅当存在人物时判断，否则填 '不确定'）\n"
    "  subject: 字符串，取值 '人' / '产品' / '设计' / '插画'（图像主要主体）\n"
    "  confidence: 整数 0-100，你的判断置信度\n"
    "  reason: 字符串，简要判断依据\n"
    "示例: {\"is_real_photo\": true, \"gender\": \"女性\", \"subject\": \"人\", \"confidence\": 90, \"reason\": \"清晰写实人像\"}"
)


# ----------------------------- 工具函数 -----------------------------
def log(msg):
    print(msg, flush=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_target(rec):
    """筛选目标: 待确认 或 0.5 <= confidence < 0.6"""
    cat = rec.get("image_category", "")
    try:
        conf = float(rec.get("confidence", 1.0))
    except (TypeError, ValueError):
        conf = 1.0
    return cat == "待确认" or (0.5 <= conf < 0.6)


def subject_to_category(subject):
    if subject == "人":
        return "人像"
    if subject in ("产品", "设计", "插画"):
        return "非人像"
    return "待确认"


def clean_and_extract_json(text):
    """健壮解析：去 <think> 标签，提取第一个 {...} JSON 对象"""
    if text is None:
        return None
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


# ----------------------------- 图片下载 -----------------------------
def download_via_lark_cli(file_token, dest_path, lark_cli):
    """优先用 lark-cli drive +download 下载 file_token 指向的附件。
    lark-cli 要求 --output 为当前目录下的相对路径。"""
    if not lark_cli or not os.path.exists(lark_cli):
        return False
    cwd = os.getcwd()
    rel = os.path.relpath(dest_path, cwd)
    if rel.startswith("..") or os.path.isabs(rel):
        rel = os.path.basename(dest_path)
    try:
        r = subprocess.run(
            [lark_cli, "drive", "+download",
             "--file-token", file_token, "--output", rel],
            capture_output=True, text=True, timeout=60, cwd=cwd,
        )
        if r.returncode == 0 and os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            return True
        return False
    except Exception:
        return False


def download_via_url(url, dest_path):
    try:
        resp = requests.get(url, timeout=30, proxies={"http": None, "https": None})
        if resp.status_code == 200 and resp.content:
            with open(dest_path, "wb") as f:
                f.write(resp.content)
            return True
    except Exception:
        pass
    return False


def get_image_bytes(record, lark_cli):
    """返回 (bytes_or_None, status_str)。无图或下载失败返回 (None, reason)"""
    imgs = record.get("生成图片")
    if isinstance(imgs, str):
        imgs = [imgs]
    if not imgs:
        return None, "no_attachment"
    first = imgs[0] if isinstance(imgs, list) else imgs
    file_token = None
    direct_url = None
    if isinstance(first, dict):
        file_token = first.get("file_token")
        direct_url = first.get("url")
    elif isinstance(first, str):
        if first.startswith("http"):
            direct_url = first
        else:
            file_token = first

    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        if file_token and download_via_lark_cli(file_token, tmp, lark_cli):
            with open(tmp, "rb") as f:
                return f.read(), "ok"
        if direct_url and download_via_url(direct_url, tmp):
            with open(tmp, "rb") as f:
                return f.read(), "ok"
        return None, "download_failed"
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ----------------------------- 视觉 API -----------------------------
def call_vision(api_base, api_key, model, image_bytes, max_retries=3):
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 600,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{api_base}/chat/completions", json=payload,
                headers=headers, timeout=60, proxies={"http": None, "https": None},
            )
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if attempt < max_retries - 1:
                    continue
                return None, last_err
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = clean_and_extract_json(content)
            if parsed is None:
                return None, f"非JSON响应: {content[:120]}"
            return parsed, ""
        except Exception as e:
            last_err = f"异常: {e}"
            if attempt < max_retries - 1:
                continue
    return None, last_err


# ----------------------------- 主流程 -----------------------------
def main():
    ap = argparse.ArgumentParser(description="视觉校验闭环 (P1b)")
    ap.add_argument("--results", default="results_v17_fixed.json")
    ap.add_argument("--records", default="records_all_v16.json")
    ap.add_argument("--output", default="visual_corrections.json")
    ap.add_argument("--limit", type=int, default=0, help="样本数，0=全部")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lark-cli", default=LARK_CLI)
    args = ap.parse_args()

    results = load_json(args.results)
    if not isinstance(results, list):
        results = results.get("results", [])
    log(f"📂 读取引擎结果 {len(results)} 条")

    raw_records = load_json(args.records)
    rec_list = raw_records.get("records", []) if isinstance(raw_records, dict) else raw_records
    rec_map = {r.get("_record_id"): r for r in rec_list}
    log(f"📂 读取原始记录 {len(rec_map)} 条")

    targets = [r for r in results if is_target(r)]
    if args.limit and args.limit > 0:
        targets = targets[:args.limit]
    log(f"🎯 目标记录(待确认/低置信且有附件): {len(targets)} 条")

    corrections = {}
    verified = 0
    flipped = 0
    errors = 0
    skipped = 0

    for idx, rec in enumerate(targets):
        rid = rec.get("record_id", "?")
        eng_cat = rec.get("image_category", "")
        eng_gender = rec.get("gender", "")
        rec_full = rec_map.get(rid, {})
        log(f"\n[{idx+1}/{len(targets)}] {rid} 引擎={eng_cat}/{eng_gender}")

        img_bytes, status = get_image_bytes(rec_full, args.lark_cli)
        if img_bytes is None:
            log(f"   ⏭️  跳过(无图/下载失败: {status})")
            corrections[rid] = {"status": "skipped", "reason": status, "method": "vision"}
            skipped += 1
            continue

        parsed, err = call_vision(args.api_base, args.api_key, args.model, img_bytes)
        if parsed is None:
            log(f"   ❌ API错误: {err}")
            corrections[rid] = {"status": "error", "reason": err, "method": "vision"}
            errors += 1
            continue

        subj = parsed.get("subject", "")
        corr_cat = subject_to_category(subj)
        corr_gender = parsed.get("gender", "不确定")
        reason = parsed.get("reason", "")
        verified += 1
        flipped_flag = (corr_cat != eng_cat)
        if flipped_flag:
            flipped += 1
        log(f"   视觉: cat={corr_cat} gender={corr_gender} "
            f"{'(翻转!)' if flipped_flag else ''} reason={reason[:60]}")
        corrections[rid] = {
            "corrected_category": corr_cat,
            "corrected_gender": corr_gender,
            "reason": reason,
            "method": "vision",
            "is_real_photo": parsed.get("is_real_photo"),
            "confidence": parsed.get("confidence"),
        }

    out = {
        "method": "vision",
        "model": args.model,
        "total_targets": len(targets),
        "verified": verified,
        "flipped": flipped,
        "errors": errors,
        "skipped": skipped,
        "corrections": corrections,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    log("\n" + "=" * 60)
    log("📊 视觉校验完成")
    log(f"   目标: {len(targets)}  核验: {verified}  翻转: {flipped}  "
        f"错误: {errors}  跳过: {skipped}")
    log(f"✅ 结果已保存: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
