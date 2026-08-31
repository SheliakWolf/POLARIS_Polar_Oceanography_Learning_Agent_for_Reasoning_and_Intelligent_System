# -*- coding: utf-8 -*-
"""M5 词表归并试验（增强版）：3 批，额外让模型列出「无法归并条目」+「推荐新增关键词」。

相比 profile_vocab.py：prompt 增加两个输出字段 unmergeable / suggested，用于
- 发现现有分类框架无法覆盖的条目（佐证新类别，如古海洋/代用指标）
- 让模型主动推荐缺类 / 新规范词

用法：
  python scripts/m5_vocab_trial.py --dim objects --batches 3
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402
import rag  # noqa: E402

VOCAB_MODEL = "deepseek-v4-flash"
BATCH_SIZE = 50
DIMS = ["data", "algorithms", "objects"]
DIM_LABEL = {"data": "数据", "algorithms": "算法", "objects": "对象"}
RAW_PATH = config.PROFILE_DIR / "raw_points.json"
VOCAB_PATH = config.PROFILE_DIR / "vocab.json"

PROMPT_TEMPLATE = '''你是极地海洋学文献的信息归并专家。下面是「{dim_label}」维度的一批原始条目（已编号），请逐条归并成规范词。

分类框架：category 必须从下面选，不要自创、不要改字：
{category_lines}

归并要求：
1. 每条输出规范名 name 和分类 category。
2. name 要简洁：去掉年份、具体数值、分辨率、采样频率、站位名等冗余；同义表述归并到同一 name。
3. name 以中文为主，保留必要英文缩写（如 EOF、K-means、MITgcm）。
4. 无法归入上面任何一类的条目，不要强行归类：放进 unmergeable 数组，每条写明原因。
5. 若发现现有分类框架缺失的重要概念，在 suggested 数组里推荐「新增关键词或类别」（没有就空数组）。

只输出一个 JSON 对象（不要任何其他文字、不要代码块围栏），结构如下：
{"mapping": {"1": ["name", "category"], "2": ["name", "category"]}, "unmergeable": [{"id": "3", "item": "原条目", "reason": "原因"}], "suggested": ["关键词1"]}

原始条目：
{items_block}'''


def load_categories(dim):
    v = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    sk = v.get("skeleton", {}).get(dim, {})
    return sk.get("categories", {})


def build_prompt(dim, categories, items_batch):
    category_lines = chr(10).join("- %s：%s" % (c, h) for c, h in categories.items())
    items_block = chr(10).join("%d. %s" % (i + 1, it) for i, it in enumerate(items_batch))
    return (PROMPT_TEMPLATE
            .replace("{dim_label}", DIM_LABEL[dim])
            .replace("{category_lines}", category_lines)
            .replace("{items_block}", items_block))


def _safe_json(text):
    t = (text or "").strip()
    fence = chr(96) * 3
    if t.startswith(fence):
        t = t[len(fence):]
        if t.lower().startswith("json"):
            t = t[4:]
    if t.endswith(fence):
        t = t[: -len(fence)]
    t = t.strip()
    start = t.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(t)):
        c = t[i]
        if esc:
            esc = False
            continue
        if c == chr(92):
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except Exception:
                    return None
    return None


def process_batch(client, dim, categories, items_batch):
    prompt = build_prompt(dim, categories, items_batch)
    resp = client.chat.completions.create(
        model=VOCAB_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    raw_out = resp.choices[0].message.content or ""
    pt = ct = 0
    try:
        u = resp.usage
        pt = int(getattr(u, "prompt_tokens", 0) or 0)
        ct = int(getattr(u, "completion_tokens", 0) or 0)
    except Exception:
        pass
    parsed = _safe_json(raw_out)
    mapping = {}
    unmergeable = []
    suggested = []
    if isinstance(parsed, dict):
        m = parsed.get("mapping")
        if not isinstance(m, dict):
            # 兼容：模型把编号直接放顶层
            m = {k: v for k, v in parsed.items() if k not in ("unmergeable", "suggested")}
        if isinstance(m, dict):
            for k, v in m.items():
                try:
                    idx = int(str(k)) - 1
                except (ValueError, TypeError):
                    continue
                if 0 <= idx < len(items_batch):
                    n = c = ""
                    if isinstance(v, dict):
                        n = str(v.get("n") or v.get("name") or "").strip()
                        c = str(v.get("c") or v.get("category") or "").strip()
                    elif isinstance(v, list) and len(v) >= 2:
                        n = str(v[0] or "").strip()
                        c = str(v[1] or "").strip()
                    if n and c:
                        mapping[items_batch[idx]] = {"n": n, "c": c}
        for u in (parsed.get("unmergeable") or []):
            if isinstance(u, dict):
                unmergeable.append({
                    "id": str(u.get("id", "")),
                    "item": str(u.get("item", "")),
                    "reason": str(u.get("reason", "")),
                })
        s = parsed.get("suggested")
        if isinstance(s, list):
            suggested = [str(x) for x in s]
    return mapping, unmergeable, suggested, pt, ct, raw_out


def main():
    ap = argparse.ArgumentParser(description="M5 词表归并试验（增强版）")
    ap.add_argument("--dim", default="objects", choices=DIMS)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--band", default="top", choices=["top", "middle", "low"],
                    help="抽样频段：top=高频 / middle=中频 / low=最低频")
    args = ap.parse_args()
    dim = args.dim
    categories = load_categories(dim)
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    papers = raw["papers"]
    c = Counter()
    for eid, rec in papers.items():
        for it in rec.get(dim, []):
            c[it] += 1
    items = [it for it, _ in c.most_common()]
    total = len(items)
    n = BATCH_SIZE * args.batches
    if args.band == "top":
        sel = items[:n]
    elif args.band == "middle":
        mid = total // 2
        sel = items[max(0, mid - n // 2): mid - n // 2 + n]
    else:  # low
        sel = items[-n:]
    items = sel
    freqs = [c[it] for it in items]
    print("维度 %s | 频段 %s | 分类框架 %d 类 | 总唯一 %d | 抽取 %d 条（频次 %d~%d，%d 批 x %d）" % (
        dim, args.band, len(categories), total, len(items),
        min(freqs) if freqs else 0, max(freqs) if freqs else 0, args.batches, BATCH_SIZE))

    client, _ = rag.get_answer_client(VOCAB_MODEL)
    all_mapping = {}
    all_unmergeable = []
    all_suggested = []
    tot_in = tot_out = 0
    for bi in range(args.batches):
        batch = items[bi * BATCH_SIZE:(bi + 1) * BATCH_SIZE]
        try:
            mapping, unm, sug, pt, ct, raw_out = process_batch(client, dim, categories, batch)
        except Exception as ex:
            print("[批%d] 出错: %s" % (bi + 1, repr(ex)), flush=True)
            continue
        tot_in += pt
        tot_out += ct
        all_mapping.update(mapping)
        all_unmergeable.extend(unm)
        all_suggested.extend(sug)
        print("\n==== 批 %d/%d | 归并 %d 条 | in=%d out=%d ====" % (
            bi + 1, args.batches, len(mapping), pt, ct), flush=True)
        for k, v in list(mapping.items())[:15]:
            print("  %s -> %s 【%s】" % (k, v["n"], v["c"]))
        if unm:
            print("  -- 无法归并 %d 条 --" % len(unm))
            for u in unm:
                print("    [%s] %s  →  %s" % (u["id"], u["item"], u["reason"]))
        if sug:
            print("  -- 推荐新增 --")
            for s in sug:
                print("    * %s" % s)

    out = config.PROFILE_DIR / ("vocab_trial_%s_%s.json" % (dim, args.band))
    payload = {
        "_meta": {"model": VOCAB_MODEL, "dim": dim, "batches": args.batches,
                  "items": len(items), "input_tokens": tot_in, "output_tokens": tot_out,
                  "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
        "mapping": all_mapping,
        "unmergeable": all_unmergeable,
        "suggested": all_suggested,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n完成：归并 %d | 无法归并 %d | 推荐 %d | in=%d out=%d" % (
        len(all_mapping), len(all_unmergeable), len(all_suggested), tot_in, tot_out))
    print("已写入：", out)


if __name__ == "__main__":
    main()
