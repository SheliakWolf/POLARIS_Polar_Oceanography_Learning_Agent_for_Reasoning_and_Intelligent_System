# -*- coding: utf-8 -*-
"""凌泽研究知识库（M5-D 线）阶段 2b：数据/算法/对象 三维归并（deepseek-v4-flash）。

把 raw_points.json 里 data/algorithms/objects 三个维度的原始条目，逐批喂 deepseek
归并成「规范名 name + 分类 category」，再程序化做跨批归并、别名收集、变量 tags 派生。

本版新增（M5 增强）：
- prompt 额外要求模型输出 unmergeable（无法归入现有类的条目）+ suggested（推荐新增关键词/类别）；
- 模型原始返回 raw_output + unmergeable + suggested 全程落盘到过程文件（本轮不删除）：
  * data/profile/vocab_merge_log.jsonl（逐批原始返回，含 raw_output，供回溯）
  * data/profile/unmergeable.json（聚合）
  * data/profile/suggested.json（聚合）

设计要点（控预算）：
- 输出紧凑：mapping 用 ["name","category"] 两元素数组，不复述原始条目、不输出 tags。
- 官方接口不设 enable_thinking（百炼专属参数，切回官方后移除）。
- 程序化跨批归并（clean_name + cat_votes + aliases），不把全量词典塞进每批 prompt。
- 按词频降序处理 + token 护栏，预算耗尽即停。

产出：
- data/profile/vocab.json 的 terms（替换本次处理的维度）
- data/profile/canonical_map.json
- data/profile/vocab_merge_log.jsonl / unmergeable.json / suggested.json（过程文件）

用法：
  python profile_vocab.py --dim objects --limit 40    # 抽样试跑
  python profile_vocab.py                             # 全量三维
  python profile_vocab.py --workers 10                # 并发
"""
import argparse
import json
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402
import catalog  # noqa: E402
import rag  # noqa: E402

VOCAB_MODEL = "deepseek-v4-flash"
RAW_PATH = config.PROFILE_DIR / "raw_points.json"
VOCAB_PATH = config.PROFILE_DIR / "vocab.json"
MAP_PATH = config.PROFILE_DIR / "canonical_map.json"
LOG_PATH = config.PROFILE_DIR / "vocab_merge_log.jsonl"
UNM_PATH = config.PROFILE_DIR / "unmergeable.json"
SUG_PATH = config.PROFILE_DIR / "suggested.json"

DIMS = ["data", "algorithms", "objects"]
DIM_LABEL = {"data": "数据", "algorithms": "算法", "objects": "对象"}
DIM_PREFIX = {"data": "dat", "algorithms": "alg", "objects": "obj"}
BATCH_SIZE = 50
DEFAULT_WORKERS = 10
DEFAULT_MAX_OUTPUT_TOKENS = 700000
DEFAULT_MAX_INPUT_TOKENS = 5000000

PROMPT_TEMPLATE = '''你是极地海洋学文献的信息归并专家。下面是「{dim_label}」维度的一批原始条目（已编号），请逐条归并成规范词。

分类框架：category 必须是下面之一，不要自创、不要改字：
{category_lines}

归并要求：
1. 每条输出一个规范名 name 和一个分类 category。
2. name 要简洁：去掉年份、具体数值、分辨率、采样频率、站位名等冗余细节；同义表述归并到同一 name。
   （如「绕极深层水（CDW）」「绕极深层水」→ name 都写「绕极深层水」；但 CDW、mCDW、WDW 是不同水团，name 要分开。）
3. name 以中文为主，保留必要的英文缩写（如「EOF分析」「K-means聚类」「MITgcm模式」）。
4. 无法归入上面任何一类的条目，不要强行归类：放进 unmergeable 数组，每条写明原因。
5. 若发现现有分类框架缺失的重要概念，在 suggested 数组里推荐「新增关键词或类别」（没有就空数组）。

只输出一个 JSON 对象，结构如下，不要输出任何其他文字，不要用代码块围栏：
{"mapping": {"1": ["name", "category"], "2": ["name", "category"]}, "unmergeable": [{"id": "3", "item": "原条目", "reason": "原因"}], "suggested": ["关键词1"]}

原始条目：
{items_block}'''


def _safe_json(text):
    """容错解析 LLM 输出的 JSON 对象（剥代码围栏 + 取首个花括号块）。"""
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


def clean_name(s):
    """去尾部括号（如「（CDW）」「(CDW)」）再归一化，便于跨批归并。"""
    t = (s or "").strip()
    t = re.sub(r'[（(][^（）()]*[)）]$', '', t).strip()
    return catalog.normalize_title(t)


def load_vocab():
    if VOCAB_PATH.exists():
        return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    return {"skeleton": {}, "tag_defs": {"groups": []}, "terms": []}


def load_tag_items():
    v = load_vocab()
    items = []
    for g in (v.get("tag_defs") or {}).get("groups", []):
        items.extend(g.get("items", []))
    return items


def build_prompt(dim, categories, items_batch):
    category_lines = chr(10).join("- %s：%s" % (c, h) for c, h in categories.items())
    items_block = chr(10).join("%d. %s" % (i + 1, it) for i, it in enumerate(items_batch))
    return (PROMPT_TEMPLATE
            .replace("{dim_label}", DIM_LABEL[dim])
            .replace("{category_lines}", category_lines)
            .replace("{items_block}", items_block))


def process_batch(client, dim, categories, items_batch):
    """对一批条目调 LLM，返回 (mapping, unmergeable, suggested, pt, ct, raw_output)。"""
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


def derive_tags(name, aliases, tag_items):
    """从规范名 + 别名里按关键词派生「变量」类 tags。"""
    hay = name + " " + " ".join(aliases)
    return [t for t in tag_items if t and t in hay]


def run(dims, limit, workers, max_out, max_in, dry_run):
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    papers = raw["papers"]
    vocab = load_vocab()
    skeleton = vocab.get("skeleton", {})
    tag_items = load_tag_items()

    per_dim = {}
    for dim in dims:
        c = Counter()
        for eid, rec in papers.items():
            for it in rec.get(dim, []):
                c[it] += 1
        items = [it for it, _ in c.most_common()]
        if limit:
            items = items[: limit]
        per_dim[dim] = {"items": items, "counts": c}

    if dry_run:
        for dim in dims:
            print("%s: 唯一条目 %d 条" % (DIM_LABEL[dim], len(per_dim[dim]["items"])))
        return

    client, _ = rag.get_answer_client(VOCAB_MODEL)
    new_terms_by_dim = {dim: {} for dim in dims}
    mapping_by_dim = {dim: {} for dim in dims}
    unm_by_dim = {dim: [] for dim in dims}
    sug_by_dim = {dim: [] for dim in dims}

    tot_in = 0
    tot_out = 0
    lock = threading.Lock()
    stopped = {"flag": False}

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(LOG_PATH, "a", encoding="utf-8")

    def one_batch(dim, batch_idx, items_batch):
        try:
            m, unm, sug, pt, ct, raw_out = process_batch(client, dim, skeleton.get(dim, {}).get("categories", {}), items_batch)
            return dim, batch_idx, items_batch, m, unm, sug, pt, ct, raw_out, None
        except Exception as ex:
            return dim, batch_idx, items_batch, {}, [], [], 0, 0, "", repr(ex)

    batch_tasks = []
    for dim in dims:
        items = per_dim[dim]["items"]
        for bi in range(0, len(items), BATCH_SIZE):
            batch_tasks.append((dim, bi // BATCH_SIZE, items[bi:bi + BATCH_SIZE]))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one_batch, d, bi, b) for d, bi, b in batch_tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            dim, bi, items_batch, m, unm, sug, pt, ct, raw_out, err = fut.result()
            with lock:
                tot_in += pt
                tot_out += ct
                log_f.write(json.dumps({
                    "dim": dim, "batch": bi, "n_items": len(items_batch),
                    "pt": pt, "ct": ct, "error": err,
                    "mapping": m, "unmergeable": unm, "suggested": sug,
                    "raw_output": raw_out,
                }, ensure_ascii=False) + "\n")
                log_f.flush()
                if err:
                    print("  [err] %s 批%d 失败: %s" % (dim, bi, err), flush=True)
                else:
                    counts = per_dim[dim]["counts"]
                    for raw_item, val in m.items():
                        n = val["n"]
                        c = val["c"]
                        key = clean_name(n)
                        mapping_by_dim[dim][raw_item] = {"n": n, "c": c}
                        term = new_terms_by_dim[dim].setdefault(key, {
                            "dim": dim, "name": n, "category": c, "count": 0,
                            "aliases": Counter(), "cat_votes": Counter(),
                        })
                        term["count"] += counts.get(raw_item, 1)
                        term["aliases"][raw_item] += counts.get(raw_item, 1)
                        term["cat_votes"][c] += 1
                    unm_by_dim[dim].extend(unm)
                    sug_by_dim[dim].extend(sug)
                if tot_out >= max_out or tot_in >= max_in:
                    stopped["flag"] = True
            if i % 20 == 0 or i == len(futs):
                print("  进度 %d/%d 批 | in=%d out=%d" % (i, len(futs), tot_in, tot_out), flush=True)
            if stopped["flag"]:
                for f in futs:
                    f.cancel()
                break
    log_f.close()

    # 写聚合过程文件
    unm_payload = {"_meta": {"model": VOCAB_MODEL, "dims": dims,
                             "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                   "unmergeable": unm_by_dim}
    UNM_PATH.write_text(json.dumps(unm_payload, ensure_ascii=False, indent=1), encoding="utf-8")
    sug_payload = {"_meta": {"model": VOCAB_MODEL, "dims": dims,
                             "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                   "suggested": {d: sorted(set(sug_by_dim[d])) for d in dims}}
    SUG_PATH.write_text(json.dumps(sug_payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # 把新 terms 落进 vocab（替换本次处理的维度）
    keep_terms = [t for t in vocab.get("terms", []) if t.get("dim") not in dims]
    seq = {"data": 0, "algorithms": 0, "objects": 0}
    for dim in dims:
        terms = new_terms_by_dim[dim]
        for key in sorted(terms, key=lambda k: -terms[k]["count"]):
            t = terms[key]
            cat = t["cat_votes"].most_common(1)[0][0]
            aliases = [a for a, _ in t["aliases"].most_common(20)]
            seq[dim] += 1
            keep_terms.append({
                "id": "%s_%04d" % (DIM_PREFIX[dim], seq[dim]),
                "dim": dim,
                "name": t["name"],
                "category": cat,
                "count": t["count"],
                "aliases": aliases,
                "tags": derive_tags(t["name"], aliases, tag_items),
            })
    vocab["terms"] = keep_terms
    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    MAP_PATH.write_text(json.dumps(mapping_by_dim, ensure_ascii=False, indent=1), encoding="utf-8")

    n_unm = sum(len(unm_by_dim[d]) for d in dims)
    n_sug = sum(len(sug_by_dim[d]) for d in dims)
    print("完成：in=%d out=%d | 新规范词 %d | 无法归并 %d | 推荐 %d" % (
        tot_in, tot_out, sum(len(new_terms_by_dim[d]) for d in dims), n_unm, n_sug))
    print("已写入：", VOCAB_PATH, MAP_PATH, LOG_PATH, UNM_PATH, SUG_PATH)


def main():
    ap = argparse.ArgumentParser(description="凌泽 M5-D 阶段2b 三维归并")
    ap.add_argument("--dim", default=None, help="只处理 data|algorithms|objects 之一")
    ap.add_argument("--limit", type=int, default=None, help="每维只处理前 N 条唯一条目（试跑）")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="并发数")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    ap.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dim:
        if args.dim not in DIMS:
            raise SystemExit("未知维度: %s（可选 %s）" % (args.dim, "/".join(DIMS)))
        dims = [args.dim]
    else:
        dims = DIMS
    run(dims, args.limit, args.workers, args.max_output_tokens, args.max_input_tokens, args.dry_run)


if __name__ == "__main__":
    main()
