# -*- coding: utf-8 -*-
"""凌泽研究知识库（M5-D 线）阶段 2a：时间范围结构化归一化（qwen3.7-flash 逐条）。

把 raw_points.json 每篇的 time_range 原始描述，逐条调 qwen3.7-flash 归一化成
结构化区间（YYYYMMDD），处理模糊描述、相对时间（锚定论文发表年份）、间断/离散时段。
三类：range（绝对区间）/ na（无特定时间）/ duration（时长）。

产出 data/profile/time_ranges.json：
  {"_meta": {..., "input_tokens":N, "output_tokens":N}, "papers": {"0000": [ {...}, ... ]}}
每条：{"raw": 原始, "kind": "range|na|duration", "intervals": [[s,e],...],
       "granularity": "year|month|day", "compact": "s-e+s-e", "note": 转换依据}

用法（脚本在 DSH 根目录，与 extract_profile.py 同级）：
  python profile_time.py --limit 12      # 抽样试跑（前 12 条时间描述）
  python profile_time.py                 # 全量
  python profile_time.py --ids 0000,0001 # 指定编号
  python profile_time.py --workers 8     # 并发
  python profile_time.py --dry-run       # 只列将处理什么
"""
import argparse
import json
import sys
import threading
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

TIME_MODEL = "qwen3.7-flash"
RAW_PATH = config.PROFILE_DIR / "raw_points.json"
OUT_PATH = config.PROFILE_DIR / "time_ranges.json"

PROMPT_TEMPLATE = '''你是极地海洋学文献的结构化信息抽取助手。请把下面一条「研究对象时间范围」的原始描述，归一化成结构化时间区间。

规则：
1. 只输出一个 JSON 对象，字段：kind、intervals、granularity、note。
2. kind 取值：
   - range：能落到日历时间的（含模糊但可锚定的），intervals 为区间数组。
   - duration：只描述时长、不落在具体日历时间的（如「历时近12天」「8年积分时长」），intervals 为空数组。
   - na：无特定时间（如「无特定时间范围」「不涉及」「未指定」），intervals 为空数组。
3. intervals 是数组，每个元素为 ["YYYYMMDD","YYYYMMDD"]（8 位数字字符串）；多个离散时段就用多个元素（如 2005年、2010年、2015年 → 三个区间）。
4. 模糊转具体：2022年 → 20220101-20221231；20世纪90年代 → 19900101-19991231；2010年3月至4月 → 20100301-20100430；1986年6月6日至7月11日 → 19860606-19860711。
5. 相对时间锚定到论文发表年份：{paper_year_note}「近30年」这类相对描述要换算成绝对区间，并在 note 里说明锚定依据。
6. granularity 取值 year / month / day，表示区间日期的可信精度。
7. note 用一句话写转换依据（相对时间要写「已按论文年份 N 锚定」）；na/duration 写原因。
8. 不要输出 JSON 之外的任何文字，不要用代码块围栏。

原始描述：{raw}'''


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


def intervals_to_compact(intervals):
    """把 [[s,e],...] 拼成 s-e+s-e 紧凑串。"""
    return "+".join("%s-%s" % (s, e) for s, e in intervals)


def normalize_one(client, raw, paper_year):
    """对一条时间描述调 LLM，返回 (entry, prompt_tokens, completion_tokens)。"""
    if paper_year:
        note = "本论文发表于 %d 年。" % paper_year
    else:
        note = "本论文发表年份未知。"
    prompt = PROMPT_TEMPLATE.replace("{paper_year_note}", note).replace("{raw}", raw)
    resp = client.chat.completions.create(
        model=TIME_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=1024,
        extra_body={"enable_thinking": False},
    )
    raw_out = resp.choices[0].message.content or ""
    pt = 0
    ct = 0
    try:
        u = resp.usage
        pt = int(getattr(u, "prompt_tokens", 0) or 0)
        ct = int(getattr(u, "completion_tokens", 0) or 0)
    except Exception:
        pass
    parsed = _safe_json(raw_out)
    entry = {"raw": raw, "kind": "na", "intervals": [], "granularity": "", "note": ""}
    if isinstance(parsed, dict):
        iv = parsed.get("intervals")
        if not isinstance(iv, list):
            iv = []
        iv_clean = []
        for p in iv:
            if isinstance(p, list) and len(p) == 2:
                iv_clean.append([str(p[0]), str(p[1])])
        entry["kind"] = str(parsed.get("kind") or "na")
        entry["intervals"] = iv_clean
        entry["granularity"] = str(parsed.get("granularity") or "")
        entry["note"] = str(parsed.get("note") or "")
    else:
        entry["kind"] = "parse_error"
        entry["error"] = raw_out[:2000]
    entry["compact"] = intervals_to_compact(entry["intervals"]) if entry["intervals"] else ""
    return entry, pt, ct


def load_tasks(ids):
    """从 raw_points.json 收集 (eid, raw_time) 任务列表。"""
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    papers = raw["papers"]
    tasks = []
    for eid in ids:
        for it in papers.get(eid, {}).get("time_range", []):
            tasks.append((eid, it))
    return tasks


def run(tasks, workers=8, dry_run=False):
    cat = catalog.Catalog.load(config.CATALOG_PATH)
    client, _ = rag.get_answer_client(TIME_MODEL)
    if dry_run:
        for eid, it in tasks[:40]:
            print("  [%s] %s" % (eid, it))
        print("共 %d 条时间描述待处理" % len(tasks))
        return
    results = {}
    n_ok = 0
    n_fail = 0
    tot_in = 0
    tot_out = 0
    lock = threading.Lock()

    def work(task):
        eid, raw = task
        y = None
        e = cat.get_by_id(eid)
        if e:
            y = e.get("year")
        try:
            entry, pt, ct = normalize_one(client, raw, y)
            return eid, entry, pt, ct
        except Exception as ex:
            return eid, {"raw": raw, "kind": "error", "error": repr(ex)}, 0, 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            eid, entry, pt, ct = fut.result()
            with lock:
                results.setdefault(eid, []).append(entry)
                tot_in += pt
                tot_out += ct
                if entry.get("kind") in ("error", "parse_error"):
                    n_fail += 1
                else:
                    n_ok += 1
            if i % 100 == 0 or i == len(tasks):
                print("  进度 %d/%d | in=%d out=%d" % (i, len(tasks), tot_in, tot_out), flush=True)
    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": TIME_MODEL,
        "total_items": len(tasks),
        "ok": n_ok,
        "fail": n_fail,
        "input_tokens": tot_in,
        "output_tokens": tot_out,
    }
    payload = {"_meta": meta, "papers": results}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("完成：ok %d fail %d | input_tokens %d output_tokens %d" % (n_ok, n_fail, tot_in, tot_out))
    print("已写入：", OUT_PATH)
    return payload


def main():
    ap = argparse.ArgumentParser(description="凌泽 M5-D 阶段2a 时间范围归一化")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条时间描述（试跑）")
    ap.add_argument("--ids", default=None, help="逗号分隔编号，只处理这些篇")
    ap.add_argument("--workers", type=int, default=8, help="并发数")
    ap.add_argument("--dry-run", action="store_true", help="只列将处理什么")
    args = ap.parse_args()

    if args.ids:
        ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
        ids = sorted(raw["papers"].keys())

    tasks = load_tasks(ids)
    if args.limit:
        tasks = tasks[: args.limit]
    print("待处理 %d 条时间描述（%d 篇）" % (len(tasks), len(set(e for e, _ in tasks))))
    run(tasks, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
