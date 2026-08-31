"""段③ 本周精选：从「本次 ingest_weekly 入库」的文献里挑 3-7 篇，写 data/weekly/YYYYMMDD.json。

输入：默认读 data/weekly/last_ingested.json（上次 ingest_weekly 入库的编号，即本次入库文献）；
      也可 --ids 指定候选，或 --since 只看某日期之后入库（source=weekly 且 summarized）。
判定：DeepSeek 读每篇 summary，按「贴近当前研究 + 科学意义 + 覆盖广度」打分排序。
研究画像：读 data/profile.txt（决策 7 插槽，开发者手工写，暂留空）。

用法：
  python scripts/select_weekly.py                       # 精选本次入库的文献（读 last_ingested.json）
  python scripts/select_weekly.py --theme "海冰变化"      # 指定本周主题
  python scripts/select_weekly.py --since 2026-08-01    # 只看 since 之后入库
  python scripts/select_weekly.py --ids 3699,3700,3701  # 指定候选
  python scripts/select_weekly.py --count 5             # 选 N 篇（默认最多 7）
  python scripts/select_weekly.py --dry-run
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402
import catalog  # noqa: E402
import weekly  # noqa: E402

SUMMARY_TRIM = 2000  # 每篇摘要塞进 prompt 的最大字符数（覆盖 800-1200 字总结主体）


def _safe_float(v, default=0.0):
    """LLM 可能返回非数字 relevance，容错转 float。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def collect_candidates(cat, since, ids):
    if ids:
        return [e for e in (cat.get_by_id(i) for i in ids) if e]
    return [
        e for e in cat.entries
        if e.get("source") == "weekly"
        and e.get("status") == "summarized"
        and str(e.get("added_at", "")) >= (since or "")
    ]


def build_select_prompt(candidates, theme: str) -> str:
    theme_block = f"本周主题：{theme}" if theme else "本周主题：（未指定）"
    profile = weekly.load_profile()
    profile_block = f"研究画像：{profile}" if profile else "研究画像：（未提供）"
    parts = []
    for e in candidates:
        eid = str(e.get("id", ""))
        summary = weekly.read_summary_body(eid)[:SUMMARY_TRIM]
        parts.append(
            f"[{eid}] {e.get('title', '')} | {e.get('journal', '')} | {e.get('year', '')}\n摘要：{summary}"
        )
    candidates_text = "\n\n".join(parts)
    return weekly.SELECT_PROMPT_TEMPLATE.replace("{theme}", theme_block) \
        .replace("{profile}", profile_block).replace("{candidates}", candidates_text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", default="")
    ap.add_argument("--since", default=None, help="YYYY-MM-DD，只看该日期之后入库（覆盖默认的本次入库）")
    ap.add_argument("--ids", default=None, help="逗号分隔编号，指定候选")
    ap.add_argument("--count", type=int, default=7, help="最多选几篇（默认 7）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    today = datetime.now()

    cat = catalog.Catalog.load(config.CATALOG_PATH)
    ids = [s.strip() for s in (args.ids or "").split(",") if s.strip()]
    since = args.since

    if not ids and not since:
        # 默认：只精选「本次 ingest_weekly 入库」的文献（读上次入库记录）
        ids = weekly.load_last_ingested()
        if ids:
            print(f"候选来源：上次入库记录 data/weekly/last_ingested.json（{len(ids)} 篇）。")
        else:
            print("没有上次入库记录。请先运行 python scripts/ingest_weekly.py 入库，"
                  "或用 --ids / --since 显式指定候选。")
            return

    candidates = collect_candidates(cat, since, ids)

    if not candidates:
        print("没有可精选的候选文献。")
        return

    print(f"候选 {len(candidates)} 篇：")
    for e in candidates:
        print(f"  [{e.get('id')}] {e.get('title', '')[:60]}")
    print()

    client = weekly.get_deepseek_client()
    prompt = build_select_prompt(candidates, args.theme)
    print("调用 DeepSeek 精选…")
    resp = client.chat.completions.create(
        model=weekly.SELECT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    raw = resp.choices[0].message.content
    results = weekly.parse_select_output(raw)

    selected = [r for r in results if r.get("selected")]
    selected.sort(key=lambda r: _safe_float(r.get("relevance", 0)), reverse=True)
    top = selected[: max(1, min(args.count, 7))]

    print(f"\n入选 {len(top)} 篇：")
    items = []
    for r in top:
        eid = str(r.get("id", ""))
        e = cat.get_by_id(eid) or {}
        reason = str(r.get("reason", "")).strip()
        relevance = _safe_float(r.get("relevance", 0))
        items.append({
            "id": eid,
            "title": e.get("title", ""),
            "journal": e.get("journal", ""),
            "year": e.get("year"),
            "doi": e.get("doi", ""),
            "reason": reason,
            "relevance": relevance,
        })
        print(f"  [{eid}] {e.get('title', '')[:60]} ({relevance:.2f})")
        print(f"       理由: {reason}")

    ymd = today.strftime("%Y%m%d")
    out = {
        "date": ymd,
        "theme": args.theme or "",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(items),
        "items": items,
    }
    out_path = weekly.WEEKLY_DIR / f"{ymd}.json"
    if not args.dry_run:
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n✅ 精选已写入 {out_path}")
    else:
        print(f"\n[dry-run] 将写入 {out_path}")


if __name__ == "__main__":
    main()
