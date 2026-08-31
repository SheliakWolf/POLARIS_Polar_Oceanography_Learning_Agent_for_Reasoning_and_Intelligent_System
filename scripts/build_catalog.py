"""构建 catalog.json：迁移 metadata_v3 + 识别信息不全 + Crossref 校验补全。

用法：
  python scripts/build_catalog.py --limit 5     # 试跑前 5 条
  python scripts/build_catalog.py               # 全量（限速 + 断点续跑）
  python scripts/build_catalog.py --resume      # 续跑

规则：
- 继承 metadata_v3.json（meta_origin=metadata_v3），不覆盖已有字段。
- 信息不全判定：缺 DOI / journal / year / authors / title 任一项。
- 补全来源：有 DOI 走精确 lookup；无 DOI 或 lookup 失败走 title 搜索（相似度>=0.7 才采用）。
- 限速 1.2s/次，指数退避，进度写入 data/catalog_progress.json。
"""
import os
import sys
import json
import time
import argparse
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catalog import (
    migrate_metadata_v3, Catalog, normalize_doi, normalize_title,
    parse_year, parse_authors,
)
import config

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
META_V3 = DATA / "legacy" / "metadata_v3.json"
CATALOG_PATH = DATA / "catalog.json"
PROGRESS_PATH = DATA / "catalog_progress.json"

MAILTO = config.crossref_mailto()
UA = f"lingze/1.0 (mailto:{MAILTO})"
DELAY = 1.2
MAX_RETRIES = 3
TIMEOUT = 30
TITLE_MIN_RATIO = 0.7


def is_complete(e):
    return bool(e.get("doi") and e.get("title") and e.get("journal")
                and e.get("year") is not None and e.get("authors"))


def _get(url, params=None):
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, params=params or {},
                             headers={"User-Agent": UA}, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            # 429 或 5xx 退避
            time.sleep(2 ** attempt * 2)
        except requests.RequestException:
            time.sleep(2 ** attempt * 2)
    return None


def lookup_by_doi(doi):
    data = _get(f"https://api.crossref.org/works/{quote(doi, safe='/')}",
                {"mailto": MAILTO})
    return data.get("message") if data else None


def lookup_by_title(title):
    data = _get("https://api.crossref.org/works",
                {"query.bibliographic": title, "rows": "3", "mailto": MAILTO})
    if not data:
        return None
    items = data.get("message", {}).get("items", [])
    if not items:
        return None
    qt = normalize_title(title)
    best, best_r = None, 0.0
    for it in items:
        t = (it.get("title") or [""])[0]
        nt = normalize_title(t)
        if nt == qt:
            return it
        r = SequenceMatcher(None, qt, nt).ratio()
        if r > best_r:
            best, best_r = it, r
    return best if best_r >= TITLE_MIN_RATIO else None


def fill_entry(e, rec):
    changed = False
    if not e.get("doi") and rec.get("DOI"):
        e["doi"] = normalize_doi(rec["DOI"]); changed = True
    if not e.get("title") and (rec.get("title") or []):
        e["title"] = str(rec["title"][0]).strip(); changed = True
    if not e.get("journal") and (rec.get("container-title") or []):
        e["journal"] = str(rec["container-title"][0]).strip(); changed = True
    if e.get("year") is None:
        issued = rec.get("issued") or {}
        dp = issued.get("date-parts") or []
        if dp and dp[0]:
            y = parse_year(dp[0][0])
            if y is not None:
                e["year"] = y; changed = True
    if not e.get("authors"):
        au = []
        for a in (rec.get("author") or []):
            g = str(a.get("given", "")).strip()
            f = str(a.get("family", "")).strip()
            n = f"{g} {f}".strip() if g else f
            if n:
                au.append(n)
        if au:
            e["authors"] = au; e["authors_raw"] = ", ".join(au); changed = True
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    entries = migrate_metadata_v3(META_V3)
    done = set()
    if args.resume and PROGRESS_PATH.exists():
        done = set(json.loads(PROGRESS_PATH.read_text(encoding="utf-8")))

    incomplete = [e for e in entries if not is_complete(e)]
    print(f"[build] 总条目 {len(entries)}，信息不全 {len(incomplete)} 条")

    todo = [e for e in incomplete if e["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[build] 待补全 {len(todo)} 条")

    filled = matched = 0
    for i, e in enumerate(todo, 1):
        eid = e["id"]
        try:
            rec = None
            if e.get("doi"):
                rec = lookup_by_doi(e["doi"])
            if rec is None and e.get("title"):
                rec = lookup_by_title(e["title"])
            if rec is None:
                print(f"[{i}/{len(todo)}] {eid} 未匹配 (title={e.get('title','')[:40]})")
            else:
                matched += 1
                if fill_entry(e, rec):
                    filled += 1
                    print(f"[{i}/{len(todo)}] {eid} 补全 doi={e['doi']} title={e['title'][:45]}")
                else:
                    print(f"[{i}/{len(todo)}] {eid} 有匹配但无缺失字段可补")
        except Exception as ex:
            print(f"[{i}/{len(todo)}] {eid} 出错: {ex}")
        done.add(eid)
        PROGRESS_PATH.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
        time.sleep(DELAY)

    print(f"[build] 补全 {filled} 条 / 匹配 {matched} 条，保存 catalog.json ...")
    Catalog(entries).save(CATALOG_PATH)
    print(f"[build] done -> {CATALOG_PATH}")


if __name__ == "__main__":
    main()
