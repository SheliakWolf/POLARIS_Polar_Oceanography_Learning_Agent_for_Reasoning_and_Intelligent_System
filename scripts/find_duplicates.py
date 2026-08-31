"""检测 catalog 中的重复论文候选。

判定：① 相同 DOI；② 归一化标题完全相同；③ 标题相似度 >= 0.85。
结果写 data/duplicate_candidates.json，并打印候选对，供人工逐一判定。
"""
import os
import sys
import json
from collections import defaultdict
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import config
from catalog import Catalog, normalize_title, normalize_doi

TITLE_RATIO = 0.85


def main():
    cat = Catalog.load(config.CATALOG_PATH)
    entries = [e for e in cat.entries if e.get("id")]
    print("total entries:", len(entries))

    for e in entries:
        e["_nt"] = normalize_title(e.get("title", ""))
        e["_nd"] = normalize_doi(e.get("doi", ""))

    # 1. 相同 DOI
    doi_groups = defaultdict(list)
    for e in entries:
        if e["_nd"]:
            doi_groups[e["_nd"]].append(e)

    # 2. 归一化标题完全相同
    title_groups = defaultdict(list)
    for e in entries:
        if e["_nt"]:
            title_groups[e["_nt"]].append(e)

    # 3. 标题相似（按前4字符分桶降复杂度）
    similar = []
    buckets = defaultdict(list)
    for e in entries:
        if e["_nt"]:
            buckets[e["_nt"][:4]].append(e)
    for es in buckets.values():
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = es[i], es[j]
                if a["_nd"] and a["_nd"] == b["_nd"]:
                    continue
                if a["_nt"] == b["_nt"]:
                    continue
                r = SequenceMatcher(None, a["_nt"], b["_nt"]).ratio()
                if r >= TITLE_RATIO:
                    similar.append((a, b, r))

    seen = set()
    pairs = []

    def add(reason, a, b, extra=""):
        key = tuple(sorted([a["id"], b["id"]]))
        if key in seen:
            return
        seen.add(key)
        pairs.append({
            "reason": reason, "id1": a["id"], "id2": b["id"],
            "title1": a.get("title", ""), "title2": b.get("title", ""),
            "doi1": a.get("doi", ""), "doi2": b.get("doi", ""),
            "extra": extra,
        })

    for doi, es in doi_groups.items():
        if len(es) < 2:
            continue
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                add("same_doi", es[i], es[j], doi)

    for t, es in title_groups.items():
        if len(es) < 2:
            continue
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                add("same_title", es[i], es[j], t[:50])

    for a, b, r in similar:
        add("similar_title", a, b, "%.3f" % r)

    order = {"same_doi": 0, "same_title": 1, "similar_title": 2}
    pairs.sort(key=lambda p: (order[p["reason"]], p["id1"], p["id2"]))

    out = config.DATA_DIR / "duplicate_candidates.json"
    json.dump(pairs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("candidate pairs:", len(pairs))
    print("  same_doi:", sum(1 for p in pairs if p["reason"] == "same_doi"))
    print("  same_title:", sum(1 for p in pairs if p["reason"] == "same_title"))
    print("  similar_title:", sum(1 for p in pairs if p["reason"] == "similar_title"))
    print("-" * 70)
    for p in pairs:
        print(f"[{p['reason']}] {p['id1']} vs {p['id2']}")
        print(f"   1: {p['title1'][:60]} | doi={p['doi1']}")
        print(f"   2: {p['title2'][:60]} | doi={p['doi2']}")
    print("saved ->", out)


if __name__ == "__main__":
    main()
