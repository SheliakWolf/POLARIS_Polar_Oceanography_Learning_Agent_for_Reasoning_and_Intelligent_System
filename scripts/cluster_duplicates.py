"""把 catalog 重复候选聚成簇（union-find：相同 DOI 或相同归一化标题）。
输出 data/duplicate_clusters.json（每簇含成员 id/title/doi + kind 分类）。
"""
import os
import sys
import json
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import config
from catalog import Catalog, normalize_title, normalize_doi


def main():
    cat = Catalog.load(config.CATALOG_PATH)
    entries = [e for e in cat.entries if e.get("id")]
    by_id = {e["id"]: e for e in entries}

    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    doi_groups = defaultdict(list)
    for e in entries:
        d = normalize_doi(e.get("doi", ""))
        if d:
            doi_groups[d].append(e["id"])
    for ids in doi_groups.values():
        for i in range(1, len(ids)):
            union(ids[0], ids[i])

    title_groups = defaultdict(list)
    for e in entries:
        t = normalize_title(e.get("title", ""))
        if t:
            title_groups[t].append(e["id"])
    for ids in title_groups.values():
        for i in range(1, len(ids)):
            union(ids[0], ids[i])

    clusters = defaultdict(list)
    for eid in by_id:
        clusters[find(eid)].append(eid)
    dup = [sorted(ids) for ids in clusters.values() if len(ids) > 1]
    dup.sort(key=lambda ids: -len(ids))

    result = []
    for ids in dup:
        members = []
        dois = set()
        for i in ids:
            e = by_id[i]
            members.append({"id": i, "title": e.get("title", ""), "doi": e.get("doi", "")})
            if e.get("doi"):
                dois.add(e["doi"])
        kind = "single_doi" if len(dois) == 1 else ("multi_doi" if len(dois) > 1 else "no_doi")
        result.append({"ids": ids, "kind": kind, "members": members})

    out = config.DATA_DIR / "duplicate_clusters.json"
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    single = sum(1 for c in result if c["kind"] == "single_doi")
    multi = sum(1 for c in result if c["kind"] == "multi_doi")
    nodoi = sum(1 for c in result if c["kind"] == "no_doi")
    print("clusters:", len(result))
    print("  single_doi:", single)
    print("  multi_doi:", multi)
    print("  no_doi:", nodoi)
    print("  entries involved:", sum(len(c["ids"]) for c in result))
    print("saved ->", out)


if __name__ == "__main__":
    main()
