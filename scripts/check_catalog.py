"""M0 冒烟测试：验证 catalog.py 在真实 metadata_v3.json 上可用。

只读外部文件，不写任何文件，不修改任何已有数据。
用法：python scripts/check_catalog.py
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catalog import (
    Catalog,
    migrate_metadata_v3,
    entry_from_metadata_v3,
    entry_from_crossref,
    normalize_doi,
    normalize_title,
    parse_year,
    parse_authors,
)

# 只读，不修改
META_PATH = "D:/temp/output_all/metadata_v3.json"


def main():
    # 1. 归一化 sanity
    assert normalize_doi("Not provided in text") == ""
    assert normalize_doi("https://doi.org/10.3390/rs12010064") == "10.3390/rs12010064"
    assert normalize_doi("10.1002/2014JC010678") == "10.1002/2014jc010678"
    assert parse_year("2010") == 2010
    assert parse_year("not a year") is None
    assert parse_authors("W. D. Hibler") == ["W. D. Hibler"]
    assert parse_authors("A, B") == ["A", "B"]
    assert normalize_title("  A Dynamic, Thermodynamic Model. ") == "a dynamic thermodynamic model"
    print("[normalize] OK")

    # 2. 合成条目 roundtrip（不写盘）
    e = entry_from_metadata_v3({
        "filename": "0001.pdf",
        "author": "W. D. Hibler",
        "title": "A Dynamic Thermodynamic Sea Ice Model",
        "journal": "Journal of Physical Oceanography",
        "year": "1979",
        "doi": "https://doi.org/10.1175/1520-0485(1979)009<0815:adtsim>2.0.co;2",
        "ocr_quality_scores": {"total_score": 9.0},
    })
    c = Catalog([e])
    e2 = entry_from_crossref({
        "title": ["Some Paper"],
        "DOI": "10.1234/abcd",
        "container-title": ["J"],
        "issued": {"date-parts": [[2026]]},
        "author": [{"given": "A", "family": "B"}],
    }, source="weekly")
    c.upsert(e2)
    assert c.get_by_id("0001") is not None
    assert c.get_by_doi("10.1175/1520-0485(1979)009<0815:adtsim>2.0.co;2") is not None
    assert c.get_by_doi("10.1234/ABCD") is not None
    assert c.has_doi("10.1234/abcd")
    print("[roundtrip] OK | next_id:", c.next_id())

    # 3. 真实迁移
    entries = migrate_metadata_v3(META_PATH)
    print("[migrate] total entries:", len(entries))
    print("[migrate] with DOI:", sum(1 for e in entries if e["doi"]))
    print("[migrate] with year:", sum(1 for e in entries if e["year"] is not None))
    print("[migrate] with authors:", sum(1 for e in entries if e["authors"]))
    ids = [int(e["id"]) for e in entries if str(e.get("id") or "").isdigit()]
    if ids:
        print("[migrate] id range:", min(ids), "-", max(ids))
    print("[migrate] meta_origin:", dict(Counter(e["meta_origin"] for e in entries)))
    cat = Catalog(entries)
    print("[migrate] next_id:", cat.next_id())
    if entries:
        s = entries[0]
        print("[sample]", s["id"], "|", s["title"][:40], "| doi:", s["doi"], "| year:", s["year"])

    print()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
