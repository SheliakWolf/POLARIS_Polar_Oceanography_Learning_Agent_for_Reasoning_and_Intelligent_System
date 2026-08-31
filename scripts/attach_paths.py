"""回填 catalog 条目的文件路径与状态（相对 data/ 目录，便于迁移服务器）。

- md_path / summary_path 指向 data/database，存在则状态升 summarized / ingested。
- pdf_path 指向 data/pdf（PDF 尚未迁移时为空的占位）。
可重复执行，幂等。
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from catalog import Catalog


def main():
    cat = Catalog.load(config.CATALOG_PATH)
    md_n = sm_n = pdf_n = 0
    for e in cat.entries:
        eid = e.get("id")
        if not eid:
            continue
        md = config.DATABASE_DIR / (eid + "_md.txt")
        sm = config.DATABASE_DIR / (eid + "_summary.txt")
        pdf = config.PDF_DIR / (eid + ".pdf")
        e["md_path"] = "database/" + eid + "_md.txt" if md.exists() else ""
        e["summary_path"] = "database/" + eid + "_summary.txt" if sm.exists() else ""
        e["pdf_path"] = "pdf/" + eid + ".pdf" if pdf.exists() else ""
        if sm.exists():
            e["status"] = "summarized"
        elif md.exists():
            e["status"] = "ingested"
        md_n += bool(e["md_path"])
        sm_n += bool(e["summary_path"])
        pdf_n += bool(e["pdf_path"])
    cat.save(config.CATALOG_PATH)
    print("status:", dict(Counter(e["status"] for e in cat.entries)))
    print("with md_path:", md_n)
    print("with summary_path:", sm_n)
    print("with pdf_path:", pdf_n)
    print("done ->", config.CATALOG_PATH)


if __name__ == "__main__":
    main()
