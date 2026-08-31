"""删除 catalog 之外的多余文件（剔重残留等）。

对比 catalog 的 id 与 data/pdf、data/database 中的文件 id，
删除不在 catalog 中的 pdf/md/summary 文件。

用法:
  python scripts/delete_redundant_files.py             # 只列出，不删
  python scripts/delete_redundant_files.py --commit    # 实际删除
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config
from catalog import Catalog


def main():
    commit = "--commit" in sys.argv
    cat = Catalog.load(config.CATALOG_PATH)
    valid = set(e["id"] for e in cat.entries if e.get("id"))
    print("catalog entries:", len(valid))

    to_delete = {"pdf": [], "md": [], "summary": []}
    for f in config.PDF_DIR.glob("*.pdf"):
        if f.stem not in valid:
            to_delete["pdf"].append(f)
    for f in config.DATABASE_DIR.glob("*_md.txt"):
        if f.stem[:-3] not in valid:
            to_delete["md"].append(f)
    for f in config.DATABASE_DIR.glob("*_summary.txt"):
        if f.stem[:-8] not in valid:
            to_delete["summary"].append(f)

    total = sum(len(v) for v in to_delete.values())
    print("待删除: pdf=%d md=%d summary=%d 共=%d" % (len(to_delete["pdf"]), len(to_delete["md"]), len(to_delete["summary"]), total))
    ids = sorted(f.stem for f in to_delete["pdf"])[:30]
    print("示例 pdf id:", ids)

    if not commit:
        print("(dry-run) 未删除。加 --commit 实际删除。")
        return
    for group in to_delete.values():
        for f in group:
            f.unlink()
    print("已删除 %d 个文件" % total)


if __name__ == "__main__":
    main()
