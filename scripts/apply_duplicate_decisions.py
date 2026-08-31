"""应用重复决策：dedupe 删记录(可选删文件)，fix 修正 title/doi。

用法:
  python scripts/apply_duplicate_decisions.py                 # 只删 catalog 记录、保留文件
  python scripts/apply_duplicate_decisions.py --delete-files  # 同时删除 pdf/md/summary 文件

修改前会把当前 catalog.json 备份为 data/catalog.backup.json。
"""
import os
import sys
import json
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config
from catalog import Catalog, normalize_doi

DECISIONS_PATH = config.DATA_DIR / "duplicate_decisions.json"
BACKUP_PATH = config.DATA_DIR / "catalog.backup.json"


def main():
    delete_files = "--delete-files" in sys.argv
    if not DECISIONS_PATH.exists():
        print("缺少 %s，请先运行: python scripts/resolve_duplicates.py" % DECISIONS_PATH)
        sys.exit(1)

    cat = Catalog.load(config.CATALOG_PATH)
    decisions = json.load(open(DECISIONS_PATH, encoding="utf-8"))

    # 备份
    shutil.copy2(config.CATALOG_PATH, BACKUP_PATH)
    print("已备份 catalog -> %s" % BACKUP_PATH)

    removed = []
    fixed = 0
    for key, d in decisions.items():
        act = d.get("action")
        if act == "dedupe":
            for did in d.get("delete", []):
                e = cat.get_by_id(did)
                if e is None:
                    continue
                cat.entries.remove(e)
                removed.append(did)
                if delete_files:
                    for rel in (e.get("pdf_path"), e.get("md_path"), e.get("summary_path")):
                        if rel:
                            p = config.DATA_DIR / rel
                            if p.exists():
                                p.unlink()
                                print("  删文件 %s" % rel)
        elif act == "fix":
            for eid, f in d.get("fixes", {}).items():
                e = cat.get_by_id(eid)
                if e is None:
                    continue
                if f.get("title"):
                    e["title"] = f["title"]
                if f.get("doi"):
                    e["doi"] = normalize_doi(f["doi"])
                fixed += 1

    cat.save(config.CATALOG_PATH)
    print("删除记录 %d 条: %s" % (len(removed), removed))
    print("修正元信息 %d 条" % fixed)
    print("catalog 已更新: %s" % config.CATALOG_PATH)
    print("提示: 删除/修正后如需刷新重复簇，重新运行 scripts/cluster_duplicates.py")


if __name__ == "__main__":
    main()
