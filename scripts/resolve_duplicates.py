"""交互式检查并处理 catalog 重复文献（默认同 DOI 重复）。

用法:
  python scripts/resolve_duplicates.py              # 只处理 single_doi 簇
  python scripts/resolve_duplicates.py --all        # 处理所有簇(single/multi/no)
  python scripts/resolve_duplicates.py --kind multi_doi

每个簇会展示成员的完整元信息，你判断：
  1) 真重复 -> 指定保留哪条，其余删除；
  2) 元信息解析错误 -> 逐条修正 title / doi；
  3) 跳过。

决策即时写入 data/duplicate_decisions.json，可断点续跑（Ctrl+C 后重跑即从断点继续）。
全部完成后运行: python scripts/apply_duplicate_decisions.py 应用决策。
"""
import os
import sys
import json
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

import config
from catalog import Catalog

DECISIONS_PATH = config.DATA_DIR / "duplicate_decisions.json"


def key_of(ids):
    return "|".join(ids)


def load_clusters():
    p = config.DATA_DIR / "duplicate_clusters.json"
    if not p.exists():
        print("缺少 data/duplicate_clusters.json，请先运行: python scripts/cluster_duplicates.py")
        sys.exit(1)
    return json.load(open(p, encoding="utf-8"))


def load_decisions():
    if DECISIONS_PATH.exists():
        return json.load(open(DECISIONS_PATH, encoding="utf-8"))
    return {}


def save_decisions(d):
    json.dump(d, open(DECISIONS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def show_cluster(c, by_id):
    print()
    print("=" * 72)
    print("kind=%s  ids=%s" % (c["kind"], c["ids"]))
    for m in c["members"]:
        e = by_id.get(m["id"])
        if e is None:
            print("  [%s] (catalog 中无此记录)" % m["id"])
            continue
        print("  [%s] %s" % (e["id"], e.get("title", "")))
        print("       doi=%s" % (e.get("doi") or "(无)"))
        print("       journal=%s  year=%s" % (e.get("journal") or "(无)", e.get("year") or "(无)"))
        au = ", ".join(e.get("authors") or [])
        if au:
            print("       authors=%s" % au[:80])
    print("-" * 72)


def review(c, decisions, by_id):
    ids = c["ids"]
    show_cluster(c, by_id)
    while True:
        print("1) 真重复，删多余   2) 元信息错误，逐条修正   3) 跳过(回车=跳过)")
        try:
            choice = input("你的选择 [1/2/3]: ").strip()
        except EOFError:
            print()
            return
        if choice == "1":
            keep = input("保留哪个 id（回车=保留最小 %s）: " % ids[0]).strip() or ids[0]
            if keep not in ids:
                print("  %s 不在本簇" % keep)
                continue
            delete = [i for i in ids if i != keep]
            decisions[key_of(ids)] = {"action": "dedupe", "keep": keep, "delete": delete}
            print("  => 保留 %s，删除 %s" % (keep, delete))
            return
        if choice == "2":
            fixes = {}
            for m in c["members"]:
                e = by_id.get(m["id"])
                if e is None:
                    continue
                print()
                print("  修正 [%s]: %s" % (m["id"], e.get("title", "")))
                t = input("    正确标题(回车保持): ").strip()
                d = input("    正确DOI(回车保持 %s): " % (e.get("doi") or "无")).strip()
                if t or d:
                    fixes[m["id"]] = {"title": t, "doi": d}
            decisions[key_of(ids)] = {"action": "fix", "fixes": fixes}
            print("  => 已记录 %d 条修正" % len(fixes))
            return
        if choice in ("3", ""):
            decisions[key_of(ids)] = {"action": "skip"}
            return
        print("  输入无效，重试")


def parse_kind():
    if "--all" in sys.argv:
        return None
    if "--kind" in sys.argv:
        i = sys.argv.index("--kind")
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return "single_doi"


def main():
    clusters = load_clusters()
    decisions = load_decisions()
    cat = Catalog.load(config.CATALOG_PATH)
    by_id = {e["id"]: e for e in cat.entries if e.get("id")}

    kf = parse_kind()
    todo = [c for c in clusters if kf is None or c["kind"] == kf]
    pending = [c for c in todo if key_of(c["ids"]) not in decisions]
    print("簇总数 %d | 本类 %d | 已决策 %d | 待处理 %d" % (len(clusters), len(todo), len(todo) - len(pending), len(pending)))

    for i, c in enumerate(pending, 1):
        print()
        print("[%d/%d]" % (i, len(pending)))
        try:
            review(c, decisions, by_id)
        except (EOFError, KeyboardInterrupt):
            print()
            print("已中断，进度已保存")
            save_decisions(decisions)
            return
        save_decisions(decisions)

    acts = Counter(v.get("action") for v in decisions.values())
    print()
    print("=== 决策汇总 ===")
    for a, n in sorted(acts.items()):
        print("  %s: %d" % (a, n))
    print("决策已存: %s" % DECISIONS_PATH)
    print("下一步: python scripts/apply_duplicate_decisions.py [--delete-files]")


if __name__ == "__main__":
    main()
