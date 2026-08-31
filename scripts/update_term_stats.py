"""凌泽 · 术语频次统计增量更新（M3 周更流程的一环，现已提前实现）。

背景：
  文献库会持续变大。每篇文献入库后，需要补全它在术语表（name.json）里的术语
  频次统计，供「问文献」在回答上下文里注入术语中英文对照（见 rag.py 的
  build_term_glossary / find_terms_in_doc）。

数据文件：
  data/terms/term_stats_per_doc.json —— 文档 → 术语频次映射，结构：
  {
    "global":    {"average_term_length": float, "term_uniqueness": {term_id: score}},
    "documents": {"NNNN_md.txt": {"total_chars": int, "term_frequencies": {term_id: freq}}}
  }
  该文件最初来自旧版废案 local_rag_bk（仅 2517 篇），本脚本负责增量补全新文献。

匹配方法（与废案 find_vac.py 完全一致，改动前务必确认）：
  1. name.json 每条 English_Name 可能「逗号分隔」多个英文名
     （如 "remote-operated vehicle, ROV"），按逗号拆成多个英文名，全部转小写；
  2. 用「词边界正则」在所有英文名上匹配 md 全文（先小写），统计每个 term_id 出现次数。

用法：
  python scripts/update_term_stats.py                 # 补全所有缺统计的文档
  python scripts/update_term_stats.py --ids 0470,2624 # 只补指定编号
  python scripts/update_term_stats.py --all           # 重算所有文档
  python scripts/update_term_stats.py --force         # 覆盖已有统计
  python scripts/update_term_stats.py --recompute-global  # 顺带重算 global 段

M3 集成（预留接口）：
  from update_term_stats import update_term_stats, compute_doc_term_stats
  update_term_stats([new_doc_id])   # 新文献入库后调用
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(errors="replace")  # GBK 控制台兜底

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
import catalog  # noqa: E402

STATS_PATH = config.TERMS_DIR / "term_stats_per_doc.json"
TERMS_PATH = config.TERMS_PATH

_name_to_id = None
_pattern = None


def load_terms():
    """加载 name.json，返回 [(term_id, [en_names])]，按最长英文名长度降序。

    与废案 find_vac.py 的 load_terms 保持一致：English_Name 按逗号拆多个英文名、转小写。
    """
    with open(TERMS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    terms = []
    for item in data:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("id") or "").strip()
        en_names = [n.strip().lower() for n in str(item.get("English_Name") or "").split(",") if n.strip()]
        if tid and en_names:
            terms.append((tid, en_names))
    terms.sort(key=lambda t: max(len(n) for n in t[1]), reverse=True)
    return terms


def _get_name_to_id():
    """构建 {lowercased_english_name: term_id}，长术语优先（与 find_vac.py 一致）。"""
    global _name_to_id
    if _name_to_id is None:
        m = {}
        for tid, en_names in load_terms():
            for en in en_names:
                if en not in m:
                    m[en] = tid
        _name_to_id = m
    return _name_to_id


def _get_pattern():
    global _pattern
    if _pattern is None:
        keywords = sorted(_get_name_to_id().keys(), key=len, reverse=True)
        _pattern = re.compile(r"\b(?:" + "|".join(re.escape(kw) for kw in keywords) + r")\b")
    return _pattern


def compute_doc_term_stats(md_text):
    """对一段 md 文本统计术语频次，返回 {"total_chars": int, "term_frequencies": {tid: freq}}。

    这是 M3 每篇新文献入库后要调用的核心函数。
    """
    content = md_text.lower()
    name_to_id = _get_name_to_id()
    pat = _get_pattern()
    freq = defaultdict(int)
    for m in pat.findall(content):
        tid = name_to_id.get(m)
        if tid:
            freq[tid] += 1
    return {"total_chars": len(md_text), "term_frequencies": dict(freq)}


def load_stats():
    """加载 term_stats_per_doc.json，返回完整 dict（缺失时返回空骨架）。"""
    if STATS_PATH.exists():
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"global": {}, "documents": {}}


def save_stats(stats):
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def _md_path(eid):
    return config.DATABASE_DIR / (str(eid) + "_md.txt")


def find_missing_ids():
    """返回 catalog 里有 md 文件、但 term_stats 里缺统计的文献编号列表。"""
    cat = catalog.Catalog.load(config.CATALOG_PATH)
    documents = load_stats().get("documents", {})
    missing = []
    for e in cat.entries:
        eid = str(e.get("id") or "")
        if not eid:
            continue
        if (eid + "_md.txt") not in documents and _md_path(eid).exists():
            missing.append(eid)
    return missing


def update_term_stats(doc_ids, force=False, verbose=True):
    """为指定文献编号补全/更新术语统计，写回 term_stats_per_doc.json。

    Args:
        doc_ids: 文献四位编号字符串列表。
        force: True 时覆盖已有统计，否则跳过已有统计。
    Returns:
        (updated, skipped)。
    """
    stats = load_stats()
    documents = stats.setdefault("documents", {})
    updated = 0
    skipped = 0
    for eid in doc_ids:
        doc_key = str(eid) + "_md.txt"
        if doc_key in documents and not force:
            skipped += 1
            continue
        p = _md_path(eid)
        if not p.exists():
            if verbose:
                print("跳过（无 md）:", eid, flush=True)
            skipped += 1
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        documents[doc_key] = compute_doc_term_stats(text)
        updated += 1
    save_stats(stats)
    if verbose:
        print("更新 %d 篇，跳过 %d 篇" % (updated, skipped), flush=True)
    return updated, skipped


def recompute_global(stats):
    """重算 global 段（average_term_length / term_uniqueness）。

    注意：原始生成脚本已遗失，此处公式是近似重建，仅供未来 M3 复活
    term_based_reranker 时参考；当前「问文献」只用到 documents 段。
    """
    documents = stats.get("documents", {})
    all_lens = [len(n) for _, en_names in load_terms() for n in en_names]
    avg = sum(all_lens) / len(all_lens) if all_lens else 0.0
    n_docs = len(documents)
    df = defaultdict(int)
    for doc in documents.values():
        for tid in doc.get("term_frequencies", {}):
            df[tid] += 1
    uniqueness = {tid: (1.0 - c / n_docs) for tid, c in df.items()} if n_docs else {}
    stats["global"] = {"average_term_length": avg, "term_uniqueness": uniqueness}
    return stats


def main():
    ap = argparse.ArgumentParser(description="补全文献术语频次统计")
    ap.add_argument("--ids", help="逗号分隔的文献编号，如 0470,2624")
    ap.add_argument("--all", action="store_true", help="重算所有有 md 的文档")
    ap.add_argument("--force", action="store_true", help="覆盖已有统计")
    ap.add_argument("--recompute-global", action="store_true", help="顺带重算 global 段")
    args = ap.parse_args()

    if args.ids:
        doc_ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.all:
        cat = catalog.Catalog.load(config.CATALOG_PATH)
        doc_ids = [str(e.get("id")) for e in cat.entries
                   if str(e.get("id")) and _md_path(str(e.get("id"))).exists()]
    else:
        doc_ids = find_missing_ids()
        if not doc_ids:
            print("没有缺统计的文档", flush=True)
            return

    print("待处理 %d 篇" % len(doc_ids), flush=True)
    update_term_stats(doc_ids, force=args.force)

    if args.recompute_global:
        stats = load_stats()
        recompute_global(stats)
        save_stats(stats)
        print("已重算 global 段", flush=True)


if __name__ == "__main__":
    main()
