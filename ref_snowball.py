"""凌泽引文雪球（M4-B 线）：批量滚 + 增量滚 + reconcile 出库。

技术路线（§18.2）：
- 复用 legacy/find_top_ref.py 的 prompt（一字不改），只改调用方式：
  qwen-plus -> deepseek-v4-flash，dashscope.Generation.call ->
  client.chat.completions.create（统一走 rag.get_answer_client）。
- 候选：catalog id>=2800 且 ocr_quality.total_score>=8.0（约 643 篇）。
  先 --limit 20 试跑验收 top5 质量，再放全量。
- 双文件：data/refs/top_references.json（引文图，永久只增不减）+
  data/refs/pending.json（待下载候选，动态）。
- 双滚：批量滚（本脚本，并发 15）+ 增量滚（ingest_weekly 入库收尾时对新入库
  每篇抽 top5，复用已读入的 md，放索引重建之前）。
- 出库：--reconcile 用 DOI（精确）+ 归一化标题（精确）去 pending 剔除，幂等。

M4-B 增强（用户确认）：
- 被推荐次数：引文图 _stats.citation_count 按「DOI 优先 / 归一化标题兜底」聚合
  （count + sources，同 DOI 必归一条）；pending 每条带 count（= sources 长度）。
- Crossref 确认：推荐阶段即送 Crossref（lookup_by_title，标题一致性 0.85，
  限速 1.2s/请求全局锁），命中则补权威 doi/title/journal/year/authors 到
  pending 与引文图（ref.crossref），未命中保留 LLM 草稿（matched=False）。
- 并发：批量滚默认 15 并发（--workers 可调）；Crossref 仍全局限速串行。

用法（脚本在 DSH 根目录，与 weekly.py 同级）：
  python ref_snowball.py --limit 20     # 批量滚前 20 篇（试跑验收）
  python ref_snowball.py                # 全量 643 篇（并发 15）
  python ref_snowball.py --ids 2800,2801  # 只处理指定编号
  python ref_snowball.py --workers 8    # 指定并发数
  python ref_snowball.py --no-confirm   # 跳过 Crossref 确认（只 LLM 抽取）
  python ref_snowball.py --refill       # 对引文图已有记录补 Crossref 确认（不调 LLM）
  python ref_snowball.py --dry-run      # 只列候选，不调 LLM 不落盘
  python ref_snowball.py --reconcile    # 出库：把已入库的从 pending 剔除（幂等）
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))  # 复用 build_catalog 的 Crossref lookup
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402
import catalog  # noqa: E402
import rag  # noqa: E402
import weekly  # noqa: E402
from build_catalog import lookup_by_title, lookup_by_doi  # noqa: E402

SNOWBALL_MODEL = "deepseek-v4-flash"
MAX_INPUT_CHARS = 1200000  # 与 legacy/find_top_ref.py 一致（约 30k tokens）
CROSSREF_MIN_RATIO = 0.85  # 标题一致性阈值（决策 45）
CROSSREF_DELAY = 1.2       # Crossref 限速秒/请求（坑 6）
DEFAULT_WORKERS = 15       # 批量滚并发数（LLM 抽取）

TOP_REFS_PATH = config.REFS_DIR / "top_references.json"
PENDING_PATH = config.REFS_DIR / "pending.json"

# 候选阈值（§18.2）：id>=2800 且 ocr_quality.total_score>=8.0
CAND_ID_MIN = 2800
CAND_OCR_MIN = 8.0

# ---- 全局锁：Crossref 限速（1.2s/请求）+ 文件写入（并发安全） ----
_crossref_lock = threading.Lock()
_last_crossref_ts = 0.0
_write_lock = threading.Lock()


def _crossref_throttle():
    """全局 Crossref 限速：保证任意时刻请求间隔 >= CROSSREF_DELAY。"""
    global _last_crossref_ts
    with _crossref_lock:
        now = time.time()
        wait = CROSSREF_DELAY - (now - _last_crossref_ts)
        if wait > 0:
            time.sleep(wait)
        _last_crossref_ts = time.time()


def _title_similar(a: str, b: str) -> float:
    return SequenceMatcher(None, catalog.normalize_title(a), catalog.normalize_title(b)).ratio()


# --------------------------------------------------------------------------- #
# 复用 legacy/find_top_ref.py 的 prompt（一字不改，只改调用方式）
# --------------------------------------------------------------------------- #
TOP_REF_PROMPT_TEMPLATE = """你是一位严谨的学术专家。请通读以下整篇学术论文（OCR 识别后的 Markdown 文本），从中识别出对本文研究**最重要、最具影响力的5篇参考文献**。

要求：
1. 这些文献应是本文的理论基础、方法来源、关键对比工作或被多次引用的核心文献。
2. 返回一个 **纯 JSON 对象**，仅包含一个字段："top_references"，其值是一个包含5个对象的列表。
3. 每个对象必须包含以下字段（若无法确定，请留空字符串或 null）：
   - "authors": 字符串列表（如 ["Zhang, Y.", "Li, X."])
   - "year": 整数（如 2021；若无法确定年份，可设为 null）
   - "title": 论文标题（字符串）
   - "journal": 期刊/会议名称（字符串）
4. **不要包含任何解释、前缀、后缀、Markdown 格式或额外字段**。
5. 如果论文中参考文献极少或无法识别，请返回空列表。

论文标题：《{title}》

论文全文（OCR 识别结果）：
{full_text}
"""


# --------------------------------------------------------------------------- #
# 解析（与 legacy 的 safe_json_loads 逻辑一致，剥离代码围栏后取首个 JSON）
# --------------------------------------------------------------------------- #
def safe_json_loads(text: str) -> Optional[Dict]:
    """从可能包含 markdown 代码围栏（三个反引号）的文本中提取并解析 JSON（与 legacy 一致）。"""
    bt = chr(96)  # 反引号
    fence = bt * 3
    text = (text or "").strip()
    if text.startswith(fence):
        text = text[len(fence):]
        if text.startswith("json"):
            text = text[4:]
    if text.endswith(fence):
        text = text[: -len(fence)]
    text = text.strip()
    start = text.find("{")
    if start == -1:
        return None
    try:
        return json.loads(text[start:])
    except json.JSONDecodeError:
        return None


def extract_top5(client, title: str, full_text: str) -> Dict[str, Any]:
    """对一篇论文抽 top5 参考文献（复用 legacy prompt，返回解析后的 dict）。"""
    if len(full_text) > MAX_INPUT_CHARS:
        full_text = full_text[:MAX_INPUT_CHARS]
    prompt = (TOP_REF_PROMPT_TEMPLATE
              .replace("{title}", title)
              .replace("{full_text}", full_text))
    try:
        resp = client.chat.completions.create(
            model=SNOWBALL_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            top_p=0.95,
            # 坑 14：deepseek-v4-flash 是推理模型，不设 max_tokens（会吞思考 token）
        )
        raw = resp.choices[0].message.content or ""
        parsed = safe_json_loads(raw.strip())
        if parsed is not None:
            return parsed
        return {"error": "JSON parsing failed", "raw_output": raw}
    except Exception as e:
        return {"error": "Exception during API call: " + str(e)}


# --------------------------------------------------------------------------- #
# Crossref 确认（推荐阶段送权威信息，方便下载）
# --------------------------------------------------------------------------- #
def crossref_confirm(ref: Dict[str, Any]) -> Dict[str, Any]:
    """用 Crossref 确认一条 ref 的权威信息（标题搜索 + 0.85 一致性校验）。

    返回 {matched, doi, title, journal, year, authors}；未命中保留 LLM 草稿
    （matched=False, doi=""）。失败（网络/限流）降级为未命中，不阻塞批量滚。
    """
    out = {
        "matched": False,
        "doi": "",
        "title": str(ref.get("title") or "").strip(),
        "journal": str(ref.get("journal") or "").strip(),
        "year": ref.get("year"),
        "authors": [str(a) for a in (ref.get("authors") or []) if str(a).strip()],
    }
    if not out["title"]:
        return out
    _crossref_throttle()
    try:
        rec = lookup_by_title(out["title"])
    except Exception:
        return out
    if rec is None:
        return out
    rec_title = str((rec.get("title") or [""])[0]).strip()
    if rec_title and _title_similar(rec_title, out["title"]) < CROSSREF_MIN_RATIO:
        return out  # 标题搜索命中但非同一篇（相似度不足），视为未命中
    out["matched"] = True
    out["doi"] = catalog.normalize_doi(rec.get("DOI"))
    if rec_title:
        out["title"] = rec_title
    ct = rec.get("container-title") or []
    if ct:
        out["journal"] = str(ct[0]).strip()
    dp = (rec.get("issued") or {}).get("date-parts") or []
    if dp and dp[0]:
        y = catalog.parse_year(dp[0][0])
        if y:
            out["year"] = y
    authors = []
    for a in (rec.get("author") or []):
        g = str(a.get("given", "")).strip()
        f = str(a.get("family", "")).strip()
        n = f"{g} {f}".strip() if g else f
        if n:
            authors.append(n)
    if authors:
        out["authors"] = authors[:3]
    return out


# --------------------------------------------------------------------------- #
# 双文件读写（data/refs/）
# --------------------------------------------------------------------------- #
def _load_json(path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_refs() -> Dict[str, Any]:
    """引文图：{paper_id: {title, refs, generated_at}, "_stats": {...}}，永久只增不减。"""
    return _load_json(TOP_REFS_PATH, {})


def load_pending() -> Dict[str, Any]:
    """待下载候选：{"updated_at": ..., "items": [...]}。"""
    return _load_json(PENDING_PATH, {"updated_at": "", "items": []})


def save_pending(pending: Dict[str, Any]) -> None:
    pending["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_json(PENDING_PATH, pending)


def _ref_key(r: Dict[str, Any]) -> str:
    """聚合 key：Crossref 命中的 DOI 优先（唯一稳定），否则归一化标题。"""
    cr = r.get("crossref") if isinstance(r, dict) else None
    if isinstance(cr, dict) and cr.get("matched") and cr.get("doi"):
        return "doi:" + str(cr["doi"]).strip().lower()
    t = str(r.get("title") or "").strip()
    return "title:" + catalog.normalize_title(t) if t else ""


def recompute_stats(refs_data: Dict[str, Any]) -> Dict[str, Any]:
    """重算引文图 _stats：按「DOI 优先 / 归一化标题兜底」聚合被推荐次数（count + sources）。

    用 DOI 优先聚合可避免「同一文献 LLM 标题写法不同」被拆成多条（同 DOI 必归一条）。
    """
    counts = {}
    for eid, rec in refs_data.items():
        if eid == "_stats" or not isinstance(rec, dict):
            continue
        refs = rec.get("refs")
        if not isinstance(refs, list):
            continue
        for r in refs:
            if not isinstance(r, dict):
                continue
            key = _ref_key(r)
            if not key:
                continue
            t = str(r.get("title") or "").strip()
            st = counts.setdefault(key, {"count": 0, "titles": [], "sources": []})
            st["count"] += 1
            if t and t not in st["titles"]:
                st["titles"].append(t)
            if eid not in st["sources"]:
                st["sources"].append(eid)
    refs_data["_stats"] = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "citation_count": counts,
    }
    return counts


def append_pending_items(pending: Dict[str, Any], refs: List[Dict], paper_id: str,
                         confirmed: Optional[List[Dict]] = None) -> int:
    """把一篇论文抽出的 top5 追加进 pending（标题归一化去重，sources 合并）。

    confirmed: crossref_confirm 结果列表（与 refs 等长）或 None。
    命中 Crossref 的条目带权威字段（doi/title/journal/year/authors/crossref_matched）。
    返回新增条数（已存在的只合并 sources 并补字段，不计新增）。
    """
    items = pending.setdefault("items", [])
    by_norm = {}
    for it in items:
        by_norm[catalog.normalize_title(it.get("title"))] = it
    added = 0
    for i, ref in enumerate(refs):
        if not isinstance(ref, dict):
            continue
        title = str(ref.get("title") or "").strip()
        if not title:
            continue
        cr = (confirmed[i] if confirmed and i < len(confirmed) else None) or {}
        final_title = cr.get("title") or title
        key = catalog.normalize_title(final_title)
        if key in by_norm:
            it = by_norm[key]
            srcs = it.setdefault("sources", [])
            if paper_id not in srcs:
                srcs.append(paper_id)
            it["count"] = len(srcs)
            if cr.get("matched") and not it.get("doi"):
                it.update({
                    "doi": cr.get("doi", ""),
                    "title": final_title,
                    "journal": cr.get("journal") or it.get("journal", ""),
                    "year": cr.get("year") if cr.get("year") is not None else it.get("year"),
                    "authors": cr.get("authors") or it.get("authors", []),
                    "crossref_matched": True,
                })
        else:
            item = {
                "title": final_title,
                "authors": (cr.get("authors") if cr.get("matched")
                            else [str(a) for a in (ref.get("authors") or []) if str(a).strip()]),
                "year": cr.get("year") if cr.get("matched") else ref.get("year"),
                "journal": (cr.get("journal") if cr.get("matched")
                            else str(ref.get("journal") or "").strip()),
                "doi": cr.get("doi", "") if cr.get("matched") else "",
                "crossref_matched": bool(cr.get("matched")),
                "sources": [paper_id],
                "count": 1,
                "first_seen": datetime.now().strftime("%Y-%m-%d"),
            }
            items.append(item)
            by_norm[key] = item
            added += 1
    return added


def _update_pending_from_confirmed(pending: Dict[str, Any], refs: List[Dict],
                                   confirmed: List[Dict]) -> int:
    """refill 用：用 Crossref 确认结果补全 pending 中已有 item 的权威字段（只补不改错）。"""
    items = pending.setdefault("items", [])
    by_norm = {}
    for it in items:
        by_norm[catalog.normalize_title(it.get("title"))] = it
    n_upd = 0
    for ref, cr in zip(refs, confirmed):
        if not cr.get("matched"):
            continue
        t = cr.get("title") or str(ref.get("title") or "")
        it = by_norm.get(catalog.normalize_title(t))
        if it is None:
            continue  # pending 里没有（可能已被 reconcile 剔除），不重新加
        if not it.get("doi") and cr.get("doi"):
            it["doi"] = cr["doi"]
            it["title"] = t
            it["journal"] = cr.get("journal") or it.get("journal", "")
            it["year"] = cr.get("year") if cr.get("year") is not None else it.get("year")
            it["authors"] = cr.get("authors") or it.get("authors", [])
            it["crossref_matched"] = True
            n_upd += 1
    return n_upd


# --------------------------------------------------------------------------- #
# 单篇处理（批量滚 / 增量滚共用）
# --------------------------------------------------------------------------- #
def process_one_md(client, cat, eid: str, md_text: str, dry_run: bool = False,
                   confirm: bool = True) -> Dict[str, Any]:
    """核心：LLM 抽取 top5 -> Crossref 确认 -> 写引文图（含 _stats）+ 追加 pending。

    增量滚复用此函数（传已读入的 md，不重新读文件）。并发安全：文件写入持锁。
    """
    entry = cat.get_by_id(eid)
    if entry is None:
        return {"eid": eid, "status": "skipped_no_entry"}
    _h, body = rag.split_json_header_and_body(md_text)
    title = entry.get("title") or ""
    result = extract_top5(client, title, body)
    refs = []
    err = None
    raw_output = ""
    if isinstance(result, dict):
        got = result.get("top_references")
        if isinstance(got, list):
            refs = [r for r in got if isinstance(r, dict)]
        else:
            err = result.get("error")
            raw_output = str(result.get("raw_output") or "")[:4000]
    if dry_run:
        return {"eid": eid, "status": "dry_run", "n_refs": len(refs)}
    confirmed = []
    if confirm:
        for r in refs:
            confirmed.append(crossref_confirm(r))
    with _write_lock:
        refs_data = load_refs()
        rec = {
            "title": title,
            "refs": refs,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if err:
            rec["error"] = str(err)[:2000]
            rec["raw_output"] = raw_output
        for r, cr in zip(refs, confirmed):
            r["crossref"] = cr  # 每条 ref 附权威确认信息（matched/doi/...）
        refs_data[eid] = rec
        recompute_stats(refs_data)
        _save_json(TOP_REFS_PATH, refs_data)
        pending = load_pending()
        added = append_pending_items(pending, refs, eid, confirmed)
        save_pending(pending)
    n_matched = sum(1 for cr in confirmed if cr.get("matched"))
    return {"eid": eid, "status": "ok", "n_refs": len(refs),
            "n_crossref": n_matched, "n_new_pending": added}


def process_one(client, cat, eid: str, dry_run: bool = False,
                confirm: bool = True) -> Dict[str, Any]:
    """批量滚：读 md 文件后走 process_one_md。"""
    md_path = config.DATABASE_DIR / (str(eid) + "_md.txt")
    if not md_path.exists():
        return {"eid": eid, "status": "skipped_no_md"}
    md_text = md_path.read_text(encoding="utf-8", errors="ignore")
    return process_one_md(client, cat, eid, md_text, dry_run=dry_run, confirm=confirm)


# --------------------------------------------------------------------------- #
# 候选 / refill / 出库
# --------------------------------------------------------------------------- #
def list_candidates(cat) -> List[str]:
    """候选（§18.2）：id>=2800 且 ocr_quality.total_score>=8.0，约 643 篇。"""
    out = []
    for e in cat.entries:
        eid = str(e.get("id") or "")
        if not eid.isdigit():
            continue
        if int(eid) < CAND_ID_MIN:
            continue
        q = e.get("ocr_quality") or {}
        try:
            score = float(q.get("total_score", 0))
        except (TypeError, ValueError):
            score = 0.0
        if score >= CAND_OCR_MIN:
            out.append(eid)
    return sorted(out)


def refill_crossref(dry_run: bool = False) -> int:
    """对引文图已有记录补 Crossref 确认（不调 LLM），更新 refs.crossref 与 pending 权威字段。"""
    refs_data = load_refs()
    pending = load_pending()
    n_upd = 0
    n_refs = 0
    for eid, rec in list(refs_data.items()):
        if eid == "_stats" or not isinstance(rec, dict):
            continue
        refs = rec.get("refs")
        if not isinstance(refs, list) or not refs:
            continue
        n_refs += len(refs)
        confirmed = [crossref_confirm(r) for r in refs]
        for r, cr in zip(refs, confirmed):
            r["crossref"] = cr
        if not dry_run:
            with _write_lock:
                recompute_stats(refs_data)
                _save_json(TOP_REFS_PATH, refs_data)
                pending = load_pending()
                n_upd += _update_pending_from_confirmed(pending, refs, confirmed)
                save_pending(pending)
    print("refill：已扫描 %d 条引文图记录（%d 条参考文献）" % (
        sum(1 for k in refs_data if k != "_stats"), n_refs))
    return n_upd


def reconcile(cat, dry_run: bool = False) -> Dict[str, Any]:
    """出库：pending 里已入库的剔除，幂等可重跑。

    只做 O(1) 精确匹配，不做模糊匹配（模糊命中的极少数留在 pending 由下载时人工判断）：
    - 有 DOI（Crossref 权威确认）：catalog.get_by_doi 精确命中即剔除；未命中视为库外保留。
    - 无 DOI（LLM 草稿、Crossref 未命中）：归一化标题精确命中即剔除。
    """
    pending = load_pending()
    items = pending.get("items", [])
    kept = []
    removed = []
    # 预索引：归一化标题 -> 条目（O(1) 精确命中）
    title_index = {}
    for e in cat.entries:
        nt = catalog.normalize_title(e.get("title"))
        if nt and nt not in title_index:
            title_index[nt] = e
    for it in items:
        doi = str(it.get("doi") or "").strip()
        matched = None
        if doi:
            matched = cat.get_by_doi(doi)
        elif it.get("title"):
            nt = catalog.normalize_title(it.get("title"))
            if nt and nt in title_index:
                matched = title_index[nt]
        if matched is not None:
            removed.append({
                "title": it.get("title", ""),
                "matched_id": matched.get("id"),
                "matched_doi": matched.get("doi", ""),
            })
        else:
            kept.append(it)
    pending["items"] = kept
    if not dry_run:
        save_pending(pending)
    return {"kept": len(kept), "removed": len(removed), "removed_detail": removed}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="凌泽引文雪球（M4-B）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 篇候选（试跑）")
    ap.add_argument("--ids", default=None, help="逗号分隔编号，只处理这些")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help="并发数（LLM 抽取），默认 %d" % DEFAULT_WORKERS)
    ap.add_argument("--no-confirm", action="store_true", help="跳过 Crossref 确认（只 LLM 抽取）")
    ap.add_argument("--dry-run", action="store_true", help="只列候选，不调 LLM 不落盘")
    ap.add_argument("--reconcile", action="store_true", help="出库：剔除已入库的 pending")
    ap.add_argument("--refill", action="store_true",
                    help="对引文图已有记录补 Crossref 确认（不调 LLM，幂等）")
    args = ap.parse_args()

    cat = catalog.Catalog.load(config.CATALOG_PATH)

    if args.reconcile:
        res = reconcile(cat, dry_run=args.dry_run)
        print("reconcile：保留 %d 条，剔除 %d 条%s" % (
            res["kept"], res["removed"], "（dry-run）" if args.dry_run else ""))
        for r in res["removed_detail"]:
            print("  剔除 -> %s（匹配 %s, doi=%s）" % (
                r["title"][:60], r["matched_id"], r["matched_doi"] or "无"))
        return

    if args.refill:
        if args.dry_run:
            print("refill：dry-run 模式只扫描不落盘。")
            refill_crossref(dry_run=True)
            return
        n = refill_crossref(dry_run=False)
        print("refill 完成：更新 %d 条 pending 的 Crossref 权威字段。" % n)
        return

    if args.ids:
        eids = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        cand = list_candidates(cat)
        eids = cand[: args.limit] if args.limit else cand

    refs_data = load_refs()
    todo = [e for e in eids if args.dry_run or e not in refs_data]
    if not todo:
        print("没有待处理的候选（引文图已覆盖全部指定编号）。"
              "如需给已有记录补 Crossref 确认，请用 --refill。")
        return
    print("候选 %d 篇，待抽 %d 篇%s | 并发 %d%s" % (
        len(eids), len(todo), "（dry-run，不调 LLM）" if args.dry_run else "",
        args.workers, "" if args.no_confirm else " | 含 Crossref 确认"))
    if args.dry_run:
        for e in todo:
            ent = cat.get_by_id(e)
            print("  %s | %s" % (e, (ent.get("title") or "")[:60]))
        return

    client = weekly.get_deepseek_client(SNOWBALL_MODEL)
    n_ok = 0
    n_refs_total = 0
    n_cr_total = 0
    fails = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, client, cat, e,
                          dry_run=args.dry_run, confirm=not args.no_confirm): e
                for e in todo}
        for fut in as_completed(futs):
            eid = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                print("  %s 出错: %s" % (eid, repr(e)), flush=True)
                fails.append(eid)
                continue
            status = res.get("status")
            if status == "ok":
                n_ok += 1
                n_refs_total += res.get("n_refs", 0)
                n_cr_total += res.get("n_crossref", 0)
                print("[ok] %s: top5=%d crossref=%d 新增pending=%d" % (
                    eid, res.get("n_refs", 0), res.get("n_crossref", 0),
                    res.get("n_new_pending", 0)), flush=True)
            else:
                print("  %s 跳过: %s" % (eid, status), flush=True)
    print("完成：成功 %d/%d，共抽取 %d 条参考文献，Crossref 命中 %d 条%s" % (
        n_ok, len(todo), n_refs_total, n_cr_total,
        ("；失败 %d 篇（重跑自动跳过已成功篇）" % len(fails)) if fails else ""))


if __name__ == "__main__":
    main()
