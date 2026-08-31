"""段② 周更入库：改名 + OCR 提示 + 三任务总结 + 标题/DOI 匹配入库 + 收尾。

整合旧代码（优雅复用，不重写）：
- add_new_step1.py  改名 + 大小查重（用 catalog.next_id() 取代目录扫描）
- wsl_mineru.sh     OCR 产出约定：output/{id}/auto/{id}.md -> database/{id}_md.txt
- add_new_step3.py  三任务总结（weekly.SUMMARY_PROMPT_TEMPLATE：OCR 质量 + 总结 + 要点）
- build_catalog.py  Crossref lookup_by_doi / lookup_by_title（权威元信息，决策 16/17）
- attach_paths.py   回填路径 + 状态（catalog.upsert）
- update_term_stats.py  术语频次补全（update_term_stats([new_id])）
- build_index.py    索引重建（rag.build_index，本机全量；MD 改服务器增量）

人工步骤（决策 18）：手动下载 PDF 丢进 data/inbox/，mineru OCR 在 WSL 里跑。

用法：
  python scripts/ingest_weekly.py                  # 改名 inbox + 提示待OCR + 总结入库 + 收尾
  python scripts/ingest_weekly.py --dry-run        # 只列出将处理什么，不改动
  python scripts/ingest_weekly.py --ids 3699,3700  # 只处理指定编号
  python scripts/ingest_weekly.py --no-reindex     # 跳过索引重建（试跑用）
  python scripts/ingest_weekly.py --source ref_snowball  # 引文雪球候选入库（§18.2 共用通道）
  python scripts/ingest_weekly.py --no-snowball          # 跳过引文雪球增量滚
"""
import argparse
import base64
import hashlib
import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402
import catalog  # noqa: E402
import weekly  # noqa: E402
from build_catalog import lookup_by_doi, lookup_by_title  # noqa: E402

INBOX_DIR = config.DATA_DIR / "inbox"

# 数据仓库 DOI 前缀（md 全文抽到的第一个 DOI 常是数据引用而非论文本体，需排除）
_DATA_DOI_PREFIXES = (
    "10.5281/",   # Zenodo
    "10.1594/",   # PANGAEA
    "10.24381/",  # Copernicus CDS
    "10.15784/",  # USAP-DC
    "10.34992/",  # 数据仓库
    "10.21227/",  # IEEE DataPort
    "10.6084/",   # figshare
    "10.17026/",  # DANS
    "10.18739/",  # Arctic Data Center
    "10.17882/",  # SEANOE
    "10.5061/",   # Dryad
)


def is_data_doi(doi: str) -> bool:
    """判断 DOI 是否为数据仓库/补充材料 DOI（非论文本体 DOI）。"""
    if not doi:
        return False
    low = doi.lower()
    if low.startswith(_DATA_DOI_PREFIXES):
        return True
    if "-supplement" in low or low.rstrip("/").endswith("/s1"):
        return True
    return False


def _title_similar(a: str, b: str) -> float:
    """标题归一化相似度（0~1），用于校验 DOI 命中的记录是否真是本篇论文。"""
    return SequenceMatcher(None, catalog.normalize_title(a), catalog.normalize_title(b)).ratio()


def _is_preprint(rec: dict) -> bool:
    """预印本判定：Crossref type=posted-content 或 subtype=preprint。"""
    return rec.get("type") == "posted-content" or rec.get("subtype") == "preprint"


# --------------------------------------------------------------------------- #
# 图注（DeepSeek-V4-Flash-Vision-Exp，官方 API，base64 内联，并发 max 10）
# 原 qwen3-vl-flash 走百炼 MultiModalConversation + file://；现已切到 DeepSeek 官方
# OpenAI 兼容接口（https://api.deepseek.com），图片以 data URL base64 内联传入。
# 视觉模型名以 rag.VL_MODEL 为准（单一真源，见 rag.py）。
# --------------------------------------------------------------------------- #
_IMAGE_MIME = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def _detect_image_mime(path: Path) -> str:
    """按后缀判 MIME；未知后缀回退 image/jpeg（DeepSeek 按内容判断格式）。"""
    return _IMAGE_MIME.get(path.suffix.lower(), "image/jpeg")


def _extract_image_refs(md_content: str):
    pattern = re.compile(r'!\[.*?\]\((.*?)\)', re.IGNORECASE)
    return pattern.findall(md_content or "")


def _get_context_around_image(md_content: str, image_filename: str, context_length: int = 2000) -> str:
    pattern = re.compile(r'(!\[.*?\]\()?([^\s\)]*?)' + re.escape(image_filename) + r'([^\s\)]*?\))?', re.IGNORECASE)
    for m in pattern.finditer(md_content):
        start = max(0, m.start() - context_length)
        end = min(len(md_content), m.end() + context_length)
        return md_content[start:end]
    return "未找到对应的图片"


def _generate_image_caption(image_path, paper_title: str, md_content: str) -> str:
    import rag
    context = _get_context_around_image(md_content, image_path.name)
    if context == "未找到对应的图片":
        return "[图注生成失败: 未在文档中找到图片引用或上下文]"
    prompt = (
        f"你正在分析一篇题为《{paper_title}》的学术论文。\n"
        "请根据这张图片或文本扫描件及其上下文节选内容，生成一段 50-300 字的学术性图注（figure caption），"
        "描述图中展示的数据、方法、结果或结构，并尽可能联系论文上下文。\n"
        "如果图片内容为公式，请说明“该图片内容为一公式，其内容如下：”，并使用LaTeX格式转写公式内容，无需给出图注和说明。\n"
        "如果内容为文本扫描，请直接说明“上传内容为文本，其内容如下”，然后给出文本内容，无需给出说明。\n"
        "不要编造未在图中出现的信息，请用上下文使用的同一语种（中文/英文）进行图注。\n\n"
        f"{context}"
    )
    try:
        if not image_path.exists():
            return "[图注生成失败: 图片文件不存在]"
        mime = _detect_image_mime(image_path)
        b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        client, model = rag.get_vision_client()
        resp = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }],
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return "[图注生成失败: 模型返回空内容]"
        return text
    except Exception as e:
        return f"[图注生成失败: {e}]"


def generate_captions_for_paper(eid: str, md: str) -> str:
    """提取 md 引用的图片，并发生成图注，返回图注文本块。"""
    img_dir = config.IMAGES_DIR / str(eid)
    if not img_dir.exists():
        return "无图像或图注生成失败。"
    image_paths = []
    for ref in _extract_image_refs(md):
        full = img_dir / Path(ref).name
        if full.exists() and full not in image_paths:
            image_paths.append(full)
    if not image_paths:
        return "无图像或图注生成失败。"
    captions = []
    max_workers = min(10, len(image_paths))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_img = {ex.submit(_generate_image_caption, p, eid, md): p for p in image_paths}
        for fut in as_completed(future_to_img):
            p = future_to_img[fut]
            try:
                captions.append((p.name, fut.result()))
            except Exception as exc:
                captions.append((p.name, f"[图注生成失败: {exc}]"))
    captions.sort(key=lambda x: x[0])
    return "\n\n".join(f"[图 {i+1}: {name}]\n{caption}" for i, (name, caption) in enumerate(captions))


# --------------------------------------------------------------------------- #
# 术语（对齐 legacy/add_new_step3.py：name.json 中英对照注入）
# --------------------------------------------------------------------------- #
_name_mapping = None


def _load_name_mapping():
    with open(config.TERMS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    mapping = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        en = str(item.get("English_Name", "")).strip()
        zh = str(item.get("Chinese_Name", "")).strip()
        if en and zh:
            mapping[en] = zh
    return mapping


def _get_name_mapping():
    global _name_mapping
    if _name_mapping is None:
        _name_mapping = _load_name_mapping()
    return _name_mapping


def extract_terms_text(md: str) -> str:
    mapping = _get_name_mapping()
    content_lower = md.lower()
    found = {}
    for eng, chn in mapping.items():
        if eng.lower() in content_lower:
            found[eng] = chn
    if found:
        terms_list = "\n".join(f"- {eng} → {chn}" for eng, chn in found.items())
        return f"\n\n【术语翻译参考】\n以下是在文中检测到的专业术语及其官方中文翻译，请你在理解和生成内容时优先采用这些译法：\n{terms_list}\n"
    return "\n\n【术语翻译参考】\n未检测到预定义术语。"


# --------------------------------------------------------------------------- #
# 改名（复用 add_new_step1 逻辑，next_id 来自 catalog）
# --------------------------------------------------------------------------- #
def build_size_map(pdf_dir: Path) -> dict:
    m = {}
    for f in pdf_dir.glob("????.pdf"):
        if f.is_file():
            m.setdefault(f.stat().st_size, f)
    return m


def rename_inbox(cat, dry_run: bool, source: str = "weekly") -> list:
    """把 inbox 里的 PDF 改名四位编号移入 data/pdf（大小查重），返回新编号列表。

    改名后立即 upsert 占位条目（status=downloaded），落实「下载成功后才入 catalog」
    并保证 next_id 不会重复分配（否则分批丢 PDF 会覆盖已改名文件）。
    """
    if not INBOX_DIR.exists():
        return []
    size_map = build_size_map(config.PDF_DIR)
    renamed = []
    current = None
    for f in sorted(INBOX_DIR.glob("*.pdf")):
        size = f.stat().st_size
        if size in size_map:
            print(f"⚠️ 重复跳过: {f.name} 与 {size_map[size].name} 大小相同 ({size} 字节)")
            continue
        if current is None:
            # 起始编号取 catalog.next_id 与 pdf 目录最大编号的较大者，双保险防覆盖
            pdf_max = max((int(p.stem) for p in config.PDF_DIR.glob("????.pdf") if p.stem.isdigit()), default=-1)
            current = max(int(cat.next_id()), pdf_max + 1)
        new_id = f"{current:04d}"
        dst = config.PDF_DIR / f"{new_id}.pdf"
        if dry_run:
            print(f"[dry-run] {f.name} -> {new_id}.pdf")
        else:
            shutil.move(str(f), str(dst))
            print(f"✅ 改名: {f.name} -> {new_id}.pdf")
            # 占位条目：PDF 已就位（下载成功）即入 catalog，status=downloaded
            cat.upsert(catalog.new_entry(
                id=new_id, filename=f"{new_id}.pdf",
                source=source, status="downloaded",
                pdf_path=f"pdf/{new_id}.pdf",
                added_at=datetime.now().strftime("%Y-%m-%d"),
            ))
            cat.save(config.CATALOG_PATH)
        size_map[size] = dst
        renamed.append(new_id)
        current += 1
    return renamed


# --------------------------------------------------------------------------- #
# 扫描待处理编号
# --------------------------------------------------------------------------- #
def scan_pdf_ids() -> list:
    ids = []
    for f in config.PDF_DIR.glob("????.pdf"):
        ids.append(f.stem)
    return sorted(ids)


def needs_ocr(eid: str) -> bool:
    return not (config.DATABASE_DIR / f"{eid}_md.txt").exists()


def needs_summary(eid: str) -> bool:
    return (config.DATABASE_DIR / f"{eid}_md.txt").exists() and            not (config.DATABASE_DIR / f"{eid}_summary.txt").exists()


# --------------------------------------------------------------------------- #
# 总结 + 入库
# --------------------------------------------------------------------------- #
def process_one(client, eid: str, dry_run: bool, source: str = "weekly") -> dict:
    """对单个编号：读 md -> 三任务总结 -> Crossref 校验 -> 写 summary -> 造 entry。"""
    md_path = config.DATABASE_DIR / f"{eid}_md.txt"
    md = md_path.read_text(encoding="utf-8", errors="ignore")

    # 图注 + 术语（对齐 legacy/add_new_step3.py），full_context = md + 图注 + 术语
    captions_text = generate_captions_for_paper(eid, md)
    terms_text = extract_terms_text(md)
    n_captions = captions_text.count("[图 ")
    n_terms = terms_text.count("\n- ")
    print(f"  [中间] 图注 {n_captions} 张 | 术语 {n_terms} 条")
    paper_id = hashlib.sha256(str(eid).encode("utf-8")).hexdigest()[:16]
    full_context = (
        f"OCR 识别文本（Markdown）：\n{md[:200000]}\n\n"
        f"图像图注（由 DeepSeek-V4-Flash-Vision-Exp 生成）：\n{captions_text}{terms_text}"
    )

    prompt = (weekly.SUMMARY_PROMPT_TEMPLATE
              .replace("{terms_text}", terms_text)
              .replace("{paper_id}", paper_id)
              .replace("{full_context}", full_context))
    print(f"  [中间] prompt {len(prompt)} 字符")
    resp = client.chat.completions.create(
        model=weekly.SUMMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = resp.choices[0].message.content or ""
    print(f"  [中间] LLM finish={resp.choices[0].finish_reason} raw={len(raw)} 字符")
    draft, summary, key_points = weekly.parse_summary_output(raw)
    print(f"  [中间] 解析 draft字段={list(draft.keys()) if draft else '空'} | summary={len(summary)} 字 | 要点={len(key_points)} 字")

    draft_title = (draft.get("title") or "").strip()
    draft_doi = catalog.normalize_doi(draft.get("doi", ""))
    md_doi = weekly.extract_doi_from_md(md)
    draft_authors = [str(a).strip() for a in (draft.get("authors") or []) if str(a).strip()]
    draft_journal = (draft.get("journal") or "").strip()
    draft_year = catalog.parse_year(draft.get("publication_year"))
    ocr_quality = draft.get("ocr_quality_scores") or {}

    # Crossref 校验（决策 16/17：新文献用 Crossref 权威，不靠 LLM 判身份）
    # 优先 draft_doi（LLM 提取的论文 DOI），md_doi 兜底；两者都过滤数据仓库 DOI；
    # 命中后校验标题一致性（< 0.85 判为参考文献/数据引用 DOI，弃用转标题搜索）。
    rec = None
    for _d in (draft_doi, md_doi):
        if not _d or is_data_doi(_d):
            continue
        _r = lookup_by_doi(_d)
        if _r is None:
            continue
        if _is_preprint(_r):
            continue  # 预印本，不当作正式论文
        if draft_title:
            _rt = str((_r.get("title") or [""])[0]).strip()
            if _rt and _title_similar(_rt, draft_title) < 0.85:
                continue  # DOI 命中的是别的论文（参考文献/数据引用），弃用
        rec = _r
        break
    if rec is None and draft_title:
        rec = lookup_by_title(draft_title)
        if rec is not None and _is_preprint(rec):
            rec = None  # 标题搜索也命中预印本，弃用转 manual

    if rec is not None:
        title = str((rec.get("title") or [""])[0]).strip() or draft_title
        doi = catalog.normalize_doi(rec.get("DOI")) or draft_doi
        journal = str((rec.get("container-title") or [""])[0]).strip() or draft_journal
        year = None
        dp = (rec.get("issued") or {}).get("date-parts") or []
        if dp and dp[0]:
            year = catalog.parse_year(dp[0][0])
        year = year if year is not None else draft_year
        authors = []
        for a in (rec.get("author") or []):
            g = str(a.get("given", "")).strip()
            f = str(a.get("family", "")).strip()
            n = f"{g} {f}".strip() if g else f
            if n:
                authors.append(n)
        if not authors:
            authors = draft_authors
        meta_origin = "crossref"
    else:
        title, doi, journal, year, authors = draft_title, draft_doi, draft_journal, draft_year, draft_authors
        meta_origin = "manual"

    authors = authors[:3]
    authors_raw = ", ".join(authors)

    # 写 summary 文件（JSON 头 + 总结 + <要点> + 要点，§9.3）
    header = {
        "filename": f"{eid}.pdf",
        "author": authors_raw,
        "title": title,
        "journal": journal,
        "year": str(year) if year else "",
        "doi": doi,
        "ocr_quality_scores": ocr_quality,
    }
    body = weekly.compose_summary_body(summary, key_points)
    sm_path = config.DATABASE_DIR / f"{eid}_summary.txt"
    if not dry_run:
        sm_path.write_text(
            json.dumps(header, ensure_ascii=False, indent=2) + chr(10) * 2 + body,
            encoding="utf-8",
        )

    if rec is not None:
        entry = catalog.entry_from_crossref(rec, source=source, eid=eid)
        # entry_from_crossref 已含 title/doi/journal/year/authors，此处回填剩余字段
        entry["authors"] = authors          # 截断到 3，与 summary header / §9.1 一致
        entry["authors_raw"] = authors_raw
        entry["ocr_quality"] = ocr_quality
        entry["status"] = "summarized"
        entry["pdf_path"] = f"pdf/{eid}.pdf"
        entry["md_path"] = f"database/{eid}_md.txt"
        entry["summary_path"] = f"database/{eid}_summary.txt"
        entry["added_at"] = datetime.now().strftime("%Y-%m-%d")
    else:
        entry = catalog.new_entry(
            id=eid, filename=f"{eid}.pdf", title=title, doi=doi, journal=journal,
            year=year, authors=authors, authors_raw=authors_raw,
            ocr_quality=ocr_quality, meta_origin="manual", source=source,
            status="summarized",
            pdf_path=f"pdf/{eid}.pdf", md_path=f"database/{eid}_md.txt",
            summary_path=f"database/{eid}_summary.txt",
            added_at=datetime.now().strftime("%Y-%m-%d"),
        )
    # step3 结束，删除过程文件图片（决策：图片不永久存，仅作过程文件）
    if not dry_run:
        img_dir = config.IMAGES_DIR / str(eid)
        if img_dir.exists():
            shutil.rmtree(str(img_dir), ignore_errors=True)
    return entry


# --------------------------------------------------------------------------- #
# 收尾：术语频次 + 索引
# --------------------------------------------------------------------------- #
def finish(new_ids, reindex: bool, source: str = "weekly", snowball: bool = True):
    if not new_ids:
        print("无新入库文献，跳过收尾。")
        return
    import update_term_stats  # noqa: E402 惰性 import
    update_term_stats.update_term_stats(new_ids)

    # 引文雪球增量滚（§18.2）：对新入库每篇抽 top5，放索引重建之前；
    # 复用已读入的 md，不重复读文件。--no-snowball 可跳过。
    if snowball:
        import ref_snowball  # noqa: E402 惰性 import
        print("引文雪球增量滚（%d 篇）…" % len(new_ids))
        try:
            _client = weekly.get_deepseek_client(ref_snowball.SNOWBALL_MODEL)
        except Exception as e:
            print("  雪球 client 初始化失败，跳过增量滚:", repr(e))
            _client = None
        if _client is not None:
            _cat = catalog.Catalog.load(config.CATALOG_PATH)
            for _eid in new_ids:
                _md_path = config.DATABASE_DIR / (_eid + "_md.txt")
                if not _md_path.exists():
                    continue
                _md = _md_path.read_text(encoding="utf-8", errors="ignore")
                try:
                    _res = ref_snowball.process_one_md(_client, _cat, _eid, _md)
                    print("  %s -> %s（top5 %d 条，新增 pending %d）" % (
                        _eid, _res.get("status"),
                        _res.get("n_refs", 0), _res.get("n_new_pending", 0)))
                except Exception as _e:
                    print("  %s 增量滚出错: %s" % (_eid, repr(_e)))

    if reindex:
        import rag  # noqa: E402 惰性 import
        print("重建 FAISS 索引（本机全量）…")
        rag.build_index(batch_size=10, limit=None)
    else:
        print("已跳过索引重建（--no-reindex）。")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ids", default=None, help="逗号分隔编号，只处理这些")
    ap.add_argument("--no-reindex", action="store_true", help="跳过索引重建")
    ap.add_argument("--source", default="weekly",
                    help="入库来源（weekly/ref_snowball/manual），默认 weekly（§18.2 共用入库通道）")
    ap.add_argument("--no-snowball", action="store_true", help="跳过引文雪球增量滚")
    args = ap.parse_args()

    cat = catalog.Catalog.load(config.CATALOG_PATH)

    if args.ids:
        target_ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        # 阶段 1：改名 inbox
        renamed = rename_inbox(cat, args.dry_run, args.source)
        target_ids = scan_pdf_ids()
        if not args.dry_run and renamed:
            print()

    # 待 OCR 清单
    ocr_ids = [eid for eid in target_ids if needs_ocr(eid)]
    if ocr_ids:
        print(f"⏳ 待 OCR {len(ocr_ids)} 篇：{', '.join(ocr_ids)}")
        print("   WSL 批量 OCR：bash scripts/wsl_ocr.sh " + " ".join(ocr_ids))

    # 阶段 2：总结入库
    todo = [eid for eid in target_ids if needs_summary(eid)]
    if not todo:
        print("没有待总结入库的文献。")
    else:
        print(f"📝 待总结入库 {len(todo)} 篇：{', '.join(todo)}")
        client = weekly.get_deepseek_client()
        new_ids = []
        for i, eid in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {eid}")
            try:
                entry = process_one(client, eid, args.dry_run, args.source)
                if not args.dry_run:
                    cat.upsert(entry)
                    cat.save(config.CATALOG_PATH)
                    new_ids.append(eid)
                print(f"  -> {entry['title'][:60]} | doi={entry['doi'] or '无'} | {entry['journal'][:30]}")
            except Exception as e:
                print(f"  ❌ 出错: {repr(e)}")
            time.sleep(1.0)

        if not args.dry_run:
            print(f"✅ 入库 {len(new_ids)} 篇。")
            # 只记录「周更」入库编号供本周精选；引文雪球（--source ref_snowball）不覆盖本记录
            if new_ids and args.source == config.SOURCE_WEEKLY:
                weekly.save_last_ingested(new_ids, args.source)
            finish(new_ids, reindex=not args.no_reindex, source=args.source,
                  snowball=not args.no_snowball)


if __name__ == "__main__":
    main()
