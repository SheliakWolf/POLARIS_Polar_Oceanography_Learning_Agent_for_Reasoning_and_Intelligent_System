"""处理孤儿文献：生成总结(step3) + Crossref 校验元信息 + 入 catalog。

流程参考 add_new_step3-5：
- step3: 用 deepseek-v4-flash 跑「元信息JSON + 中文总结」prompt
- 元信息优先用 Crossref 校验（确定性更高），失败则用 step3 提取结果
- 写 data/database/{id}_summary.txt（JSON头 + 总结）
- 加 catalog 条目，回填 pdf/md/summary 路径与状态

用法: python scripts/process_orphans.py [--limit N]
"""
import os
import sys
import json
import time
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config
from catalog import Catalog, normalize_doi, parse_year, new_entry
from build_catalog import lookup_by_doi, lookup_by_title

ORPHAN_IDS = ["0470", "2598", "2624", "2625", "2626", "2627", "2628", "2629", "2630", "2631", "2632"]

PROMPT_TEMPLATE = """你是一位严谨的海洋学文献分析专家。请基于下面的论文全文（OCR 识别的 Markdown 文本）完成两项任务。

任务一：提取文献元信息。只输出一个严格的 JSON 对象，仅包含以下字段：
{"title": "论文标题", "authors": ["作者1", "作者2", "作者3"], "journal": "期刊名称", "year": 2020, "doi": "10.xxxx/xxxx"}
要求：title 不要翻译；authors 最多列出前三名；journal、year、doi 无法从文本确定时分别用空字符串或 null。

任务二：用中文撰写一篇 800-1200 字的学术总结，须包含：研究背景与科学问题的重要性；核心方法或创新点；主要发现；对相关领域的贡献或启示。忠实反映原文，避免主观评价。

输出格式：先输出任务一的 JSON 对象，然后单独一行输出 <总结开始>，再输出任务二的中文总结。不要用 markdown 代码块包裹 JSON，不要输出任何额外解释。

--- 论文全文（OCR 识别结果） ---
{md}
"""


def load_deepseek():
    keys = json.load(open(config.KEYS_PATH, encoding="utf-8"))
    ds = next((k for k in keys if k.get("name") == "DeepSeek"), None)
    if not ds:
        raise RuntimeError("keys.json 缺少 DeepSeek 条目")
    return ds["key"], ds.get("base_url") or "https://api.deepseek.com"


def extract_json(text):
    text = text.strip()
    bt = chr(96)  # 反引号
    if text.startswith(bt * 3):
        text = text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
    if text.endswith(bt * 3):
        text = text[:-3]
    text = text.strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    return None
    return None


def process_one(client, model, eid):
    md_path = config.DATABASE_DIR / (eid + "_md.txt")
    md = md_path.read_text(encoding="utf-8")
    prompt = PROMPT_TEMPLATE.replace("{md}", md[:200000])
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=5600,
    )
    raw = resp.choices[0].message.content
    parts = raw.split("<总结开始>", 1)
    draft = extract_json(parts[0]) or {}
    summary = parts[1].strip() if len(parts) > 1 else ""

    title = (draft.get("title") or "").strip()
    doi = normalize_doi(draft.get("doi", ""))
    authors = [str(a).strip() for a in (draft.get("authors") or []) if str(a).strip()]
    journal = (draft.get("journal") or "").strip()
    year = parse_year(draft.get("year"))

    rec = None
    if doi:
        rec = lookup_by_doi(doi)
    if rec is None and title:
        rec = lookup_by_title(title)
    if rec:
        if rec.get("title"):
            title = str(rec["title"][0]).strip()
        if rec.get("DOI"):
            doi = normalize_doi(rec["DOI"])
        if rec.get("container-title"):
            journal = str(rec["container-title"][0]).strip()
        if year is None:
            dp = (rec.get("issued") or {}).get("date-parts") or []
            if dp and dp[0]:
                year = parse_year(dp[0][0])
        if not authors and rec.get("author"):
            for a in rec["author"]:
                g = str(a.get("given", "")).strip()
                f = str(a.get("family", "")).strip()
                n = (g + " " + f).strip() if g else f
                if n:
                    authors.append(n)

    authors = authors[:3]
    authors_raw = ", ".join(authors)

    header = {
        "filename": eid + ".pdf",
        "author": authors_raw,
        "title": title,
        "journal": journal,
        "year": str(year) if year else "",
        "doi": doi,
        "ocr_quality_scores": {},
    }
    sm_path = config.DATABASE_DIR / (eid + "_summary.txt")
    sm_path.write_text(json.dumps(header, ensure_ascii=False, indent=2) + chr(10) * 2 + (summary or "[总结生成失败]"), encoding="utf-8")

    entry = new_entry(
        id=eid, filename=eid + ".pdf", title=title, doi=doi, journal=journal,
        year=year, authors=authors, authors_raw=authors_raw,
        ocr_quality={}, meta_origin=("crossref" if rec else "manual"),
        source="manual", status="summarized",
        pdf_path="pdf/" + eid + ".pdf",
        md_path="database/" + eid + "_md.txt",
        summary_path="database/" + eid + "_summary.txt",
    )
    return entry


def main():
    limit = 0
    if "--limit" in sys.argv:
        i = sys.argv.index("--limit")
        limit = int(sys.argv[i + 1]) if i + 1 < len(sys.argv) else 0
    key, base = load_deepseek()
    client = OpenAI(api_key=key, base_url=base)
    cat = Catalog.load(config.CATALOG_PATH)
    ids = ORPHAN_IDS[:limit] if limit else ORPHAN_IDS
    for i, eid in enumerate(ids, 1):
        print("[%d/%d] %s" % (i, len(ids), eid))
        try:
            entry = process_one(client, "deepseek-v4-flash", eid)
            cat.upsert(entry)
            print("  -> %s | doi=%s | journal=%s" % (entry["title"][:45], entry["doi"] or "无", entry["journal"] or "无"))
        except Exception as e:
            print("  出错:", repr(e))
        cat.save(config.CATALOG_PATH)
        time.sleep(1.0)
    print("done ->", config.CATALOG_PATH)


if __name__ == "__main__":
    main()
