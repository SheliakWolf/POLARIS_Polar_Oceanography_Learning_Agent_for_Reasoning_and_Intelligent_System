"""段① 周更检索：Crossref 近 30 天拉取 + 全量存档 + 去重 + 关键词 + LLM 判定。

把旧脚本 db/journal/init_search.py 周更化：
- 期刊清单从 data/journals.csv 读（103 刊，原 journal_1.csv 拷入）。
- 日期窗口默认近 30 天（决策 14），--from/--to 可覆盖。
- key 从 keys.json 读（不再硬编码明文）。
- 每刊 Crossref 返回全量存档 data/archive/YYYYMMDD/{issn}.json（断点续跑依据）。
- 去重：catalog 已入库（DOI/标题）跳过；pushed_dois 已推过跳过。
- 预印本（type=posted-content 或 subtype=preprint）不列入下载清单。
- 关键词白名单 + DeepSeek 判定（prompt 继承 init_search；判定按期刊并发，上限 200）。
- 输出 need_to_download_YYYYMMDD.txt（按期刊分组）+ YYYYMMDD.log（兼容旧格式）。

用法：
  python scripts/weekly_search.py                 # 近 30 天，全量 103 刊
  python scripts/weekly_search.py --limit 3       # 试跑前 3 刊
  python scripts/weekly_search.py --from 2026-01-01 --to 2026-02-01
  python scripts/weekly_search.py --resume        # 跳过今日已有存档的刊
"""
import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import requests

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

API_BASE = "https://api.crossref.org"
MAILTO = config.crossref_mailto()
UA = f"lingze/1.0 (mailto:{MAILTO})"
DELAY = 1.2          # Crossref 限速（决策/坑 6）
TIMEOUT = 30
MAX_RETRIES = 3
ROWS_PER_PAGE = 1000

JOURNALS_CSV = config.DATA_DIR / "journals.csv"
ARCHIVE_DIR = config.ARCHIVE_DIR  # data/archive

# ---- 历史去重：从历史日志/下载清单提取已出现过的 DOI（旧 db/journal/ + 新 DSH/data/） ----
HISTORY_DIRS = [config.DATA_DIR, ROOT_DIR.parent / "db" / "journal"]
DOI_IN_TEXT_RE = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)

# ---- 关键词白名单（继承 init_search.py，全部小写） ----
KEYWORDS = {
    "ice", "ocean", "sea", "antarctic", "southern", "water", "shelf",
    "arctic", "antarctica", "variability", "climate", "circulation",
    "model", "global", "surface", "deep", "warming", "heat", "pacific",
    "current", "circumpolar", "data", "east", "observations", "seasonal",
    "atlantic", "coastal", "changes", "transport", "wave", "bay",
    "overturning", "temperature", "eddy", "wind", "indian", "amundsen",
    "bottom", "mixing", "response", "polynya", "dynamics", "marine",
    "south", "summer", "models", "oceanic", "formation", "impact", "melting"
}

# ---- 下载判定 prompt（继承 init_search.py） ----
JUDGE_SYSTEM_PROMPT = """你是一个专业的物理海洋学文献评审助手。
请根据以下标准判断一篇文献是否值得下载阅读：
1. 必须和物理海洋学相关。
2. 一切研究南北极及附近海域的物理海洋学文献全部入选。
3. 研究物理海洋学通用研究方法的文献视可拓展性入选。
4. 专门研究非南北极及附近海域的任何文献都不入选。
5. 专门研究物理海洋学以外领域的文献都不入选。

请输出一个 JSON 对象，格式为：
{"download": true/false, "reason": "简要理由"}
只输出 JSON，不要附带其他文字。"""


# --------------------------------------------------------------------------- #
# Crossref 封装
# --------------------------------------------------------------------------- #
def _get_json(url, params=None, retries=MAX_RETRIES):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params or {},
                             headers={"User-Agent": UA}, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            time.sleep(2 ** attempt * 2)  # 429/5xx 退避
        except requests.RequestException:
            time.sleep(2 ** attempt * 2)
    return None


def resolve_issn(issn: str, eissn: str):
    """确定有效 ISSN：优先 ISSN，元数据 404 则试 eISSN（对齐 check_api.py）。"""
    candidates = []
    if issn:
        candidates.append(issn)
    if eissn and eissn != issn:
        candidates.append(eissn)
    for c in candidates:
        data = _get_json(f"{API_BASE}/journals/{c}", {"mailto": MAILTO})
        if data and data.get("status") == "ok":
            return c
        time.sleep(DELAY)
    return None


def fetch_works(issn: str, from_date: str, to_date: str):
    """拉取某期刊 [from_date, to_date] 全部 works（cursor 深分页）。"""
    papers = []
    url = f"{API_BASE}/journals/{issn}/works"
    params = {
        "filter": f"from-pub-date:{from_date},until-pub-date:{to_date}",
        "rows": ROWS_PER_PAGE,
        "cursor": "*",
        "mailto": MAILTO,
    }
    while True:
        data = _get_json(url, params)
        if not data or data.get("status") != "ok":
            break
        message = data.get("message", {})
        items = message.get("items", [])
        if not items:
            break
        papers.extend(items)
        next_cursor = message.get("next-cursor")
        if not next_cursor:
            break
        params["cursor"] = next_cursor
        time.sleep(DELAY)
    return papers


# --------------------------------------------------------------------------- #
# 过滤与判定
# --------------------------------------------------------------------------- #
def is_preprint(item: dict) -> bool:
    """预印本判定：type=posted-content 或 subtype=preprint。"""
    return item.get("type") == "posted-content" or item.get("subtype") == "preprint"


def load_history_dois() -> set:
    """从历史日志（*.log）和下载清单（need_to_download_*.txt）提取已出现过的 DOI。

    这样上次检索判定过的文献（如 20260808.log）在本次 AI 初筛前就被排除，
    不重复送 LLM 判定、不重复进下载清单。
    """
    dois = set()
    for d in HISTORY_DIRS:
        if not d.exists():
            continue
        for f in list(d.glob("*.log")) + list(d.glob("need_to_download_*.txt")):
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for m in DOI_IN_TEXT_RE.finditer(text):
                dois.add(catalog.normalize_doi(m.group(0)))
    return dois


def title_contains_keyword(title: str) -> bool:
    if not title:
        return False
    low = title.lower()
    for kw in KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", low):
            return True
    return False


def clean_abstract(abstract: str) -> str:
    return re.sub(r"<[^>]+>", "", abstract or "").strip()


def judge_paper(client, title: str, abstract: str):
    """LLM 判定是否下载，返回 (download: bool, reason: str)。"""
    user_msg = f"标题：{title}\n"
    if abstract:
        user_msg += f"摘要：{abstract}\n"
    user_msg += "请判断该文献是否符合下载标准。"
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=weekly.SUMMARY_MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
                timeout=TIMEOUT,
            )
            raw = resp.choices[0].message.content
            result = json.loads(raw)
            download = bool(result.get("download", False))
            return download, str(result.get("reason", ""))
        except Exception as e:
            print(f"    ⚠️ 判定失败 (尝试 {attempt + 1}/2): {e}")
            if attempt == 0:
                time.sleep(2)
            else:
                return False, f"解析失败: {e}"
    return False, "未知错误"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_date", default=None)
    ap.add_argument("--to", dest="to_date", default=None)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个期刊（试跑）")
    ap.add_argument("--resume", action="store_true", help="跳过今日已有存档的期刊")
    ap.add_argument("--no-judge", action="store_true", help="跳过 LLM 判定，关键词命中即进清单（省 API 钱，快速验证检索链路）")
    args = ap.parse_args()

    today = datetime.now().date()
    to_date = args.to_date or today.strftime("%Y-%m-%d")
    from_date = args.from_date or (today - timedelta(days=30)).strftime("%Y-%m-%d")
    ymd = to_date.replace("-", "")

    with open(JOURNALS_CSV, "r", encoding="utf-8-sig") as f:
        journals = list(csv.DictReader(f))
    if args.limit:
        journals = journals[: args.limit]

    cat = catalog.Catalog.load(config.CATALOG_PATH)
    pushed = weekly.load_pushed_dois()
    history_dois = load_history_dois()
    client = weekly.get_deepseek_client() if not args.no_judge else None

    archive_day = ARCHIVE_DIR / ymd
    archive_day.mkdir(parents=True, exist_ok=True)
    log_path = config.DATA_DIR / f"{ymd}.log"
    out_path = config.DATA_DIR / f"need_to_download_{ymd}.txt"

    print("=" * 80)
    print("凌泽 · 周更检索")
    print(f"期刊 {len(journals)} 个 | 窗口 {from_date} ~ {to_date} | 存档 {archive_day}")
    print(f"历史去重 DOI {len(history_dois)} 个 | 已推 DOI {len(pushed)} 个 | catalog {len(cat.entries)} 条")
    print("=" * 80)

    total_analyzed = 0
    total_passed = 0
    passed = []  # [{journal, title, doi}]

    with open(log_path, "a", encoding="utf-8") as log_f:
        log_f.write(f"\n\n--- 查询日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")

    for idx, row in enumerate(journals, 1):
        title = (row.get("Journal title") or "").strip() or f"期刊{idx}"
        issn = (row.get("ISSN") or "").strip()
        eissn = (row.get("eISSN") or "").strip()

        archive_file = archive_day / f"{issn or eissn}.json"
        if args.resume and archive_file.exists():
            print(f"[{idx}/{len(journals)}] {title} 已有存档，跳过")
            continue

        print(f"[{idx}/{len(journals)}] {title}")
        use_issn = resolve_issn(issn, eissn)
        if not use_issn:
            print(f"  ⚠️ 无法确定有效 ISSN（ISSN={issn or '-'}, eISSN={eissn or '-'}），跳过")
            continue

        papers = fetch_works(use_issn, from_date, to_date)
        if not papers:
            print(f"  未获取到论文（可能窗口内无数据）")
            # 仍存档（空清单也算存档，供 resume 判断）
            archive_file.write_text(json.dumps({
                "issn": use_issn, "journal": title, "from": from_date, "to": to_date,
                "fetched_at": datetime.now().isoformat(), "items": [],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        print(f"  获取 {len(papers)} 篇，开始筛选…")

        # 存档全量（决策 14：API 返回全部存档，分析前去重）
        archive_file.write_text(json.dumps({
            "issn": use_issn, "journal": title, "from": from_date, "to": to_date,
            "fetched_at": datetime.now().isoformat(), "items": papers,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        # 阶段 A：筛选候选（去重 + 白名单 + 非预印本），不调 LLM
        candidates = []  # [{title, doi, abstract}]
        for paper in papers:
            pt = paper.get("title") or [""]
            ptitle = pt[0] if pt else ""
            if not ptitle:
                continue
            if is_preprint(paper):
                continue
            doi = catalog.normalize_doi(paper.get("DOI", ""))
            if doi and (cat.has_doi(doi) or doi in pushed or doi in history_dois):
                continue
            if not doi and cat.find_by_title(ptitle, min_ratio=0.85)[0]:
                continue
            if not title_contains_keyword(ptitle):
                continue
            abstract = clean_abstract(paper.get("abstract", ""))
            with open(log_path, "a", encoding="utf-8") as log_f:
                log_f.write(f"{title} | {ptitle} | {doi or '-'} | {today.strftime('%Y-%m-%d')}\n")
            candidates.append({"title": ptitle, "doi": doi, "abstract": abstract})

        if not candidates:
            print()
            continue

        # 阶段 B：并发判定（DeepSeek QPS 2500，200 并发安全；按期刊为单位的候选并发）
        n = len(candidates)
        verdicts = [None] * n
        if args.no_judge:
            verdicts = [(True, "关键词粗筛（未 LLM 判定）")] * n
        else:
            def _judge(c):
                return judge_paper(client, c["title"], c["abstract"])
            max_workers = min(n, 200)
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = {ex.submit(_judge, c): i for i, c in enumerate(candidates)}
                for fut in as_completed(futures):
                    i = futures[fut]
                    try:
                        download, reason = fut.result()
                    except Exception as exc:
                        download, reason = False, f"并发异常: {exc}"
                    verdicts[i] = (download, reason)

        # 阶段 C：汇总结果
        for i, c in enumerate(candidates):
            download, reason = verdicts[i]
            total_analyzed += 1
            if download:
                total_passed += 1
                passed.append({"journal": title, "title": c["title"], "doi": c["doi"]})
                if c["doi"] and not args.no_judge:
                    pushed.add(c["doi"])
                print(f"    ✅ {c['title'][:70]}")
            else:
                print(f"    ❌ {c['title'][:70]} | {reason[:40]}")

        print()

    # 保存已推 DOI（--no-judge 不写入，避免污染跨周去重记录）
    if not args.no_judge:
        weekly.save_pushed_dois(pushed)

    # 输出下载清单（--no-judge 仅打印统计，不写清单）
    if args.no_judge:
        print("\n[--no-judge] 关键词命中 %d 篇（未 LLM 判定，未写下载清单）。" % total_passed)
    elif passed:
        groups = {}
        for item in passed:
            groups.setdefault(item["journal"], []).append(item)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("# 有下载意义的文献 (按期刊分组)\n")
            f.write(f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 窗口: {from_date} ~ {to_date}\n")
            f.write(f"# 总数: {len(passed)}\n\n")
            for journal, items in groups.items():
                f.write(f"## {journal}\n")
                for item in items:
                    f.write(f"  - {item['title']}\n")
                    if item["doi"]:
                        f.write(f"https://doi.org/{item['doi']}\n")
                f.write("\n")
        print(f"\n✅ 有下载意义的文献 {len(passed)} 篇 -> {out_path}")
    else:
        print("\n⚠️ 未发现任何有下载意义的文献。")

    print(f"🏁 完成：判定 {total_analyzed} 篇，通过 {total_passed} 篇。")
    print(f"   日志 -> {log_path}")
    print(f"   存档 -> {archive_day}")


if __name__ == "__main__":
    main()
