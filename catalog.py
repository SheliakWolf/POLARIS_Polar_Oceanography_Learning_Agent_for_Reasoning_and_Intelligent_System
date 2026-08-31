"""catalog 主表：凌泽文献元信息的唯一真源。

设计要点：
- 老文献（<2400 号）继承 metadata_v3.json 中的既有信息（不可靠但唯一），
  标注 meta_origin="metadata_v3"。
- 新文献用 Crossref API 结果（entry_from_crossref），确定性更高，
  标注 meta_origin="crossref"。
- 提供标题/DOI 归一化与匹配，供 M3 入库时把 PDF 与下载清单对齐。
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# ---- 字段与默认值 ----
FIELD_DEFAULTS: Dict[str, Any] = {
    "id": None,               # 四位编号字符串 "0000"
    "filename": "",           # "0000.pdf"
    "title": "",
    "doi": "",                # 归一化后的 DOI（小写，裸格式）
    "journal": "",
    "year": None,             # int 或 None
    "authors": [],            # list[str]
    "authors_raw": "",        # 原始作者字符串
    "ocr_quality": None,      # dict 或 None（继承自 metadata_v3）
    "meta_origin": None,      # metadata_v3 | crossref | manual
    "source": None,           # legacy | weekly | manual | ref_snowball
    "status": "pending_download",
    "pdf_path": "",
    "md_path": "",
    "summary_path": "",
    "added_at": "",
}

DOI_RE = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)
YEAR_RE = re.compile(r"(1[89]\d{2}|20\d{2})")


def normalize_doi(raw: Any) -> str:
    """把脏 DOI 归一化成 小写裸格式，无法识别返回空串。"""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    low = s.lower()
    if "not provided" in low or "no doi" in low or low in ("none", "n/a", "null"):
        return ""
    m = DOI_RE.search(s)
    if not m:
        return ""
    d = m.group(0).rstrip(".,;:)]}>").rstrip(".,;:")
    return d.lower()


def normalize_title(raw: Any) -> str:
    """标题归一化：小写、去标点、折叠空白（保留中英文）。"""
    if raw is None:
        return ""
    s = str(raw).strip().lower()
    s = re.sub(r"[^\w\u4e00-\u9fff]+", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def parse_authors(raw: Any) -> List[str]:
    """把作者解析成列表。metadata_v3 是逗号分隔字符串，crossref 是 list。"""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(a).strip() for a in raw if str(a).strip()]
    s = str(raw).strip()
    if not s or s.lower() in ("not provided in text", "none", "n/a"):
        return []
    return [a.strip() for a in s.split(",") if a.strip()]


def parse_year(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    s = str(raw).strip()
    m = YEAR_RE.search(s)
    return int(m.group(1)) if m else None


def new_entry(**overrides: Any) -> Dict[str, Any]:
    e = dict(FIELD_DEFAULTS)
    e["authors"] = list(e["authors"])
    e.update(overrides)
    return e


def filename_to_id(filename: str) -> str:
    return filename[:-4] if filename.lower().endswith(".pdf") else filename


def entry_from_metadata_v3(item: Dict[str, Any]) -> Dict[str, Any]:
    """把 metadata_v3.json 中一项转换为 catalog 条目（继承老文献信息）。"""
    fn = str(item.get("filename", "")).strip()
    return new_entry(
        id=filename_to_id(fn) or None,
        filename=fn,
        title=str(item.get("title", "")).strip(),
        doi=normalize_doi(item.get("doi", "")),
        journal=str(item.get("journal", "")).strip(),
        year=parse_year(item.get("year")),
        authors=parse_authors(item.get("author", item.get("authors", ""))),
        authors_raw=str(item.get("author", "")).strip(),
        ocr_quality=item.get("ocr_quality_scores"),
        meta_origin="metadata_v3",
        source="legacy",
        status="metadata_only",
    )


def entry_from_crossref(record: Dict[str, Any],
                        source: str = "weekly",
                        eid: Optional[str] = None) -> Dict[str, Any]:
    """把 Crossref work 记录转换为 catalog 条目（新文献权威来源）。"""
    title = ""
    t = record.get("title") or []
    if t:
        title = str(t[0]).strip()
    journal = ""
    ct = record.get("container-title") or []
    if ct:
        journal = str(ct[0]).strip()
    year = None
    issued = record.get("issued") or {}
    dp = issued.get("date-parts") or []
    if dp and dp[0]:
        year = parse_year(dp[0][0])
    authors: List[str] = []
    for a in (record.get("author") or []):
        g = str(a.get("given", "")).strip()
        f = str(a.get("family", "")).strip()
        name = f"{g} {f}".strip() if g else f
        if name:
            authors.append(name)
    return new_entry(
        id=eid,
        filename=(f"{eid}.pdf" if eid else ""),
        title=title,
        doi=normalize_doi(record.get("DOI")),
        journal=journal,
        year=year,
        authors=authors,
        authors_raw=", ".join(authors),
        ocr_quality=None,
        meta_origin="crossref",
        source=source,
        status="pending_download",
    )


def best_title_match(title: str, candidates: Iterable[Dict[str, Any]],
                     min_ratio: float = 0.6):
    """在候选条目中找标题最相似的，返回 (entry, ratio) 或 (None, 0.0)。"""
    q = normalize_title(title)
    if not q:
        return None, 0.0
    best, best_r = None, 0.0
    for e in candidates:
        c = normalize_title(e.get("title", ""))
        if not c:
            continue
        if c == q:
            return e, 1.0
        r = SequenceMatcher(None, q, c).ratio()
        if r > best_r:
            best, best_r = e, r
    if best is not None and best_r >= min_ratio:
        return best, best_r
    return None, 0.0


class Catalog:
    """catalog 主表的读写与查询。底层是 dict 列表，兼容旧脚本习惯。"""

    def __init__(self, entries: Optional[List[Dict[str, Any]]] = None):
        self.entries: List[Dict[str, Any]] = list(entries or [])
        self._by_id: Dict[str, Dict[str, Any]] = {}
        self._by_doi: Dict[str, Dict[str, Any]] = {}
        self._reindex()

    def _reindex(self) -> None:
        self._by_id = {}
        self._by_doi = {}
        for e in self.entries:
            if e.get("id"):
                self._by_id[str(e["id"])] = e
            d = e.get("doi")
            if d:
                self._by_doi[d] = e

    # ---- 读写 ----
    @classmethod
    def load(cls, path) -> "Catalog":
        p = Path(path)
        if not p.exists():
            return cls()
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"catalog 文件格式错误（应为列表）: {p}")
        return cls(data)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)

    def to_list(self) -> List[Dict[str, Any]]:
        return sorted(self.entries, key=lambda e: (str(e.get("id") or "")))

    # ---- 查询 ----
    def get_by_id(self, eid) -> Optional[Dict[str, Any]]:
        return self._by_id.get(str(eid))

    def get_by_doi(self, doi) -> Optional[Dict[str, Any]]:
        return self._by_doi.get(normalize_doi(doi))

    def find_by_title(self, title, min_ratio: float = 0.6):
        return best_title_match(title, self.entries, min_ratio)

    def has_doi(self, doi) -> bool:
        return normalize_doi(doi) in self._by_doi

    def next_id(self) -> str:
        max_int = -1
        for e in self.entries:
            eid = str(e.get("id") or "")
            if eid.isdigit():
                max_int = max(max_int, int(eid))
        return f"{max_int + 1:04d}"

    # ---- 写 ----
    def upsert(self, entry: Dict[str, Any]) -> None:
        eid = entry.get("id")
        if eid and str(eid) in self._by_id:
            old = self._by_id[str(eid)]
            for k, v in entry.items():
                old[k] = v
        else:
            self.entries.append(dict(entry))
        self._reindex()


def migrate_metadata_v3(meta_path, data_dir=None) -> List[Dict[str, Any]]:
    """把 metadata_v3.json 全量迁移为 catalog 条目列表。

    data_dir: 若给定，扫描 NNNN_md.txt / NNNN_summary.txt 补路径与状态。
    """
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = [entry_from_metadata_v3(item) for item in data if isinstance(item, dict)]
    if data_dir is not None:
        attach_paths_and_status(entries, data_dir)
    return entries


def attach_paths_and_status(entries, data_dir) -> None:
    """扫描 data_dir 下 NNNN_md.txt / NNNN_summary.txt，回填路径与状态。"""
    db = Path(data_dir)
    for e in entries:
        eid = e.get("id")
        if not eid:
            continue
        md = db / f"{eid}_md.txt"
        sm = db / f"{eid}_summary.txt"
        e["md_path"] = str(md) if md.exists() else ""
        e["summary_path"] = str(sm) if sm.exists() else ""
        if sm.exists():
            e["status"] = "summarized"
        elif md.exists():
            e["status"] = "ingested"
