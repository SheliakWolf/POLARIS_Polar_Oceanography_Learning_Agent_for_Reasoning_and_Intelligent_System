# -*- coding: utf-8 -*-
"""
凌泽 Agent 接口（FastAPI 原型）
================================
把凌泽的领域知识能力暴露成 HTTP JSON，供 coding agent（DSH / Codex 等）调用。

端点：
  GET   /health                       服务状态 + 库规模
  POST  /tools/lookup_term            术语词典查找（中英）
  POST  /tools/filter_literature      检索 + 相关性过滤（0-10 篇 + nearby 兜底 + empty 信号）
  GET   /tools/paper/{id}             某篇 md 全文（确认技术细节用）
  GET   /tools/paper/{id}/summary     某篇 summary 正文
  POST  /tools/ask                    完整 RAG 问答（兜底，仅当需要自然语言综合时用）

启动（本机）：
  python agent_api.py --port 8732
  或：POLARIS_API_PORT=8732 python agent_api.py
  交互式文档：http://127.0.0.1:8732/docs

设计要点（见 docs/HANDOFF.md 与「Agent 接口」讨论）：
  * filter_literature 只做「检索 + 相关性判断」，不写自然语言总结；
  * 返回 structured JSON（id/title/authors/year/journal/doi/reason/summary）；
  * 过滤为空时返回 empty=true + nearby 兜底候选，让 Agent 知道「库里没有/问题太窄」；
  * 全文 md 按需拉取，符合「summary 建库、md 按需回填」的既有决策；
  * 固定走 POLARIS_Default 身份的 deepseek/dashscope key（可用环境变量 POLARIS_API_IDENTITY 覆盖）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import rag
import catalog
import config
import identity

NL = chr(10)               # 换行（避免源文件转义，见 HANDOFF 坑 3）
FENCE = chr(96) * 3        # 代码围栏反引号

app = FastAPI(
    title="凌泽 Agent API",
    description="面向 coding agent 的极地物理海洋学领域知识接口",
    version="0.1.0",
)

# 身份：默认走 POLARIS_Default 的 deepseek/dashscope key（可用环境变量 POLARIS_API_IDENTITY 覆盖）。
IDENTITY = os.environ.get("POLARIS_API_IDENTITY", identity.DEFAULT_IDENTITY)

# --------------------------------------------------------------------------- #
# 惰性单例：索引 / 记录 / catalog / 术语表
# --------------------------------------------------------------------------- #
_index = None
_records = None
_cat = None
_terms = None


def _get_index():
    global _index, _records
    if _index is None:
        _index, _records = rag.load_index()
    return _index, _records


def _get_catalog():
    global _cat
    if _cat is None:
        _cat = catalog.Catalog.load(config.CATALOG_PATH)
    return _cat


def _load_terms():
    global _terms
    if _terms is None:
        with open(config.TERMS_PATH, "r", encoding="utf-8") as f:
            _terms = json.load(f)
    return _terms


# --------------------------------------------------------------------------- #
# 请求模型
# --------------------------------------------------------------------------- #
class TermQuery(BaseModel):
    query: str
    limit: int = Field(10, ge=1, le=50)


class FilterQuery(BaseModel):
    query: str
    max_n: int = Field(10, ge=0, le=20)
    rerank_count: int = Field(40, ge=5, le=100)
    nearby_count: int = Field(5, ge=0, le=20)


class AskQuery(BaseModel):
    query: str
    rerank_count: int = Field(8, ge=1, le=40)


# --------------------------------------------------------------------------- #
# 工具实现
# --------------------------------------------------------------------------- #
def search_terms(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """术语词典查找。中文命中 Chinese_Name/Definition，英文按逗号拆别名、转小写子串。
    名称命中优先于定义命中（同 HANDOFF §18.1）。"""
    q = query.strip()
    if not q:
        return []
    ql = q.lower()
    name_hits: List[Dict[str, Any]] = []
    def_hits: List[Dict[str, Any]] = []
    for t in _load_terms():
        zh = (t.get("Chinese_Name") or "").strip()
        en = (t.get("English_Name") or "").strip()
        df = (t.get("Definition") or "").strip()
        aliases = [a.strip().lower() for a in en.split(",") if a.strip()]
        item = {"id": t.get("id"), "chinese": zh, "english": en, "definition": df}
        if q in zh or any(ql in a for a in aliases):
            name_hits.append(item)
        elif q in df:
            def_hits.append(item)
    return (name_hits + def_hits)[:limit]


def _paper_item(rec: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    authors = rec.get("authors") or []
    body = rag.load_summary_body(rec["id"]) or rec.get("summary_text", "")
    item: Dict[str, Any] = {
        "id": rec["id"],
        "title": rec.get("title", ""),
        "authors": authors,
        "first_author": authors[0] if authors else "",
        "year": rec.get("year"),
        "journal": rec.get("journal", ""),
        "doi": rec.get("doi", ""),
        "summary": body,
    }
    if reason:
        item["reason"] = reason
    return item


def _extract_array(text: str) -> Optional[List[Any]]:
    t = text.strip()
    if t.startswith(FENCE):
        parts = t.split(NL, 1)
        t = parts[1] if len(parts) > 1 else t[len(FENCE):]
        if t.rstrip().endswith(FENCE):
            t = t.rstrip()[:-len(FENCE)]
    i = t.find("[")
    j = t.rfind("]")
    if i == -1 or j == -1 or j < i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except Exception:
        return None


def _rank_relevant(query: str, candidates: List[Dict[str, Any]], max_n: int) -> List[Dict[str, str]]:
    """云模型只从候选里挑「真正相关 0-10 篇」，返回 id + 一句话理由，不写总结。"""
    if not candidates:
        return []
    pool = (NL + NL).join(
        "[候选 %d] 编号 %s%s%s" % (i, c["record"]["id"], NL, c["record"]["summary_text"])
        for i, c in enumerate(candidates, 1)
    )
    prompt = """你是文献检索助手。下面给出「研究者的问题」和一批「候选文献」。请从中挑出与问题【真正直接相关】的 0 到 10 篇。

硬性要求：
1. 只输出一个 JSON 数组，每个元素形如 {"id":"NNNN","reason":"一句话说明为何相关"}。
2. 若候选里没有足够相关的，输出空数组 []。
3. 禁止输出 JSON 以外的任何文字；禁止总结问题；禁止对候选做综述分析。
4. id 必须从候选编号中取值，严禁编造不存在的编号。

===== 研究者的问题 =====
""" + query + """

===== 候选文献 =====
""" + pool

    client, model = rag.get_answer_client(None, user=IDENTITY)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    raw = resp.choices[0].message.content or ""
    arr = _extract_array(raw)
    idset = {c["record"]["id"] for c in candidates}
    valid: List[Dict[str, str]] = []
    seen = set()
    for item in (arr or []):
        if isinstance(item, dict):
            pid = str(item.get("id", ""))
            if pid in idset and pid not in seen:
                seen.add(pid)
                valid.append({"id": pid, "reason": str(item.get("reason", ""))})
                if len(valid) >= max_n:
                    break
    return valid


# --------------------------------------------------------------------------- #
# 端点
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> Dict[str, Any]:
    index, records = _get_index()
    return {
        "status": "ok",
        "name": "凌泽 POLARIS agent API",
        "catalog": len(_get_catalog().to_list()),
        "index_vectors": index.ntotal,
        "records": len(records),
        "terms": len(_load_terms()),
        "identity": IDENTITY,
        "identity_display": identity.display_name(IDENTITY),
    }


@app.post("/tools/lookup_term")
def lookup_term(body: TermQuery) -> Dict[str, Any]:
    hits = search_terms(body.query, body.limit)
    return {"query": body.query, "count": len(hits), "terms": hits}


@app.post("/tools/filter_literature")
def filter_literature(body: FilterQuery) -> Dict[str, Any]:
    index, records = _get_index()
    cands = rag.search(
        body.query,
        top_k=200,
        rerank_count=body.rerank_count,
        context_count=body.rerank_count,
        index=index,
        records=records,
        user=IDENTITY,
    )
    rec_map = {c["record"]["id"]: c["record"] for c in cands}
    matched = _rank_relevant(body.query, cands, body.max_n)
    matched_out = [_paper_item(rec_map[m["id"]], m["reason"]) for m in matched]
    matched_ids = {m["id"] for m in matched}
    nearby = [c for c in cands if c["record"]["id"] not in matched_ids][:body.nearby_count]
    nearby_out = [_paper_item(c["record"]) for c in nearby]
    return {
        "query": body.query,
        "empty": len(matched_out) == 0,
        "matched": matched_out,
        "nearby": nearby_out,
        "total_candidates": len(cands),
    }


def _meta_of(paper_id: str) -> Dict[str, Any]:
    e = _get_catalog().get_by_id(paper_id)
    return {
        "id": paper_id,
        "title": (e or {}).get("title", ""),
        "authors": (e or {}).get("authors", []),
        "year": (e or {}).get("year"),
        "journal": (e or {}).get("journal", ""),
        "doi": (e or {}).get("doi", ""),
    }


@app.get("/tools/paper/{paper_id}")
def get_paper_md(paper_id: str) -> Dict[str, Any]:
    md = rag.load_md_full_text(paper_id)
    if not md:
        raise HTTPException(status_code=404, detail="论文 %s 无 md 正文" % paper_id)
    out = _meta_of(paper_id)
    out["md"] = md
    return out


@app.get("/tools/paper/{paper_id}/summary")
def get_paper_summary(paper_id: str) -> Dict[str, Any]:
    body = rag.load_summary_body(paper_id)
    if not body:
        raise HTTPException(status_code=404, detail="论文 %s 无 summary" % paper_id)
    out = _meta_of(paper_id)
    out["summary"] = body
    return out


@app.post("/tools/ask")
def ask(body: AskQuery) -> Dict[str, Any]:
    index, records = _get_index()
    srcs = rag.search(
        body.query,
        top_k=200,
        rerank_count=body.rerank_count,
        context_count=body.rerank_count,
        index=index,
        records=records,
        user=IDENTITY,
    )
    msgs = rag.build_messages(body.query, srcs)
    buf: List[str] = []
    for tok in rag.answer_stream(msgs, model=None, user=IDENTITY):
        buf.append(tok)
    return {"query": body.query, "answer": "".join(buf), "sources": [s["record"]["id"] for s in srcs]}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("POLARIS_API_HOST", "127.0.0.1")
    port = int(os.environ.get("POLARIS_API_PORT", "8732"))
    uvicorn.run(app, host=host, port=port, log_level="info")
