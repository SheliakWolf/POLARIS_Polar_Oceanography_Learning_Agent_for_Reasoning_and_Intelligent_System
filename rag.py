"""凌泽 RAG 核心模块（路线 A：直连 dashscope + faiss + openai，不依赖 llama-index）。

M1「问文献」检索链：
  1. 嵌入   DashScope text-embedding-v4（document 型批量嵌入 / query 型查询）
  2. 检索   FAISS IndexFlatL2（向量已归一化，L2 距离可换算余弦相似度）
  3. 重排   DashScope qwen3-rerank
  4. 回填   读取 data/database/NNNN_md.txt 全文（供 UI 展示与人工核对）
  5. 回答   DeepSeek deepseek-v4-flash，带 [NNNN.pdf] 引用

知识库由 *_summary.txt 构建（小巧、不超限）；全文 md 只在查询时按需读取。
依赖：faiss-cpu、dashscope、openai。所有 key 从 keys.json 读取。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
import catalog  # noqa: E402
import identity  # noqa: E402

EMBED_MODEL = "text-embedding-v4"
RERANK_MODEL = "qwen3-rerank"
ANSWER_MODEL = "deepseek-v4-flash"
VL_MODEL = "deepseek-v4-flash-vision-exp"  # DeepSeek 官方视觉模型（图注）

# 非对话模型（不计入模型选择下拉）
NON_CHAT_MODELS = {"text-embedding-v4", "qwen3-rerank", "fun-asr-realtime", "deepseek-v4-flash-vision-exp"}

DEFAULT_TOP_K = 200          # 初检索数量（固定）
DEFAULT_RERANK_COUNT = 60    # 参与重排的文献数量
DEFAULT_CONTEXT_COUNT = 25   # 送到模型的 summary 数量
DEFAULT_MAX_TOKENS = 65536   # 最大回复长度


# --------------------------------------------------------------------------- #
# keys
# --------------------------------------------------------------------------- #
def load_keys() -> Dict[str, Dict[str, Any]]:
    with open(config.KEYS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {e["name"]: e for e in data}


_KEYS = load_keys()


def dashscope_api_key(user=None) -> str:
    if user:
        k = identity.resolve_key(user, "dashscope")
        if k:
            return k
    return _KEYS["DashScope"]["key"]


def build_model_registry() -> Dict[str, Dict[str, str]]:
    """从 keys.json 构建 {模型名: {name, base_url, api_key}}，排除非对话模型。"""
    reg: Dict[str, Dict[str, str]] = {}
    for e in _KEYS.values():
        models = e.get("avi_models")
        if not models:
            continue
        for m in models:
            if m in NON_CHAT_MODELS:
                continue
            reg[m] = {"name": e["name"], "base_url": e["base_url"], "api_key": e["key"]}
    return reg


MODEL_REGISTRY = build_model_registry()


def get_answer_models() -> List[str]:
    """返回可用对话模型列表（国内→国外分组顺序）。"""
    order = [
        "deepseek-v4-flash",
        "deepseek-v4-pro", "kimi/kimi-k3", "qwen3.7-plus", "qwen3.7-max", "glm-5.2",
        "qwen-plus",
        "gpt-5.6-sol", "gpt-5.6-terra", "claude-fable-5", "claude-sonnet-5",
        "claude-opus-4-8", "grok-4-5", "gemini-3.6-flash",
    ]
    return [m for m in order if m in MODEL_REGISTRY] + \
           [m for m in MODEL_REGISTRY if m not in order]


def is_lingya_model(model: str) -> bool:
    info = MODEL_REGISTRY.get(model)
    return bool(info and info["name"] == "Lingya")


def get_answer_client(model: Optional[str] = None, user=None):
    """返回 (OpenAI client, model)。user 为身份 id，命中则该模型的密钥改用该身份。"""
    from openai import OpenAI
    model = model or ANSWER_MODEL
    info = MODEL_REGISTRY.get(model)
    if info is None:
        raise ValueError("未知模型: " + str(model))
    api_key = info["api_key"]
    if user:
        if info["name"] == "DeepSeek":
            k = identity.resolve_key(user, "deepseek")
            if k:
                api_key = k
        elif info["name"] == "DashScope":
            k = identity.resolve_key(user, "dashscope")
            if k:
                api_key = k
    return OpenAI(api_key=api_key, base_url=info["base_url"]), model


def get_vision_client(model: Optional[str] = None, user=None):
    """返回 (OpenAI client, model)，用于视觉模型（图注）。

    视觉模型被 NON_CHAT_MODELS 排除在对话注册表之外，故按 keys.json 的
    avi_models 反向查找所属条目，走对应 base_url（当前为 DeepSeek 官方）。
    """
    from openai import OpenAI
    model = model or VL_MODEL
    if user:
        k = identity.resolve_key(user, "deepseek")
        if k:
            return OpenAI(api_key=k, base_url="https://api.deepseek.com"), model
    for e in _KEYS.values():
        if model in (e.get("avi_models") or []):
            return OpenAI(api_key=e["key"], base_url=e["base_url"]), model
    raise ValueError("未知视觉模型: " + str(model))


# --------------------------------------------------------------------------- #
# 文本工具
# --------------------------------------------------------------------------- #
def extract_first_json_obj(text: str) -> Optional[str]:
    """从文本开头提取第一个完整 JSON 对象（支持嵌套）。"""
    text = text.strip()
    if not text.startswith("{"):
        return None
    stack = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
        elif ch == "\\":
            escape = True
        elif ch == '"':
            in_string = not in_string
        elif not in_string:
            if ch == "{":
                stack += 1
            elif ch == "}":
                stack -= 1
                if stack == 0:
                    return text[: i + 1]
    return None


def split_json_header_and_body(content: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """把「JSON 头 + 正文」拆成 (header, body)；无头时 header 为 None。"""
    js = extract_first_json_obj(content)
    if not js:
        return None, content.strip()
    try:
        header = json.loads(js)
    except json.JSONDecodeError:
        return None, content.strip()
    return header, content[len(js):].strip()


# --------------------------------------------------------------------------- #
# 嵌入
# --------------------------------------------------------------------------- #
def embed_texts(texts, text_type: str = "document", api_key: Optional[str] = None):
    """批量嵌入，返回与输入等长的向量列表（失败项为 None）。"""
    import dashscope
    api_key = api_key or dashscope_api_key()
    texts = list(texts)
    resp = dashscope.TextEmbedding.call(
        model=EMBED_MODEL, input=texts, api_key=api_key, text_type=text_type
    )
    if getattr(resp, "status_code", None) != 200:
        raise RuntimeError(
            "embedding 失败: code=%s message=%s"
            % (getattr(resp, "code", None), getattr(resp, "message", None))
        )
    out = [None] * len(texts)
    for emb in resp.output["embeddings"]:
        out[emb["text_index"]] = emb["embedding"]
    return out


def embed_query(query: str, user=None) -> List[float]:
    v = embed_texts([query], text_type="query", api_key=dashscope_api_key(user))[0]
    if v is None:
        raise RuntimeError("查询嵌入失败")
    return v


# --------------------------------------------------------------------------- #
# 记录构建
# --------------------------------------------------------------------------- #
def build_records(cat) -> Tuple[List[Dict[str, Any]], List[str]]:
    """扫描 *_summary.txt，结合 catalog 生成 records（不含 embedding）。"""
    records: List[Dict[str, Any]] = []
    missing: List[str] = []
    for p in sorted(config.DATABASE_DIR.glob("*_summary.txt")):
        eid = p.name[: -len("_summary.txt")]
        entry = cat.get_by_id(eid)
        if entry is None:
            missing.append(eid)
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        header, body = split_json_header_and_body(content)
        title = entry.get("title") or (header or {}).get("title") or ""
        year = entry.get("year")
        authors = entry.get("authors") or []
        journal = entry.get("journal") or ""
        doi = entry.get("doi") or ""
        node_text = "标题：" + str(title) + "\n"
        if authors:
            node_text += "作者：" + ", ".join(str(a) for a in authors) + "\n"
        if journal:
            node_text += "期刊：" + str(journal)
            if year:
                node_text += "（" + str(year) + "）"
            node_text += "\n"
        node_text += "\n" + body
        records.append({
            "id": eid,
            "filename": eid + ".pdf",
            "title": title,
            "year": year,
            "doi": doi,
            "journal": journal,
            "authors": authors,
            "summary_text": node_text,
        })
    return records, missing


# --------------------------------------------------------------------------- #
# 建库 / 持久化
# --------------------------------------------------------------------------- #
def _embed_batch(batch_texts, api_key):
    """整批嵌入，失败则逐条兜底。"""
    try:
        return embed_texts(batch_texts, text_type="document", api_key=api_key)
    except Exception:
        out = []
        for t in batch_texts:
            try:
                out.append(embed_texts([t], text_type="document", api_key=api_key)[0])
            except Exception:
                out.append(None)
        return out


def build_index(batch_size: int = 10, limit: Optional[int] = None, verbose: bool = True):
    """用 *_summary.txt 建 FAISS 索引，持久化到 data/index/。"""
    import faiss
    import numpy as np
    cat = catalog.Catalog.load(config.CATALOG_PATH)
    records, missing = build_records(cat)
    if limit:
        records = records[:limit]
    api_key = dashscope_api_key()
    vecs = []
    good = []
    failed = []
    total = len(records)
    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]
        got = _embed_batch([r["summary_text"] for r in batch], api_key)
        for r, emb in zip(batch, got):
            if emb is not None:
                vecs.append(emb)
                good.append(r)
            else:
                failed.append(r["id"])
        if verbose:
            print("嵌入进度 %d/%d" % (min(i + batch_size, total), total), flush=True)
        time.sleep(0.05)
    if not vecs:
        raise RuntimeError("没有任何文档成功嵌入，请检查 DashScope key / 网络")
    dim = len(vecs[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.asarray(vecs, dtype="float32"))
    persist_index(index, good)
    if verbose:
        print("完成：成功 %d 篇，失败 %d 篇，catalog 缺失 %d 篇" % (len(good), len(failed), len(missing)))
        if failed:
            print("失败 id 示例:", failed[:20])
        if missing:
            print("catalog 缺失 id 示例:", missing[:20])
    return index, good


def persist_index(index, records, index_dir=None) -> None:
    """持久化。用 serialize/deserialize 而非 write_index/read_index，
    以避开 faiss C++ fopen 在 Windows 中文路径上的编码问题。"""
    import faiss
    import numpy as np
    d = Path(index_dir) if index_dir else config.INDEX_DIR
    d.mkdir(parents=True, exist_ok=True)
    data = faiss.serialize_index(index)
    if hasattr(data, "tobytes"):
        data = data.tobytes()
    with open(d / "faiss.index", "wb") as f:
        f.write(data)
    with open(d / "records.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)


_INDEX_CACHE: Dict[str, Any] = {}
_INDEX_LOCK = threading.Lock()


def load_index(index_dir=None, refresh=False):
    """加载 FAISS 索引 + records，进程级缓存（按文件 mtime/大小失效）。

    索引 14MB + records.json 16MB，反序列化后常驻约 100MB（服务器实测
    RSS 11MB -> 112MB）。旧实现每次调用都重新加载一份：会议插话每触发一次
    就多占 100MB，2C/1.7G 的服务器几次就打到 swap。这里改为进程内共享，
    索引文件变了（重建索引后）自动重载。FAISS 的 search 是只读线程安全的。
    """
    import faiss
    import numpy as np
    d = Path(index_dir) if index_dir else config.INDEX_DIR
    fi, ri = d / "faiss.index", d / "records.json"
    key = str(d)
    try:
        sf, sr = fi.stat(), ri.stat()
        stamp = (sf.st_mtime_ns, sf.st_size, sr.st_mtime_ns, sr.st_size)
    except OSError:
        stamp = None
    with _INDEX_LOCK:
        hit = _INDEX_CACHE.get(key)
        if hit and not refresh and stamp is not None and hit[0] == stamp:
            return hit[1], hit[2]
        with open(fi, "rb") as f:
            raw = f.read()
        index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8))
        with open(ri, "r", encoding="utf-8") as f:
            records = json.load(f)
        _INDEX_CACHE[key] = (stamp, index, records)
    return index, records


def records_id_map(records):
    """返回 {id: record}，供按文献 id 重建检索结果。"""
    return {r["id"]: r for r in records}


def sources_to_ids(sources):
    """把检索结果序列化为 {id, relevance_score}（只存 id，不存内容）。"""
    return [
        {"id": s["record"]["id"], "relevance_score": s.get("relevance_score")}
        for s in sources
    ]


def ids_to_sources(id_list, id_map):
    """按 id 从索引 records 重建检索结果；id 已不存在则跳过。"""
    sources = []
    for item in id_list:
        rec = id_map.get(item.get("id"))
        if rec is not None:
            sources.append({"record": rec, "relevance_score": item.get("relevance_score")})
    return sources


# --------------------------------------------------------------------------- #
# 检索 + 重排
# --------------------------------------------------------------------------- #
def retrieve(question, top_k=DEFAULT_TOP_K, index=None, records=None, user=None):
    import numpy as np
    if index is None or records is None:
        index, records = load_index()
    if index.ntotal == 0 or not records:
        return []
    qv = np.asarray([embed_query(question, user=user)], dtype="float32")
    k = min(top_k, index.ntotal)
    distances, indices = index.search(qv, k)
    results = []
    for dist, idx in zip(distances[0].tolist(), indices[0].tolist()):
        if idx < 0 or idx >= len(records):
            continue
        sim = 1.0 - (float(dist) * float(dist)) / 2.0
        results.append({"record": records[idx], "similarity": sim})
    return results


def rerank(question, candidates, top_n=DEFAULT_RERANK_COUNT, user=None):
    import dashscope
    if not candidates:
        return []
    docs = [c["record"]["summary_text"] for c in candidates]
    resp = dashscope.TextReRank.call(
        model=RERANK_MODEL, query=question, documents=docs,
        top_n=top_n, return_documents=False, api_key=dashscope_api_key(user),
    )
    if getattr(resp, "status_code", None) != 200:
        raise RuntimeError(
            "rerank 失败: code=%s message=%s"
            % (getattr(resp, "code", None), getattr(resp, "message", None))
        )
    out = []
    for r in resp.output.results:
        if 0 <= r.index < len(candidates):
            out.append({
                "record": candidates[r.index]["record"],
                "relevance_score": float(r.relevance_score),
            })
    return out


def search(question, top_k=DEFAULT_TOP_K, rerank_count=DEFAULT_RERANK_COUNT,
           context_count=DEFAULT_CONTEXT_COUNT, index=None, records=None, user=None):
    """检索（固定 top_k）→ 取前 rerank_count 篇重排 → 返回前 context_count 篇 summary。"""
    candidates = retrieve(question, top_k=top_k, index=index, records=records, user=user)
    to_rerank = candidates[:rerank_count]
    try:
        reranked = rerank(question, to_rerank, top_n=rerank_count, user=user)
    except Exception as e:
        print("rerank 失败，回退到向量相似度排序:", e, flush=True)
        reranked = [{"record": c["record"], "relevance_score": None} for c in to_rerank]
    return reranked[:context_count]


# --------------------------------------------------------------------------- #
# 全文回填 + 回答
# --------------------------------------------------------------------------- #
def load_md_full_text(eid) -> str:
    p = config.DATABASE_DIR / (str(eid) + "_md.txt")
    if not p.exists():
        return ""
    content = p.read_text(encoding="utf-8", errors="ignore")
    _, body = split_json_header_and_body(content)
    return body.strip()


def load_summary_body(eid) -> str:
    """读取 summary 正文（去 JSON 头），供展示用。"""
    p = config.DATABASE_DIR / (str(eid) + "_summary.txt")
    if not p.exists():
        return ""
    content = p.read_text(encoding="utf-8", errors="ignore")
    _, body = split_json_header_and_body(content)
    return body.strip()


# --------------------------------------------------------------------------- #
# 术语表（name.json + term_stats_per_doc.json）：英文术语 → 中文，注入回答上下文
# term_stats_per_doc.json 是旧版废案里预计算的「文档 → 术语 id → 频次」映射，
# 查表 O(1)；无统计的文档回退正则匹配 md 全文。
# --------------------------------------------------------------------------- #
_term_id_names = None
_term_stats = None
_terms = None
_term_map = None
_term_pattern = None


def load_term_id_names():
    """从 name.json 构建 {term_id: {english, chinese}}。"""
    global _term_id_names
    if _term_id_names is None:
        with open(config.TERMS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        _term_id_names = {}
        for t in data:
            tid = str(t.get("id") or "").strip()
            en = (t.get("English_Name") or "").strip()
            zh = (t.get("Chinese_Name") or "").strip()
            if tid and en and zh:
                _term_id_names[tid] = {"english": en, "chinese": zh}
    return _term_id_names


def load_term_stats():
    """加载预计算的 文档→术语频次。返回 {doc_key(NNNN_md.txt): {term_id: freq}}。"""
    global _term_stats
    if _term_stats is None:
        p = config.TERMS_DIR / "term_stats_per_doc.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            docs = data.get("documents", {})
            _term_stats = {
                k: (v.get("term_frequencies", {}) if isinstance(v, dict) else {})
                for k, v in docs.items()
            }
        else:
            _term_stats = {}
    return _term_stats


def _load_regex_terms():
    global _terms, _term_map
    if _terms is None:
        _terms = []
        for info in load_term_id_names().values():
            for en in str(info["english"]).split(","):
                en = en.strip().lower()
                if len(en) >= 2:
                    _terms.append({"english": en, "chinese": info["chinese"]})
        _terms.sort(key=lambda t: -len(t["english"]))
        _term_map = {t["english"].lower(): t["chinese"] for t in _terms}
    return _terms


def _get_regex_pattern():
    global _term_pattern
    if _term_pattern is None:
        import re
        terms = _load_regex_terms()
        _term_pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(t["english"]) for t in terms) + r")\b",
            re.IGNORECASE,
        )
    return _term_pattern


def find_terms_in_doc(eid):
    """返回某文献（四位编号）出现的术语 [{english, chinese}]，按频次降序。

    优先用预计算统计（O(1)）；无统计的文档回退正则匹配 md 全文。
    """
    id_names = load_term_id_names()
    stats = load_term_stats()
    doc_key = str(eid) + "_md.txt"
    freqs = stats.get(doc_key)
    if freqs:
        items = []
        for tid, cnt in freqs.items():
            info = id_names.get(tid)
            if info:
                items.append((cnt, info["english"], info["chinese"]))
        items.sort(key=lambda x: -x[0])
        return [{"english": e, "chinese": c} for _, e, c in items]

    text = load_md_full_text(eid)
    if not text:
        return []
    pat = _get_regex_pattern()
    _load_regex_terms()
    seen = set()
    out = []
    for m in pat.finditer(text):
        key = m.group(0).lower()
        if key in seen:
            continue
        zh = _term_map.get(key)
        if zh:
            seen.add(key)
            out.append({"english": m.group(0), "chinese": zh})
    return out


def build_term_glossary(sources, max_terms=60):
    """扫描各来源 md 全文，聚合出现术语的中英文对照，返回格式化文本块（可空串）。"""
    collected = {}
    for s in sources:
        rec = s["record"]
        for t in find_terms_in_doc(rec["id"]):
            collected.setdefault(t["english"].lower(), t)
            if len(collected) >= max_terms:
                break
        if len(collected) >= max_terms:
            break
    if not collected:
        return ""
    items = list(collected.values())[:max_terms]
    lines = ["===== 术语对照（中英文，供统一术语用） ====="]
    for t in items:
        lines.append("%s → %s" % (t["english"], t["chinese"]))
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "你是「凌泽」，面向极地物理海洋学的科研智能体，为中国海洋大学极地海洋过程与全球海洋变化重点实验室服务。"
    "你会根据提供的文献资料回答研究人员的问题，要求："
    "1. 只依据提供的文献资料回答，不要编造资料中不存在的内容；若资料不足以回答，请明确说明。"
    "2. 在引用某篇文献处，必须标注该文献的四位数字编号、第一作者和年份，"
    "格式为 [NNNN.pdf]（第一作者姓氏, 年份），例如 [0470.pdf]（Bintanja, 2013）。"
    "3. 回答使用中文，条理清晰、重点突出，并说明所依据的文献。"
)


def format_sources_blocks(sources):
    """把检索到的文献格式化为【文献 i】块列表（复用 summary 库），供问答/会议插话共用。"""
    blocks = []
    for i, s in enumerate(sources, 1):
        rec = s["record"]
        year = rec.get("year") or "未知年份"
        authors = rec.get("authors") or []
        first_author = authors[0] if authors else "（作者不详）"
        blocks.append(
            "【文献 %d】编号 %s · 第一作者 %s · 《%s》（%s）\n%s"
            % (i, rec["filename"], first_author, rec["title"], year, rec["summary_text"])
        )
    return blocks


def build_messages(question, sources, history=None, history_round=16,
                   extra_full_texts=None):
    """构建带上下文与历史的 messages。extra_full_texts 为要追加全文的 record 列表。"""
    context = "\n\n".join(format_sources_blocks(sources))

    if extra_full_texts:
        ft_blocks = []
        for rec in extra_full_texts:
            full = load_md_full_text(rec["id"])
            if full:
                ft_blocks.append(
                    "===== 全文：%s《%s》（%s）=====\n%s"
                    % (rec["filename"], rec["title"], rec.get("year") or "未知年份", full)
                )
        if ft_blocks:
            context += "\n\n" + "\n\n".join(ft_blocks)

    glossary = build_term_glossary(sources)
    if glossary:
        context += "\n\n" + glossary

    user = (
        "请参考以下文献资料回答研究人员的问题。\n\n"
        "===== 文献资料 =====\n" + context + "\n\n"
        "===== 问题 =====\n" + question
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for h in history[-history_round * 2:]:
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user})
    return messages


def answer_stream(messages, model=None, temperature=0.2, max_tokens=DEFAULT_MAX_TOKENS, user=None):
    client, model = get_answer_client(model, user=user)
    kwargs = dict(model=model, messages=messages, stream=True)
    if not is_lingya_model(model):
        kwargs["temperature"] = temperature
        kwargs["max_tokens"] = max_tokens
    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
