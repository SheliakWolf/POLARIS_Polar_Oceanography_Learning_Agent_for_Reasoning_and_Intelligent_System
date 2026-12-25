"""Read-only search for the literature page. Neither ranker consumes the other."""
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import config
import rag

HERE = Path(__file__).resolve().parent
LOCAL, JOINT, VECTOR = "M5 本地", "联合检索", "RAG 重排"
_LOCK = threading.Lock()


def snapshot():
    # Packaged data takes precedence. Development also works directly from the lab.
    packaged = config.DATA_DIR / "m5" / "library.json"
    if packaged.is_file():
        return packaged
    return HERE.parent / "M5_lab" / "sixth5095" / "output" / "library.json"


def m5_ready():
    return bool(shutil.which("node") and snapshot().is_file())


def lookup(query, wide=False):
    node = shutil.which("node")
    if not node:
        raise FileNotFoundError("node")
    # One transient JS heap at a time on the small server. Do not pass API keys.
    env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP")}
    with _LOCK:
        out = subprocess.run(
            [node, str(HERE / "m5_lookup.js"), str(snapshot())],
            input=json.dumps({"query": query, "wide": wide}).encode(),
            capture_output=True, env=env, check=True, timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return json.loads(out.stdout)


def vector(query, user, count, limit):
    index, records = rag.load_index()
    candidates = rag.retrieve(query, top_k=rag.DEFAULT_TOP_K, index=index,
                              records=records, user=user)[:count]
    try:
        ranked = rag.rerank(query, candidates, top_n=count, user=user)
        if candidates and not ranked:
            raise ValueError("Empty rerank response")
    except Exception:
        return [v["record"]["id"] for v in candidates[:limit]], False
    return [v["record"]["id"] for v in ranked[:limit]], True


def merge(ids, hits, joint):
    """Keep every RAG position. Bound only the additional papers in joint mode."""
    mapped = {h["id"]: h for h in hits}
    rows = [dict(id=i, rank=r, m5=mapped.get(i)) for r, i in enumerate(ids, 1)]
    seen = set(ids)
    hints = extra = 0
    for h in hits:
        i = h["id"]
        if i in seen:
            continue
        if joint:
            if not h["lines"]:
                continue
            if h["hint"]:
                if extra >= 5 or hints >= 2:
                    continue
                hints += 1
            if extra >= 10:
                break
        rows.append(dict(id=i, rank=None, m5=h))
        seen.add(i)
        extra += 1
    return rows


def search(query, mode, user, wide=False, count=75, limit=25):
    query = query.strip()
    if not 1 <= len(query) <= 300 or mode not in (LOCAL, JOINT, VECTOR):
        raise ValueError("Invalid search")
    notices = []
    m5, ids, ranked = None, [], None
    if mode != VECTOR:
        try:
            m5 = lookup(query, wide)
        except (OSError, subprocess.SubprocessError, ValueError):
            notices.append("M5 暂不可用，请检查 Node.js 和本地检索快照。")
    if mode != LOCAL:
        try:
            ids, ranked = vector(query, user, count, limit)
            if not ranked:
                notices.append("百炼重排未完成，RAG 结果沿用向量初排顺序。")
        except Exception:
            notices.append("RAG 检索未完成，请检查索引、网络和当前身份的百炼配置。")
    hits = m5["hits"] if m5 else []
    rows = merge(ids, hits, mode == JOINT and ranked is not None)
    return dict(query=query, mode=mode, rows=rows, notices=notices, wide=wide,
                parsed=m5["parsed"] if m5 else {}, ranked=ranked, count=count,
                limit=limit, total=m5["total"] if m5 else None)


def origin(row):
    if row["rank"]:
        return "双方命中" if row["m5"] else "仅 RAG"
    return "仅 M5"


def evidence(row):
    """Return None when an OCR replacement invalidated the stored line numbers."""
    h = row["m5"]
    if not h or not h["lines"]:
        return []
    try:
        data = (config.DATABASE_DIR / (row["id"] + "_md.txt")).read_bytes()
        if hashlib.sha256(data).hexdigest() != h["sha"]:
            return None
        lines = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if all(1 <= n <= len(lines) and text in lines[n-1] for n, text in h["lines"]):
            return h["lines"]
    except (OSError, UnicodeError):
        pass
    return None


def export_csv(rows, records):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["编号", "题名", "作者", "年份", "期刊", "DOI", "来源", "RAG 顺位",
                     "M5 分组", "证据状态", "匹配", "关系提示"])
    for row in rows:
        r, h = records[row["id"]], row["m5"] or {}
        values = ["#" + row["id"], r["title"], ", ".join(r.get("authors") or []),
                  r.get("year"), r.get("journal"), r.get("doi"), origin(row), row["rank"],
                  ("线索" if h["hint"] else "主结果") if h else "", h.get("label"),
                  h.get("match"), "、".join(h.get("types", []))]
        writer.writerow(["'" + s if re.match(r"\s*[=+@-]", s) else s
                         for s in (str(v or "") for v in values)])
    return buf.getvalue().encode("utf-8-sig")
