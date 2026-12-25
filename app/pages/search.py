"""文献检索。只在用户提交时运行云端检索，无回答模型。"""
import base64
import json
import re
import sys
from html import escape
from pathlib import Path
from urllib.parse import quote

import streamlit as st

APP = Path(__file__).resolve().parents[1]
for folder in (APP, APP.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import config
import rag
import literature as lib

USER = st.session_state.get("identity_id")
PREFIX = "lit_"
SIZE = 8
EXAMPLES = ["Argo 海洋热含量", "ERA5 wind stress", "ULS 海冰厚度", "CTD 盐度"]


def esc(v):
    return escape(str(v or ""))


@st.cache_resource(show_spinner=False, max_entries=1)
def bibliography(stamp):
    with (config.INDEX_DIR / "records.json").open(encoding="utf-8") as f:
        rows = json.load(f)
    return {r["id"]: {k: v for k, v in r.items() if k != "summary_text"}
            for r in rows if re.fullmatch(r"\d{4}", r["id"])}


@st.cache_data(show_spinner=False, max_entries=8)
def local_example(query, stamp):
    return lib.search(query, lib.LOCAL, None)


def example(q):
    st.session_state.lit_query = q
    st.session_state.lit_mode = lib.LOCAL
    st.session_state.lit_wide = False
    st.session_state.lit_example = True


def reset_filters():
    for k in ("source", "year", "sort", "page", "filter", "hint"):
        st.session_state.pop(PREFIX + k, None)


def first_page():
    st.session_state.lit_page = 1


def chip(text, style=""):
    return f'<span class="p-chip {style}">{esc(text)}</span>'


@st.cache_resource(show_spinner=False, max_entries=1)
def term_names(stamp):
    path = config.DATA_DIR / "m5" / "term_names.json"
    return json.loads(path.read_bytes())


def term_display(data, parsed, query):
    """Resolve actual search roles first. Lexical matches alone never become filters."""
    entries, roles, exact = data["entries"], data["roles"], data["exact"]
    cards, other, seen = [], [], set()

    def term(key, label):
        if key in seen:
            return
        seen.add(key)
        t = entries[key]
        abbr, zh = " / ".join(t["short"]), "、".join(t["zh"])
        heading = "　".join(esc(x) for x in (abbr, zh, t["en"]) if x)
        amb = t["ambiguous"]
        badge = chip(" / ".join(amb) + " 多义", "warn") if amb else ""
        if "待" in t["status"]:
            badge += chip(t["status"], "warn")
        info = [("英文全称" if abbr else "英文名", t["en"]), ("缩写", abbr),
                ("中文名", zh + ("（" + t["status"] + "）" if zh and t["status"] else "")),
                ("别名与检索写法", "、".join(t["aliases"]))]
        if t.get("glossary"):
            en, cn, num = t["glossary"]
            info.append(("名词表 " + num, en + " · " + cn))
        for short in amb:
            alternatives = [entries[k]["en"] for k in exact.get(short.casefold(), [])
                            if k != key and short in entries[k]["short"]]
            if alternatives:
                info.append((short + " 其他候选释义", "、".join(alternatives)))
        body = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in info if v)
        cards.append(f'<details class="p-term"><summary>{chip(label)} {heading} {badge}</summary>'
                     f'<dl>{body}</dl></details>')

    for kind, label in [("methods", "方法"), ("objects", "对象"), ("region", "海区"),
                        ("criteria", "判据"), ("role", "用途"), ("type", "关系"),
                        ("literals", "字面"), ("skip", "排除")]:
        for word in parsed.get(kind, []):
            key = roles.get(kind + "/" + word)
            if key:
                term(key, label)
            else:
                other.append(chip(f"{label} · {word}", "muted"))
    # E.g. OHC may have been treated as a literal. Do not imply an expansion
    # was applied to the search, even if the dictionary has several entries.
    tokens = parsed.get("literals", []) + parsed.get("rest", []) if parsed else [query]
    for token in tokens:
        keys = exact.get(token.strip().casefold(), [])
        if keys and not seen.intersection(keys):
            if len(keys) == 1:
                term(keys[0], "词表参考")
            else:
                meanings = [entries[k]["en"] + (" · " + "、".join(entries[k]["zh"])
                            if entries[k]["zh"] else "") for k in keys]
                items = "".join(f"<li>{esc(m)}</li>" for m in meanings)
                shown = next((a for k in keys for a in entries[k]["short"]
                              if a.casefold() == token.casefold()), token)
                cards.append(f'<details class="p-term"><summary>{chip("词表参考")} '
                             f'{esc(shown)} · {len(keys)} 种可能含义</summary><ul>{items}</ul></details>')
                seen.update(keys)
    return "".join(cards), "".join(other)


def show_terms(parsed, query):
    path = config.DATA_DIR / "m5" / "term_names.json"
    try:
        data = term_names(path.stat().st_mtime_ns)
        cards, chips = term_display(data, parsed, query)
    except (OSError, ValueError, KeyError, TypeError):
        cards, chips = term_display(dict(entries={}, roles={}, exact={}), parsed, query)
    if chips:
        st.html('<div class="p-label">M5 条件　' + chips + '</div>')
    if cards:
        st.html('<div class="p-label">术语对照　·　展开查看别名和词义</div>' + cards)


def authors(r):
    names = r.get("authors") or []
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


def doi_url(r):
    if r.get("doi") and str(r["doi"]).startswith("10."):
        return "https://doi.org/" + quote(r["doi"], safe="/")


@st.dialog("文献详情", width="large")
def detail(r, lines):
    i = r["id"]
    st.html(f'<div class="p-article">#{i}　{esc(r["title"])}</div>')
    st.caption(" · ".join(filter(None, [authors(r), str(r.get("year") or ""), r.get("journal")])))
    with st.container(horizontal=True):
        if doi_url(r):
            st.link_button("DOI 原文", doi_url(r), icon=":material/open_in_new:")
        file = i + ".pdf"
        path = config.PDF_DIR / file
        if path.is_file():
            if config.PDF_BASE_URL:
                st.link_button("下载 PDF", config.PDF_BASE_URL.rstrip("/") + "/" + file)
            else:
                with path.open("rb") as pdf:
                    st.download_button("下载 PDF", pdf, file, "application/pdf", on_click="ignore")
        else:
            st.caption("本地暂无 PDF")
    summary, proof, full = st.tabs(["中文摘要", "引句上下文", "全文转写"])
    with summary:
        st.text(rag.load_summary_body(i) or "暂无摘要")
    # Keep the original line offsets, including metadata and blank lines.
    source = config.DATABASE_DIR / (i + "_md.txt")
    text = source.read_text("utf-8-sig", errors="replace") if source.is_file() else ""
    with proof:
        if lines is None:
            st.warning("转写已变更或缺失，原行号不可用。")
        elif not lines:
            st.caption("本次未返回定位引句。")
        else:
            raw = text.split("\n")
            for n, _ in lines:
                st.caption(f"转写 L{n} · 上下各两行")
                for j in range(max(1, n - 2), min(len(raw), n + 2) + 1):
                    if raw[j-1].strip():
                        st.html(f'<div style="border-left:3px solid {"#228980" if j==n else "#cbd9df"};padding-left:12px;overflow-wrap:anywhere"><b>L{j}</b>　{esc(raw[j-1])}</div>')
    with full:
        if text:
            st.download_button("下载转写 TXT", text, f"{i}_md.txt", on_click="ignore")
            with st.container(height=390):
                st.text(text)
        else:
            st.caption("暂无转写")


def card(row, r, lines):
    i, h = row["id"], row["m5"]
    tags = [f"<b>#{i}</b>", esc(r.get("year")), esc(r.get("journal"))]
    if row["rank"]:
        tags.append(chip(f'RAG · {row["rank"]}', "muted"))
    if h:
        name = "线索 · " if h["hint"] else ""
        tags.append(chip("M5 · " + name + h["label"], "warn" if h["hint"] or h["wide"] else ""))
    html = '<div class="p-label">' + "　".join(filter(None, tags)) + '</div>'
    html += f'<div class="p-article">{esc(r["title"])}</div><div class="p-label">{esc(authors(r))}</div>'
    if lines:
        n, t = lines[0]
        html += f'<div class="p-evidence"><b>转写 L{n}</b>{esc(t[:300])}{"…" if len(t)>300 else ""}</div>'
    elif lines is None:
        html += '<div class="p-evidence">转写已更新或缺失，已隐藏旧引句。</div>'
    elif row["rank"]:
        body = rag.load_summary_body(i)
        if body:
            html += f'<div class="p-evidence"><b>摘要</b>{esc(body[:125])}{"…" if len(body)>125 else ""}</div>'
    with st.container(border=True, key="paper_" + i):
        st.html(html)
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("查看文献", key="read_" + i, icon=":material/article:"):
                detail(r, lines)
            if doi_url(r):
                st.link_button("DOI ↗", doi_url(r))
            if h:
                label = " · ".join(filter(None, [h["match"], "、".join(h["types"])]))
                if label:
                    st.html('<div class="p-label">' + esc(label) + '</div>')


def results(result, records):
    for notice in result["notices"]:
        st.warning(notice)
    rows = [x for x in result["rows"] if x["id"] in records]
    if len(rows) < len(result["rows"]):
        st.warning("部分编号缺少现行书目，已略过。请检查 M5 快照版本。")
    mode = result["mode"]
    hints = sum(bool(x["m5"] and x["m5"]["hint"]) for x in rows)
    desc = [] if mode == lib.LOCAL else [mode]
    if result["total"]:
        desc.append("M5 宽搜" if result["wide"] else "M5 精查")
    if result["ranked"] is not None:
        desc.append(f'RAG {result["count"]} → {result["limit"]}')
    if result.get("example"):
        desc.insert(0, "本地示例")
    if result["total"]:
        desc.append(f'M5 覆盖 {result["total"]:,} 篇')
    count_label = f"{len(rows)} 篇"
    if mode == lib.LOCAL and hints:
        count_label = f"{len(rows)-hints} 篇主结果　{hints} 条线索"
    elif mode == lib.JOINT and result["ranked"] is not None and result["total"]:
        added = sum(not x["rank"] for x in rows)
        count_label = f"RAG {len(rows)-added} 篇　M5 补充 {added} 篇"
    st.html(f'<div class="p-section">{esc(result["query"])}<span>{count_label}</span></div>'
            f'<div class="p-label">{"　/　".join(desc)}</div>')
    p = result["parsed"]
    show_terms(p, result["query"])
    for warning in p.get("warnings", []):
        st.text(warning)
    if not rows:
        if not result["notices"]:
            st.info("未找到匹配文献。可减少条件或尝试同义词。")
        return

    joint = mode == lib.JOINT and result["ranked"] is not None and result["total"]
    if joint:
        st.caption("保留 RAG 顺序，另补最多 10 篇有引句的 M5 文献。来源以本次返回列表为准。")
    years = sorted({str(records[x["id"]].get("year") or "未知") for x in rows}, reverse=True)
    with st.container(horizontal=True, vertical_alignment="center"):
        if joint:
            sources = ["全部来源", "双方命中", "仅 RAG", "仅 M5"]
            pick = st.selectbox("结果来源", sources, key="lit_source", on_change=first_page,
                                label_visibility="collapsed", width=150)
            if pick != sources[0]:
                rows = [x for x in rows if lib.origin(x) == pick]
        year = st.selectbox("出版年份", ["全部年份", *years], key="lit_year", on_change=first_page,
                            label_visibility="collapsed", width=142)
        sort = st.selectbox("排序方式", ["相关性优先", "最新发表", "最早发表"], key="lit_sort",
                            on_change=first_page, label_visibility="collapsed", width=150)
        if hints:
            group = st.selectbox("M5 线索", ["全部结果", "隐藏线索", "只看线索"], key="lit_hint",
                                 on_change=first_page, label_visibility="collapsed", width=142)
            if group != "全部结果":
                rows = [x for x in rows if bool(x["m5"] and x["m5"]["hint"]) == (group=="只看线索")]
        if year != "全部年份":
            rows = [x for x in rows if str(records[x["id"]].get("year") or "未知") == year]
        if sort != "相关性优先":
            rows.sort(key=lambda x: str(records[x["id"]].get("year") or ""), reverse=sort=="最新发表")
        st.download_button("导出书目 CSV", lib.export_csv(rows, records), "polaris.csv", "text/csv",
                           icon=":material/download:", on_click="ignore", disabled=not rows)
    if not rows:
        st.info("筛选后没有结果，请放宽年份或来源条件。")
        return
    pages = (len(rows) + SIZE - 1) // SIZE
    if pages > 1:
        page = st.selectbox("结果分页", range(1, pages+1), key="lit_page",
                            format_func=lambda n: f"第 {n} / {pages} 页　共 {len(rows)} 篇",
                            label_visibility="collapsed", width=220)
    else:
        page = 1
    visible = rows[(page-1)*SIZE:page*SIZE]
    packet = []
    for row in visible:
        r = records[row["id"]]
        lines = lib.evidence(row)
        card(row, r, lines)
        h = row["m5"] or {}
        packet.append(dict(paper=r, rank=row["rank"], origin=lib.origin(row),
                           label=h.get("label"), hint=h.get("hint"), match=h.get("match"),
                           types=h.get("types"), lines=lines, summary=rag.load_summary_body(row["id"])))
    st.download_button("导出本页摘要与证据 JSON",
                       json.dumps(dict(query=result["query"], mode=mode, ranked=result["ranked"],
                                       wide=result["wide"], papers=packet), ensure_ascii=False, indent=2),
                       f"polaris-page-{page}.json", "application/json", on_click="ignore")


def render():
    if st.session_state.get("lit_user") != USER:
        for k in list(st.session_state):
            if k.startswith(PREFIX):
                del st.session_state[k]
        st.session_state.lit_user = USER
    try:
        records = bibliography((config.INDEX_DIR / "records.json").stat().st_mtime_ns)
    except (OSError, ValueError):
        st.error("无法读取书目，请检查 data/index/records.json。")
        return
    header = (APP / "search_header.html").read_text("utf8")
    shelf = base64.b64encode((APP / "polar_shelf.svg").read_bytes()).decode("ascii")
    st.html(header.replace("__SHELF__", shelf).replace("__SIZE__", f"{len(records):,}"))
    ready = lib.m5_ready()
    with st.container(horizontal=True, vertical_alignment="center"):
        modes = [lib.LOCAL, lib.JOINT, lib.VECTOR] if USER else [lib.LOCAL]
        st.session_state.setdefault("lit_mode", lib.LOCAL)
        mode = st.segmented_control("检索方式", modes,
                                    required=True, key="lit_mode",
                                    label_visibility="collapsed")
        with st.popover("检索设置", icon=":material/tune:"):
            wide = st.toggle("M5 宽搜", key="lit_wide", help="纳入证据较弱的候选，建议回查原文。")
            st.caption("精查也会另列线索。关系类型是模型提示。查编号用 #2676，双引号限定已收录文本。")
            count = st.slider("RAG 参与重排", 50, 75, 75, key="lit_count")
            limit = st.slider("RAG 返回篇数", 10, 40, 25, key="lit_limit")
            st.caption("RAG 初检 200 篇。联合检索分别运行两个检索器，M5 内容不会传入重排。")
        if not USER:
            st.caption("从主程序切换到文献检索后，可使用当前身份进行联合检索。")
        elif mode == lib.LOCAL:
            st.caption("本地检索 · 不调用云服务")
        else:
            st.caption("提交后百炼将处理检索词与候选摘要，按当前身份计费。")
    if not ready and mode != lib.VECTOR:
        st.warning("M5 需要 Node.js 和 library.json。仍可选择 RAG 重排。")
    with st.form("query_form", border=False):
        with st.container(horizontal=True, vertical_alignment="center"):
            q = st.text_input("检索文献", key="lit_query", max_chars=300,
                              placeholder="输入方法、研究对象、海区或编号，例如 Argo 海洋热含量",
                              label_visibility="collapsed", icon=":material/search:")
            submit = st.form_submit_button("检索", type="primary", width=102)
    if ready:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.html('<span class="p-label">本地示例</span>', width="content")
            for sample in EXAMPLES:
                st.button(sample, on_click=example, args=(sample,), key="example_" + sample)
    is_example = st.session_state.pop("lit_example", False)
    if submit:
        if not q.strip():
            st.warning("请先填写检索词。")
        else:
            with st.spinner("正在检索文献…"):
                st.session_state.lit_result = lib.search(q, mode, USER, wide, count, limit)
            reset_filters()
    elif ready and (is_example or "lit_result" not in st.session_state):
        with st.spinner("正在加载本地示例…"):
            res = local_example(q if is_example else EXAMPLES[0], lib.snapshot().stat().st_mtime_ns)
            st.session_state.lit_result = dict(res, example=True)
        reset_filters()
    if "lit_result" in st.session_state:
        st.divider()
        results(st.session_state.lit_result, records)


with st.container(key="polar_search"):
    render()
