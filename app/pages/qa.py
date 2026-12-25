"""凌泽「问文献」页面（M1）。

入口：streamlit run app/app.py（多页导航的「问文献」页）

交互逻辑继承自原型机 local_rag（main.py / chat.py），并扩展：
- 首轮检索 RAG 摘要并补充 M5 正文证据，后续可复用或重新检索
- 追加全文：选中来源后，下次提问 / 重新生成时其全文加入上下文
- 模型选择 + 模型说明（国内/国外分组）
- 历史记录：自动存盘 + 侧栏加载/新建/删除（只存文献 id，不存内容）
- 重新生成：替换原回答，先「模型思考中」再流式
- 回答前先显示「模型思考中」，首字返回后流式输出
"""
import functools
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "app") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "app"))

import streamlit as st
import config  # noqa: E402
import rag  # noqa: E402
import history  # noqa: E402
import qa_sources  # noqa: E402


def _user() -> str:
    """当前身份 id（未设置时回退公用身份）。"""
    return st.session_state.get("identity_id", "POLARIS_Default")



st.title("凌泽 · 问文献")
st.caption("联合检索文献摘要与 M5 正文片段，点击参考文献可核对出处。")


@st.cache_resource(show_spinner="正在加载文献索引…")
def get_index():
    return rag.load_index()


@functools.lru_cache(maxsize=24)
def read_pdf_bytes(path_str: str) -> bytes:
    with open(path_str, "rb") as f:
        return f.read()


# --------------------------------------------------------------------------- #
# 会话状态
# --------------------------------------------------------------------------- #
for _k, _v in {
    "session_id": None,
    "messages": [],
    "last_sources": [],
    "rag_performed": False,
    "qa_query_index": None,
    "qa_m5_failed": False,
    "source_id_title": {},
    "full_text_select": [],
    "regenerate_pending": False,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# --------------------------------------------------------------------------- #
# 历史 / 会话辅助函数
# --------------------------------------------------------------------------- #
def reset_session():
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.last_sources = []
    st.session_state.rag_performed = False
    st.session_state.qa_query_index = None
    st.session_state.qa_m5_failed = False
    st.session_state.source_id_title = {}
    st.session_state.full_text_select = []
    st.session_state.regenerate_pending = False


def request_regeneration():
    # Run before rendering so a partial rerun cannot discard the full-text picker.
    st.session_state.regenerate_pending = True


if st.session_state.get("qa_owner") != _user():
    reset_session()
    st.session_state.qa_owner = _user()


def save_current():
    """把当前会话落盘（只存文献 id，不存 summary/全文内容）。"""
    if not st.session_state.messages:
        return
    sid = st.session_state.session_id or history.new_session_id()
    st.session_state.session_id = sid
    first_user = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), "")
    title = (first_user[:30] + "…") if len(first_user) > 30 else first_user
    history.save_session({
        "id": sid,
        "title": title or "（无标题）",
        "messages": st.session_state.messages,
        "rag": {
            "performed": st.session_state.rag_performed,
            "sources": qa_sources.references(st.session_state.last_sources),
            "query_index": st.session_state.qa_query_index,
            "full_text_select": st.session_state.full_text_select,
        },
    }, user=_user())


def load_session_into(session_id: str):
    data = history.load_session(session_id, user=_user())
    if not data:
        st.error("会话不存在或读取失败")
        return
    st.session_state.session_id = data.get("id", session_id)
    st.session_state.messages = data.get("messages") or []
    rag_state = data.get("rag") or {}
    st.session_state.rag_performed = bool(rag_state.get("performed"))
    st.session_state.full_text_select = rag_state.get("full_text_select") or []
    st.session_state.regenerate_pending = False
    st.session_state.last_sources = []
    st.session_state.qa_query_index = None
    st.session_state.qa_m5_failed = False
    if (config.INDEX_DIR / "faiss.index").exists():
        try:
            index, records = get_index()
            sources, idx, failed = qa_sources.restore(rag_state, st.session_state.messages, records)
            st.session_state.last_sources = sources
            st.session_state.qa_query_index = idx
            st.session_state.qa_m5_failed = failed
        except Exception:
            st.session_state.last_sources = []


def stream_answer_with_thinking(messages, model, temperature, max_tokens) -> str:
    """先显示「模型思考中」，首字返回后流式输出；返回完整回答。"""
    placeholder = st.empty()
    placeholder.markdown("模型思考中…")
    gen = rag.answer_stream(messages, model=model, temperature=temperature, max_tokens=max_tokens, user=_user())
    try:
        first = next(gen)
    except StopIteration:
        placeholder.markdown("（无内容返回）")
        return ""

    def rest():
        yield first
        yield from gen

    placeholder.empty()
    return st.write_stream(rest())


def do_answer(question: str, fresh_rag: bool) -> str:
    """为 question 生成流式回答并追加到 messages。需在 chat_message 内调用。

    fresh_rag=True：按多轮开关决定是否重新检索（首轮必检索）；
    fresh_rag=False：复用缓存来源（重新生成场景），仅当无缓存时才检索。
    """
    index, records = get_index()
    if fresh_rag:
        need_rag = not st.session_state.last_sources or rag_switch
    else:
        need_rag = not st.session_state.last_sources
    if need_rag:
        sources = rag.search(question, top_k=rag.DEFAULT_TOP_K,
                             rerank_count=rerank_count, context_count=context_count,
                             index=index, records=records, user=_user())
        st.session_state.rag_performed = True
    else:
        sources = st.session_state.last_sources or []

    if need_rag or st.session_state.qa_query_index is None:
        # Also enrich old sessions on the first new answer, without a paid re-rank.
        sources, failed = qa_sources.combine(question, sources, records)
        st.session_state.qa_query_index = len(st.session_state.messages) - 1
        st.session_state.qa_m5_failed = failed
    else:
        sources = qa_sources.recheck(sources)
    st.session_state.last_sources = sources

    id2rec = {s["record"]["id"]: s["record"] for s in sources}
    extra_recs = [id2rec[rid] for rid in st.session_state.full_text_select if rid in id2rec]

    history = st.session_state.messages[:-1]
    messages = qa_sources.build_messages(question, sources, history=history,
                                         history_round=history_round, extra_full_texts=extra_recs)
    answer = stream_answer_with_thinking(messages, model, temperature, max_tokens)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    return answer


# --------------------------------------------------------------------------- #
# 侧栏
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("模型设置")

    with st.expander("模型说明（重要）", expanded=False):
        st.markdown(
            "**国内模型（无需 VPN）**\n\n"
            "- deepseek-v4-flash：默认，问答/总结（DeepSeek 官方）\n"
            "- deepseek-v4-pro：DeepSeek 官方（新版）\n"
            "- kimi-k3 / qwen3.7-plus / qwen3.7-max / glm-5.2：阿里云 MaaS\n"
            "- qwen-plus：阿里云百炼\n\n"
            "**国外模型（需 VPN）**\n\n"
            "- GPT 系列：gpt-5.6-sol, gpt-5.6-terra\n"
            "- Claude 系列：claude-fable-5, claude-sonnet-5, claude-opus-4-8\n"
            "- Grok 系列：grok-4-5\n"
            "- Gemini 系列：gemini-3.6-flash"
        )

    models = rag.get_answer_models()
    default_idx = models.index(rag.ANSWER_MODEL) if rag.ANSWER_MODEL in models else 0
    model = st.selectbox("选择模型", models, index=default_idx)

    temperature = st.slider("温度参数（国内模型）", 0.0, 2.0, 0.2, 0.01)
    max_tokens = st.slider("最大回复长度（国内模型）", 0, 65536, rag.DEFAULT_MAX_TOKENS, 64)
    history_round = st.slider("携带上下文轮数", 1, 30, 16, 1)

    st.markdown("---")
    with st.expander("检索设置"):
        rerank_count = st.slider("参与重排的文献数", 50, 75, 75, 1)
        context_count = st.slider("保留摘要数", 10, 40, rag.DEFAULT_CONTEXT_COUNT, 1)
        rag_switch = st.checkbox("每轮重新检索", value=False,
                                 help="默认追问沿用已有文献，重新生成也复用这批来源。")

    st.markdown("---")
    st.header("历史记录")
    if st.button("新建对话"):
        reset_session()
        st.rerun()

    sessions = history.list_sessions(user=_user())
    if sessions:
        id2label = {
            s["id"]: "%s · %s" % (s["title"], (s["updated_at"] or "")[:16].replace("T", " "))
            for s in sessions
        }
        default_idx = 0
        if st.session_state.session_id:
            for i, s in enumerate(sessions):
                if s["id"] == st.session_state.session_id:
                    default_idx = i
                    break
        sel_id = st.selectbox(
            "历史对话", options=[s["id"] for s in sessions],
            format_func=lambda sid: id2label.get(sid, sid), index=default_idx,
        )
        c1, c2 = st.columns(2)
        if c1.button("加载"):
            load_session_into(sel_id)
            st.rerun()
        if c2.button("删除"):
            history.delete_session(sel_id, user=_user())
            if sel_id == st.session_state.session_id:
                reset_session()
            st.rerun()
    else:
        st.caption("暂无历史对话")


# --------------------------------------------------------------------------- #
# 参考文献面板（独立滚动板块）
# --------------------------------------------------------------------------- #
def render_references_panel():
    sources = st.session_state.last_sources or []
    if not sources:
        return
    st.markdown("---")
    st.subheader("参考文献")
    evidence_count = sum(bool(s.get("m5")) for s in sources)
    added = sum(bool(s.get("m5_extra")) for s in sources)
    caption = f"{len(sources) - added} 篇摘要"
    if evidence_count:
        caption += f" · M5 补充 {added} 篇 · 共 {evidence_count} 篇附正文片段"
    elif st.session_state.qa_m5_failed:
        caption += " · M5 暂不可用，本轮沿用 RAG"
    st.caption(caption)

    id2rec = {}
    for s in sources:
        rec = s["record"]
        id2rec[rec["id"]] = rec
    st.session_state.source_id_title = {
        rid: "%s · 《%s》（%s）" % (rid, r["title"], r.get("year") or "未知")
        for rid, r in id2rec.items()
    }

    with st.container(height=480, border=True):
        for i, s in enumerate(sources, 1):
            rec = s["record"]
            score = s.get("relevance_score")
            score_txt = "" if score is None else " · 相关度 %.3f" % score
            h = s.get("m5")
            if h:
                score_txt += " · M5 " + ("待核线索" if h["hint"] else "正文")
            authors_list = rec.get("authors") or []
            authors_short = (authors_list[0] + " 等") if len(authors_list) > 1 else (authors_list[0] if authors_list else "作者不详")
            authors_full = "、".join(authors_list) or "作者不详"
            year = str(rec.get("year") or "年份不详")
            meta = authors_full + " · " + (rec.get("journal") or "期刊不详") + " · " + year
            if rec.get("doi"):
                meta += " · doi:" + rec["doi"]
            header = "[%s] %s · %s · 《%s》%s" % (rec["id"], authors_short, year, rec["title"], score_txt)
            with st.expander(header):
                st.write(meta)
                if h:
                    for n, text in h["lines"]:
                        st.caption(f"转写 L{n}")
                        st.text(text)
                st.markdown("**中文摘要**")
                st.write(rag.load_summary_body(rec["id"]))
                full = rag.load_md_full_text(rec["id"])
                if full:
                    with st.expander("查看全文（OCR 转写）"):
                        shown = full[:20000] + ("\n…（已截断）" if len(full) > 20000 else "")
                        st.text(shown)
                pdf_path = config.PDF_DIR / rec["filename"]
                if pdf_path.exists():
                    if config.PDF_BASE_URL:
                        st.link_button(
                            "下载 PDF：" + rec["filename"],
                            url=config.PDF_BASE_URL.rstrip("/") + "/" + rec["filename"],
                            help="由静态文件服务器直接下发，速度快且稳定",
                        )
                    else:
                        st.download_button(
                            "下载 PDF：" + rec["filename"],
                            data=read_pdf_bytes(str(pdf_path)),
                            file_name=rec["filename"],
                            key="pdf_last_" + rec["id"],
                        )

    selected = st.session_state.full_text_select
    if any(rid not in id2rec for rid in selected):
        st.session_state.full_text_select = [rid for rid in selected if rid in id2rec]
    titles = st.session_state.source_id_title
    st.multiselect(
        "追加全文（下次提问或重新生成时使用）",
        options=list(id2rec.keys()),
        format_func=lambda rid: titles.get(rid, rid),
        key="full_text_select",
    )


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
index_ready = (config.INDEX_DIR / "faiss.index").exists() and (config.INDEX_DIR / "records.json").exists()
if not index_ready:
    st.warning("文献索引尚未建立。请先运行：python scripts/build_index.py")

question = st.chat_input("输入你的问题，例如：南大洋海冰扩张的原因是什么？")
regenerating = st.session_state.get("regenerate_pending", False) and question is None
render_msgs = st.session_state.messages
if regenerating and render_msgs and render_msgs[-1]["role"] == "assistant":
    render_msgs = render_msgs[:-1]

for i, m in enumerate(render_msgs):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and i == len(render_msgs) - 1 and not regenerating and question is None:
            st.button("重新生成", key="regen_btn", on_click=request_regeneration)

if question is not None:
    st.session_state.regenerate_pending = False
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    if not index_ready:
        st.error("索引未建立，无法检索。")
    else:
        try:
            with st.chat_message("assistant"):
                do_answer(question, fresh_rag=True)
                st.button("重新生成", key="regen_btn", on_click=request_regeneration)
            save_current()
        except Exception as e:
            logging.exception("query failed")
            st.error("抱歉，出错了：" + str(e))

elif regenerating:
    st.session_state.regenerate_pending = False
    if not index_ready:
        st.error("索引未建立，无法检索。")
    elif render_msgs and render_msgs[-1]["role"] == "user":
        previous = st.session_state.messages
        st.session_state.messages = render_msgs
        try:
            with st.chat_message("assistant"):
                do_answer(st.session_state.messages[-1]["content"], fresh_rag=False)
                st.button("重新生成", key="regen_btn", on_click=request_regeneration)
            save_current()
        except Exception as e:
            st.session_state.messages = previous
            logging.exception("regenerate failed")
            st.error("重新生成出错：" + str(e))

# 参考文献面板
render_references_panel()
