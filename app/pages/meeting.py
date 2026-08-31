"""凌泽「会议」页面（M2）：实时转写 + 插话侧栏 + 会议纪要一键成稿。"""
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402
import config  # noqa: E402
import meeting  # noqa: E402
import meeting_asr  # noqa: E402
import rag  # noqa: E402


def _user() -> str:
    return st.session_state.get("identity_id", "POLARIS_Default")


@st.cache_resource(show_spinner="正在加载文献索引…")
def get_index():
    return rag.load_index()


def _index_ready():
    return (config.INDEX_DIR / "faiss.index").exists() and (config.INDEX_DIR / "records.json").exists()


def speaker_label(spk):
    if spk is None or spk < 0:
        return "识别中"
    return "发言人 %d" % spk


# --------------------------------------------------------------------------- #
# 会话状态
# --------------------------------------------------------------------------- #
for _k, _v in {
    "meeting_date": time.strftime("%Y%m%d"),
    "interjections": [],
    "last_wake_sentence_id": -1,
    "last_cycle_time": 0.0,
    "minutes_text": "",
    "review_text": "",
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# --------------------------------------------------------------------------- #
# 插话双触发（决策 13）
# --------------------------------------------------------------------------- #
def run_interjection(date_str, sentences):
    if not sentences:
        return
    # 点名触发：转写出现「凌泽/小泽」
    ctx, wake_idx = meeting.find_wake_context(sentences)
    if ctx is not None:
        last_id = sentences[wake_idx].get("sentence_id", -1)
        if last_id != st.session_state.last_wake_sentence_id:
            st.session_state.last_wake_sentence_id = last_id
            query = meeting.transcript_to_text(ctx)
            try:
                sources = meeting.interject_search(query, user=_user())
                answer = meeting.synthesize_interjection(query, sources, user=_user())
            except Exception:
                sources = []
                answer = ""
            st.session_state.interjections.insert(0, {
                "trigger": "点名", "query": query, "sources": sources,
                "answer": answer,
                "at": time.strftime("%H:%M:%S"),
            })
    # 周期触发：每 5 分钟判断一次
    now = time.time()
    if now - st.session_state.last_cycle_time >= 300:
        st.session_state.last_cycle_time = now
        window = sentences[-64:]
        win_text = meeting.transcript_to_text(window)
        try:
            need = meeting.should_interject(win_text, user=_user())
            if need:
                sources = meeting.interject_search(win_text, user=_user())
                answer = meeting.synthesize_interjection(win_text, sources, user=_user())
                st.session_state.interjections.insert(0, {
                    "trigger": "周期", "query": win_text, "sources": sources,
                    "answer": answer,
                    "at": time.strftime("%H:%M:%S"),
                })
        except Exception:
            pass


def render_transcript(sentences):
    if not sentences:
        st.info("暂无转写内容。请在会议电脑运行：python scripts/meeting_recorder.py --date " + st.session_state.meeting_date)
        return
    with st.container(height=440, border=True):
        for s in sentences:
            spk = s.get("speaker_id", -1)
            st.markdown("**%s**：%s" % (speaker_label(spk), s.get("sentence", "")))


def render_interjections():
    items = st.session_state.interjections or []
    if not items:
        st.caption("暂无插话。点名「凌泽/小泽」，或每 5 分钟自动判断。")
        return
    with st.container(height=440, border=True):
        for it in items:
            st.markdown("**%s触发** @ %s" % (it["trigger"], it["at"]))
            answer = it.get("answer") or ""
            if answer:
                st.markdown(answer)
            else:
                st.caption("（未合成插话或索引未就绪）")
            srcs = it.get("sources") or []
            if srcs:
                st.markdown("**相关文献**")
                for s in srcs:
                    rec = s["record"]
                    st.markdown("- [%s] %s（%s）" % (rec["id"], rec["title"], rec.get("year") or "未知"))
            st.markdown("---")


@st.fragment(run_every=2)
def live_view(date_str):
    sentences = meeting.read_transcript(date_str)
    run_interjection(date_str, sentences)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("实时转写")
        render_transcript(sentences)
    with c2:
        st.subheader("插话（凌泽补充）")
        if not _index_ready():
            st.warning("文献索引未建立，插话不可用。请先运行 scripts/build_index.py")
        render_interjections()


# --------------------------------------------------------------------------- #
# 页面主体
# --------------------------------------------------------------------------- #
st.title("凌泽 · 会议")
st.caption("实时转写（匿名编号）+ 插话 + 一键纪要")

with st.sidebar:
    st.header("会议")
    date_str = st.text_input("会议日期 YYYYMMDD", value=st.session_state.meeting_date)
    st.session_state.meeting_date = date_str
    st.caption("已有会议：")
    for m in meeting.list_meetings():
        st.markdown("- " + m)

tab_live, tab_minutes = st.tabs(["实时会议", "会议纪要"])

with tab_live:
    live_view(date_str)

with tab_minutes:
    sentences_all = meeting.read_transcript(date_str)
    if not sentences_all:
        st.info("暂无转写内容，无法生成纪要。")
    else:
        st.caption("当前共 %d 句转写" % len(sentences_all))
        if st.button("一键成稿", type="primary"):
            with st.spinner("正在生成纪要…"):
                st.session_state.minutes_text = meeting.generate_minutes(sentences_all, user=_user())
            with st.spinner("AI 审核中…"):
                st.session_state.review_text = meeting.ai_review(sentences_all, st.session_state.minutes_text, user=_user())
            meeting.save_minutes(date_str, st.session_state.minutes_text, st.session_state.review_text)
        saved = meeting.load_minutes(date_str)
        minutes_text = saved["minutes"] if saved else st.session_state.minutes_text
        review_text = saved["review"] if saved else st.session_state.review_text
        if minutes_text:
            st.subheader("会议纪要")
            st.markdown(minutes_text)
            if review_text:
                st.subheader("AI 审核")
                st.markdown(review_text)