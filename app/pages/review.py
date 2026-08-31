"""凌泽「审稿」页面（M6）。

上传任意 PDF 稿件 -> MinerU API 解析 -> 六维度评审 -> 展示报告。
审稿全流程与 catalog 完全隔离，数据只落 data/reviews/{review_id}/。

A 预审（投稿前自审）/ B 辅助审稿（模拟审稿人）两档强度。
"""
import sys
import threading
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402
import config  # noqa: E402
import review  # noqa: E402
import review_parse  # noqa: E402

_SEV_STYLE = {
    "major": ("🔴", "主要问题 (Major)"),
    "minor": ("🟠", "次要问题 (Minor)"),
    "note": ("⚪", "备注 (Note)"),
}


def _sev_label(sev: str) -> str:
    icon, cn = _SEV_STYLE.get(sev, ("⚪", sev or "备注 (Note)"))
    return "%s %s" % (icon, cn)


def _review_running() -> bool:
    """是否已有审稿任务在进行中（未完成）。用于阻止重复点击重复跑审稿。"""
    task = st.session_state.get("review_task")
    return bool(task and not task.get("finished"))


@st.fragment(run_every=2)
def _render_progress():
    """后台评审的实时进度（run_every 定时刷新，工作线程只更新状态、不碰 st API）。"""
    task = st.session_state.get("review_task")
    if not task:
        return
    with task["lock"]:
        done = task["done"]
        total = task["total"]
        steps = list(task["steps"])
        finished = task["finished"]
    if finished:
        st.session_state["review_report"] = task.get("report")
        st.session_state["review_error"] = task.get("error")
        st.rerun()
    else:
        st.warning("评审进行中，预计需要约5-15分钟，请耐心等待，请勿关闭、刷新网页或切换功能。", icon="⏳")
        cur = steps[-1] if steps else "准备评审…"
        st.progress(done / total if total else 0.0, text="[%d/%d] %s" % (done, total, cur))
        st.markdown("**已完成步骤**\n\n" + "\n\n".join("- " + s for s in steps))


def _render_proofread_report(report, out):
    """渲染校对（E）报告：拼写 + 前后矛盾两张清单，不评级。"""
    final = report.get("final_synthesis") or {}

    st.divider()
    st.subheader("校对报告")
    st.caption("模式 %s · 模型 %s · 生成于 %s"
               % (report.get("strength_cn"), report.get("model"), report.get("generated_at")))

    st.warning("校对模式只检查文本，不检查公式、图（figure）和表（table）。"
               "公式的正确性、图与表内的内容/数据/标注错误均不在本报告范围内。", icon="⚠️")

    if report.get("any_injection_alert"):
        st.warning("⚠️ 检测到疑似注入风险，请人工复核报告结论。")

    spelling = final.get("spelling_issues") or []
    contradictions = final.get("contradiction_issues") or []

    counts = final.get("issue_counts")
    if not counts:
        counts = review._count_severity(spelling + contradictions)

    t1, t2 = st.columns(2)
    t1.metric("前后矛盾", len(contradictions))
    t2.metric("拼写 / 文字规范", len(spelling))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("主要问题 (Major)", counts.get("major", 0))
    m2.metric("次要问题 (Minor)", counts.get("minor", 0))
    m3.metric("备注 (Note)", counts.get("note", 0))
    m4.metric("总问题数 (Major+Minor)", counts.get("total", counts.get("major", 0) + counts.get("minor", 0)))

    if final.get("summary"):
        st.markdown("### 校对结论")
        st.write(final["summary"])
    if final.get("note"):
        st.markdown("**说明**")
        st.write(final["note"])

    with st.expander("前后矛盾（%d 条）" % len(contradictions), expanded=True):
        if not contradictions:
            st.caption("未发现明显前后矛盾")
        for i, it in enumerate(contradictions):
            if isinstance(it, dict):
                st.markdown("**%d. %s**（%s）" % (i + 1, it.get("issue", ""), it.get("severity", "")))
                st.markdown("- 原文A：" + (it.get("evidence_a") or ""))
                st.markdown("- 位置A：" + (it.get("location_a") or ""))
                st.markdown("- 原文B：" + (it.get("evidence_b") or ""))
                st.markdown("- 位置B：" + (it.get("location_b") or ""))
                if it.get("suggestion"):
                    st.markdown("- 建议：" + str(it["suggestion"]))
            else:
                st.markdown("- " + str(it))

    with st.expander("拼写与错别字（%d 条）" % len(spelling), expanded=True):
        if not spelling:
            st.caption("未发现明显拼写/错别字问题")
        for i, it in enumerate(spelling):
            if isinstance(it, dict):
                st.markdown("**%d. %s**（%s）" % (i + 1, it.get("issue", ""), it.get("severity", "")))
                st.markdown("- 原文：" + (it.get("evidence") or ""))
                st.markdown("- 位置：" + (it.get("location") or ""))
                if it.get("suggestion"):
                    st.markdown("- 建议：" + str(it["suggestion"]))
            else:
                st.markdown("- " + str(it))

    st.markdown("---")
    for rep in report.get("dimensions", []):
        if rep.get("facts"):
            with st.expander("已抽取关键事实（%d 条，供核对）" % len(rep["facts"]), expanded=False):
                for ft in rep["facts"]:
                    if isinstance(ft, dict):
                        st.markdown("- [%s] %s：%s（%s）" % (ft.get("kind", ""), ft.get("label", ""), ft.get("value", ""), ft.get("location", "")))
                    else:
                        st.markdown("- " + str(ft))

    st.markdown("---")
    c1, c2 = st.columns(2)
    if (out / "report.md").exists():
        c1.download_button("下载 Markdown 报告", (out / "report.md").read_text(encoding="utf-8"),
                           file_name="proofread_report.md", mime="text/markdown")
    if (out / "report.json").exists():
        c2.download_button("下载 JSON 报告", (out / "report.json").read_text(encoding="utf-8"),
                           file_name="proofread_report.json", mime="application/json")


st.title("凌泽 · 审稿")
st.caption("上传待审稿件（PDF / Word），生成结构化评审报告")

col1, col2 = st.columns([1, 2])
with col1:
    strength = st.radio(
        "评审标准",
        list(review.STANDARDS.keys()),
        format_func=lambda s: review.STANDARDS[s]["cn"],
        help="A/B 投稿审稿；C1/C2/C3 学位论文审稿（本科/硕士/博士）；D 课程论文/报告审核；E 校对（拼写 + 前后矛盾，仅 docx/md/txt，只查文本不查公式/图/表）",
    )
    if strength == "E":
        st.warning("⚠️ E 校对只检查文本，不检查公式、图（figure）和表（table）。"
                   "公式的正确性、图与表内的内容/数据/标注错误均不在校对范围内。", icon="⚠️")
    target_tier = None
    if strength in ("A", "B"):
        tiers = review.list_journal_tiers()
        tier_label = {t["key"]: t["cn"] + ("（%s）" % t["examples"] if t.get("examples") else "") for t in tiers}
        default_idx = next((i for i, t in enumerate(tiers) if t["key"] == review.DEFAULT_JOURNAL_TIER), 0)
        target_tier = st.selectbox(
            "目标期刊档次",
            [t["key"] for t in tiers],
            index=default_idx,
            format_func=lambda k: tier_label.get(k, k),
            help="结论相对该档期刊录用标准判定（对标锚点）：领域旗舰=默认；综合开放刊最宽松；Nature 正刊最严格。仅 A/B 投稿审稿生效。",
        )
    use_ocr = False
    use_captions = False
    language = "ch"
    if strength != "E":
        use_ocr = st.checkbox("OCR（扫描版 PDF）", value=False,
                              help="数字版 PDF 无需勾选（更快）；扫描版需勾选")
        use_captions = st.checkbox("生成图注", value=True,
                                   help="对稿件图片逐图生成学术图注，供评审参考")
        language = st.radio("文档语言", ["ch", "en"], index=0,
                            format_func=lambda s: "中文" if s == "ch" else "英文",
                            help="影响 MinerU 解析；中文学术文档选「中文」")

with col2:
    upload_types = ["docx", "md", "txt"] if strength == "E" else ["pdf", "docx", "doc", "md", "txt"]
    uploaded = st.file_uploader("上传待审稿件", type=upload_types)

    review_running = _review_running()
    if st.button("开始评审", type="primary", disabled=(uploaded is None or review_running)):
        if review_running:
            st.warning("已有审稿任务进行中，请等待其完成后再开始新的审稿。")
            st.stop()
        if uploaded is None:
            st.warning("请先上传稿件")
            st.stop()
        review_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        user = st.session_state.get("identity_id", "POLARIS_Default")
        out = config.REVIEWS_DIR / user / review_id
        out.mkdir(parents=True, exist_ok=True)
        suffix = Path(uploaded.name).suffix.lower() or ".pdf"
        (out / ("source" + suffix)).write_bytes(uploaded.getvalue())

        try:
            if strength == "E":
                with st.status("正在解析稿件文本…", expanded=True) as status:
                    doc = review_parse.parse_proofread(out / ("source" + suffix), out)
                    status.update(label="解析完成：%d 字符（校对模式直接取文本，未经 OCR）"
                                  % len(doc.md_text), state="complete")
            else:
                with st.status("正在用 MinerU 解析稿件…", expanded=True) as status:
                    doc = review_parse.parse_pdf(out / ("source" + suffix), out,
                                                 is_ocr=use_ocr, language=language)
                    status.update(label="解析完成：%d 字符 · %d 张图 · %d 页"
                                  % (len(doc.md_text), len(doc.image_paths), doc.page_count),
                                  state="complete")
        except Exception as e:
            st.error("解析失败：%s" % e)
            st.stop()

        task = {
            "lock": threading.Lock(),
            "done": 0, "total": 1, "steps": [],
            "finished": False, "report": None, "error": None,
        }
        st.session_state["review_task"] = task
        st.session_state["review_dir"] = out
        st.session_state["review_strength"] = strength
        st.session_state.pop("review_report", None)
        st.session_state.pop("review_error", None)

        def _run_task(task, doc, out, strength, use_captions, target_tier, user):
            def cb(name, done, total):
                with task["lock"]:
                    task["done"] = done
                    task["total"] = total
                    task["steps"].append(name)
            try:
                rep = review.run_review(doc, strength=strength, review_dir=out,
                                        with_captions=use_captions, target_tier=target_tier,
                                        progress_callback=cb, user=user)
                task["report"] = rep
            except Exception as e:
                task["error"] = str(e)
            finally:
                task["finished"] = True

        threading.Thread(target=_run_task, args=(task, doc, out, strength, use_captions, target_tier, user), daemon=True).start()

    # 评审进行中挂载进度 fragment（工作线程只更新状态，不碰 st API）
    if "review_task" in st.session_state and not st.session_state["review_task"].get("finished"):
        _render_progress()


# ---- 展示上次报告 ----
if "review_error" in st.session_state and st.session_state["review_error"]:
    st.error("评审失败：%s" % st.session_state["review_error"])

if "review_report" in st.session_state:
    report = st.session_state["review_report"]
    out = st.session_state["review_dir"]
    if report.get("strength") == "E":
        _render_proofread_report(report, out)
        st.stop()
    meta = report.get("meta_reasoning", {})
    final = report.get("final_synthesis") or {}

    st.divider()
    st.subheader("审稿报告")
    tier_txt = (" · 对标 %s" % report.get("target_tier_cn")) if report.get("target_tier") else ""
    st.caption("标准 %s · 模型 %s · 生成于 %s%s"
               % (report.get("strength_cn"), report.get("model"), report.get("generated_at"), tier_txt))

    if report.get("any_injection_alert"):
        st.warning("⚠️ 检测到疑似注入风险，请人工复核报告结论。")

    if final.get("grade") or final.get("conclusion"):
        if final.get("grade"):
            st.markdown("### 最终结论：**%s**" % final["grade"])
        else:
            st.markdown("### 最终结论")
        if final.get("conclusion"):
            st.write(final["conclusion"])
        if final.get("conclusion_reason"):
            st.markdown("**依据**")
            st.write(final["conclusion_reason"])
        if final.get("corrected"):
            st.caption("（本结论已经过自检纠正）")

    if final.get("strengths"):
        with st.expander("优点", expanded=True):
            for x in final["strengths"]:
                st.markdown("- " + str(x))

    for label, key in [("主要问题", "ranked_major"), ("次要问题", "ranked_minor"), ("备注问题", "ranked_note")]:
        items = final.get(key) or []
        if items:
            with st.expander("%s（标签内按严重程度排序，%d 条）" % (label, len(items)),
                             expanded=(label == "主要问题")):
                for it in items:
                    if isinstance(it, dict):
                        st.markdown("**%s. %s**（%s）" % (str(it.get("rank", "")), str(it.get("issue", "")), str(it.get("dimension", ""))))
                        if it.get("advice"):
                            st.markdown("- 建议：" + str(it["advice"]))
                    else:
                        st.markdown("- " + str(it))

    if final.get("final_summary"):
        with st.expander("详尽报告", expanded=False):
            st.write(final["final_summary"])

    st.markdown("**分维度综合**")
    st.write(meta.get("overall_assessment", "（无）"))

    if meta.get("major_issues"):
        st.markdown("**主要问题（综合）**")
        for x in meta["major_issues"]:
            st.markdown("- " + str(x))
    if meta.get("minor_issues"):
        st.markdown("**次要问题（综合）**")
        for x in meta["minor_issues"]:
            st.markdown("- " + str(x))

    st.markdown("**修改建议**")
    st.write(meta.get("recommendation", "（无）"))

    if meta.get("confidential"):
        with st.expander("🔒 给编辑的机密意见（仅 B 标准，请勿转交作者）"):
            st.write(meta["confidential"])

    st.markdown("---")
    for rep in report.get("dimensions", []):
        n = len(rep.get("findings", []))
        with st.expander("%s · %d 条" % (rep.get("dimension_cn", rep.get("dimension")), n),
                         expanded=False):
            if rep.get("summary"):
                st.markdown("**小结**：" + rep.get("summary", ""))
            for f in rep.get("findings", []):
                st.markdown("**%s** %s" % (f.get("point_id", ""), _sev_label(f.get("severity", ""))))
                st.markdown("- 证据：" + (f.get("evidence") or ""))
                st.markdown("- 位置：" + (f.get("location") or ""))
                st.markdown("- 判断：" + (f.get("judgment") or ""))

    if report.get("captions"):
        with st.expander("图注（供参考）", expanded=False):
            st.write(report["captions"])

    check = report.get("self_check", {})
    if check.get("issues_found"):
        with st.expander("自检发现的问题", expanded=False):
            for x in check["issues_found"]:
                st.markdown("- " + str(x))

    st.markdown("---")
    c1, c2 = st.columns(2)
    if (out / "report.md").exists():
        c1.download_button("下载 Markdown 报告", (out / "report.md").read_text(encoding="utf-8"),
                           file_name="review_report.md", mime="text/markdown")
    if (out / "report.json").exists():
        c2.download_button("下载 JSON 报告", (out / "report.json").read_text(encoding="utf-8"),
                           file_name="review_report.json", mime="application/json")
