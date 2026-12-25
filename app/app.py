"""凌泽 Streamlit 入口：多页导航 + 身份选择。

身份逻辑：
- 首次打开默认 POLARIS_Default（公用身份）；私有身份切换需口令。
- 身份选择通过 cookie（pol_identity）跨会话记住，下次打开无需重选。
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402
import identity  # noqa: E402

st.set_page_config(page_title="凌泽：面向极地海洋学的科研智能体", page_icon="🌊", layout="wide")


# --------------------------------------------------------------------------- #
# 身份解析（cookie → session_state）
# --------------------------------------------------------------------------- #
def _persist_identity(identity_id: str) -> None:
    """持久化身份：JS 写 cookie（尽力而为，覆盖裸地址重开）+ URL 参数（可靠，刷新/历史重开）。"""
    import streamlit.components.v1 as components
    components.html(
        "<script>document.cookie='pol_identity=%s;max-age=31536000;path=/;SameSite=Lax';</script>" % identity_id,
        height=0,
    )
    st.query_params["pol_identity"] = identity_id


if "identity_id" not in st.session_state:
    ident = None
    try:
        ident = st.context.cookies.get("pol_identity")
    except Exception:
        ident = None
    if not (isinstance(ident, str) and identity.get_identity(ident)):
        qp = st.query_params.get("pol_identity")
        if isinstance(qp, str) and identity.get_identity(qp):
            ident = qp
    st.session_state["identity_id"] = (
        ident if (isinstance(ident, str) and identity.get_identity(ident)) else identity.DEFAULT_IDENTITY
    )


# --------------------------------------------------------------------------- #
# 侧栏：身份切换 + 管理
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("身份")
    ids = identity.identity_ids()
    if not ids:
        st.error("未找到 users.json 身份配置")
    else:
        id2display = {i: identity.display_name(i) for i in ids}
        current = st.session_state["identity_id"]
        if current not in ids:
            current = identity.DEFAULT_IDENTITY if identity.DEFAULT_IDENTITY in ids else ids[0]
            st.session_state["identity_id"] = current
        cur_display = id2display.get(current, current)
        is_cur_public = identity.is_public(current)
        st.markdown("当前：**%s** %s" % (cur_display, "（公用）" if is_cur_public else "（私有）"))

        sel = st.selectbox("切换身份", ids, index=ids.index(current),
                           format_func=lambda k: id2display.get(k, k))
        if sel != current:
            if identity.is_public(sel):
                st.session_state["identity_id"] = sel
                _persist_identity(sel)
                st.rerun()
            else:
                code = st.text_input("输入该身份的口令", type="password",
                                     value="", key="unlock_code")
                if st.button("确认切换", key="unlock_btn"):
                    if identity.check_passcode(sel, code):
                        st.session_state["identity_id"] = sel
                        _persist_identity(sel)
                        st.rerun()
                    else:
                        st.error("口令错误")

        if not is_cur_public:
            with st.expander("管理我的身份（显示名 / 口令）", expanded=False):
                new_display = st.text_input("显示名", value=cur_display, key="disp_inp")
                if st.button("保存显示名", key="disp_btn"):
                    err = identity.rename_identity(current, new_display)
                    if err:
                        st.error(err)
                    else:
                        st.success("已更新显示名")
                        st.rerun()
                new_code = st.text_input("新口令（仅数字/字母）", type="password", key="code_inp")
                if st.button("保存口令", key="code_btn"):
                    err = identity.set_passcode(current, new_code)
                    if err:
                        st.error(err)
                    else:
                        st.success("已更新口令")

    st.markdown("---")


pg = st.navigation(
    {
        "功能": [
            st.Page("pages/search.py", title="文献检索", icon=":material/manage_search:"),
            st.Page("pages/qa.py", title="问文献", icon="🔍", default=True),
            st.Page("pages/meeting.py", title="会议", icon="🎤"),
            st.Page("pages/weekly.py", title="本周精选", icon="⭐"),
            st.Page("pages/glossary.py", title="术语词典", icon="📖"),
            st.Page("pages/review.py", title="审稿", icon="🧾"),
        ]
    }
)
pg.run()
