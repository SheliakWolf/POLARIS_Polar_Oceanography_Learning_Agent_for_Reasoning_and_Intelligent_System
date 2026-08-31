"""凌泽「术语词典」页面（M4-A 线）。

独立 tab：搜 data/terms/name.json（海洋科技名词表，3117 条）。
- 子串匹配（§18.1）：中文直接（Chinese_Name / Definition 子串）、
  英文转小写 + 按逗号拆别名；不做拼音、不做容错拼写。
- 最多显示 10 条 + 剩余计数提示；英文别名合并一行；id 展示（方便 debug）。
- @st.cache_data 缓存 name.json（进程级共享）。
- 「随输入自动搜索」依赖 Streamlit 1.58 text_input 内置防抖，不自行实现 debounce。
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402
import config  # noqa: E402

MAX_SHOW = 10  # §18.1：最多显示 10 条


@st.cache_data(show_spinner="正在加载术语表…")
def load_terms():
    """读 name.json，返回处理后的术语列表（en_aliases 按逗号拆分）。"""
    import json
    with open(config.TERMS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for t in data:
        if not isinstance(t, dict):
            continue
        en = str(t.get("English_Name") or "").strip()
        aliases = [a.strip() for a in en.split(",") if a.strip()]
        out.append({
            "id": str(t.get("id") or "").strip(),
            "Chinese_Name": str(t.get("Chinese_Name") or "").strip(),
            "English_Name": en,
            "Definition": str(t.get("Definition") or "").strip(),
            "en_aliases": aliases,
        })
    return out


def search_terms(terms, query):
    """子串匹配（§18.1）。返回命中列表。

    匹配域：
    - 中文：Chinese_Name / Definition 子串
    - 英文：query 小写后是任一英文别名（小写）的子串
    排序：名称命中（Chinese_Name / English_Name）优先于仅定义命中，组内保持原顺序。
    """
    q = (query or "").strip().lower()
    if not q:
        return []
    name_hit = []
    defn_hit = []
    for t in terms:
        zh = (t["Chinese_Name"] or "").lower()
        if q in zh or any(q in a.lower() for a in t["en_aliases"]):
            name_hit.append(t)
        elif q in (t["Definition"] or "").lower():
            defn_hit.append(t)
    return name_hit + defn_hit


st.title("凌泽 · 术语词典")
st.caption("海洋科技名词表（name.json）—— 输入中文或英文关键词即时搜索")

terms = load_terms()
st.caption("共 %d 条术语" % len(terms))

query = st.text_input(
    "搜索术语（中文或英文）",
    placeholder="如：海冰 / sea ice / ACC / 南极绕极流",
    label_visibility="collapsed",
)

if query.strip():
    hits = search_terms(terms, query)
    total = len(hits)
    if not hits:
        st.info("未找到包含「%s」的术语。" % query.strip())
    else:
        if total > MAX_SHOW:
            st.warning("共 %d 条匹配，仅显示前 %d 条。" % (total, MAX_SHOW))
        for t in hits[:MAX_SHOW]:
            _en = t["English_Name"] or "（无英文名）"
            _line = "**%s** · %s · %s" % (t["id"], t["Chinese_Name"], _en)
            with st.container(border=True):
                st.markdown(_line)
                if t["Definition"]:
                    st.write(t["Definition"])
else:
    st.info("输入关键词开始搜索；支持中文子串与英文别名（逗号分隔的多个英文名均参与匹配）。")
