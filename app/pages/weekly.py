"""凌泽「本周精选」页面（M3）。

读 data/weekly/YYYYMMDD.json 渲染每周 3-7 篇推荐，附标题/期刊/DOI/一句话理由，
展开看摘要，可下载 PDF（复用 M1 组件）。支持切换历史周。
"""
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402
import config  # noqa: E402
import weekly  # noqa: E402

st.title("凌泽 · 本周精选")
st.caption("每周 AI 推荐 3-7 篇论文，附标题 / 期刊 / DOI / 一句话理由")


def list_weekly_files():
    """只取 YYYYMMDD.json（8 位数字名），排除 pushed_dois.json。"""
    files = [f for f in config.DATA_DIR.glob("weekly/*.json")
             if f.stem.isdigit() and len(f.stem) == 8]
    return sorted(files, reverse=True)


def read_pdf_bytes(path_str: str) -> bytes:
    with open(path_str, "rb") as f:
        return f.read()


files = list_weekly_files()
if not files:
    st.info("本周精选尚未生成。请先运行：python scripts/select_weekly.py")
    st.stop()

labels = [f.stem for f in files]
week = st.selectbox(
    "选择一期", labels, index=0,
    format_func=lambda s: f"{s[:4]}-{s[4:6]}-{s[6:]}",
)

data_path = config.DATA_DIR / "weekly" / f"{week}.json"
try:
    data = json.loads(data_path.read_text(encoding="utf-8"))
except Exception:
    st.error("读取精选结果失败：" + str(data_path))
    st.stop()

items = data.get("items", [])
theme = data.get("theme", "")
subtitle = f"精选 {len(items)} 篇"
if theme:
    subtitle += f" · 主题：{theme}"
st.subheader(f"{week} · {subtitle}")

if not items:
    st.info("本期暂无入选论文。")
    st.stop()

for item in items:
    eid = str(item.get("id", ""))
    title = item.get("title", "") or "（无标题）"
    journal = item.get("journal", "") or "期刊不详"
    year = item.get("year") or "年份不详"
    header = f"[{eid}] {title} · {journal} · {year}"
    with st.expander(header):
        if item.get("doi"):
            st.write("DOI: " + str(item["doi"]))
        if item.get("reason"):
            st.markdown("**推荐理由**：" + str(item["reason"]))
        st.markdown("**摘要**")
        st.write(weekly.read_summary_body(eid))
        pdf_path = config.PDF_DIR / f"{eid}.pdf"
        if pdf_path.exists():
            if config.PDF_BASE_URL:
                st.link_button(
                    "下载 PDF：" + f"{eid}.pdf",
                    url=config.PDF_BASE_URL.rstrip("/") + "/" + f"{eid}.pdf",
                    help="由静态文件服务器直接下发，速度快且稳定",
                )
            else:
                st.download_button(
                    "下载 PDF：" + f"{eid}.pdf",
                    data=read_pdf_bytes(str(pdf_path)),
                    file_name=f"{eid}.pdf",
                    key="weekly_pdf_" + eid,
                )
