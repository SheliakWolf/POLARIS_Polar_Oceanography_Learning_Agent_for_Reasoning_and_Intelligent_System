"""凌泽全局配置与目录约定。

所有路径相对凌泽根目录（开发期为本 DSH/ 目录，服务器上为部署根）。
"""
import json
import os
from pathlib import Path

# ---- 目录约定（服务器端布局） ----
ROOT_DIR = Path(__file__).resolve().parent          # DSH/ 或部署根
DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "pdf"                          # 论文 PDF
DATABASE_DIR = DATA_DIR / "database"                # 文献库：NNNN_md.txt / NNNN_summary.txt
MEETINGS_DIR = DATA_DIR / "meetings"                # 纪要库：YYYYMMDD/
CHAT_DIR = DATA_DIR / "chat"                        # 对话历史：{session_id}.json
TERMS_DIR = DATA_DIR / "terms"                      # 术语表 name.json
ARCHIVE_DIR = DATA_DIR / "archive"                  # API 全量存档
IMAGES_DIR = DATA_DIR / "images"                    # OCR 中间图片（过程文件，step3 后删）
INDEX_DIR = DATA_DIR / "index"                      # FAISS 索引
REFS_DIR = DATA_DIR / "refs"                        # 引文雪球（M4）：top_references.json + pending.json
PROFILE_DIR = DATA_DIR / "profile"                  # 研究知识库（M5）：raw_points/vocab/regions/papers_profile.json
REVIEWS_DIR = DATA_DIR / "reviews"                  # 审稿（M6）：{review_id}/ 下稿件+解析+报告，与 catalog 完全隔离
LOGS_DIR = ROOT_DIR / "logs"

CATALOG_PATH = DATA_DIR / "catalog.json"
KEYS_PATH = ROOT_DIR / "keys.json"
USERS_PATH = ROOT_DIR / "users.json"      # 多身份配置（gitignored，与 keys.json 同性质）
TERMS_PATH = TERMS_DIR / "name.json"
REVIEW_PROMPTS_PATH = DATA_DIR / "review_prompts.json"   # 审稿提示词外置（M6：期刊档次锚点）

# PDF 静态下载基址（如 http://<服务器IP>:2029）；为空则用 st.download_button 内嵌字节。
# 由环境变量 POLARIS_PDF_BASE_URL 注入，避免把服务器 IP 写进仓库。
PDF_BASE_URL = os.environ.get("POLARIS_PDF_BASE_URL", "")

# 会议转写实时推送（拾音脚本内嵌推送，方案 2）。由环境变量注入，HOST 为空则不推送。
MEETING_PUSH_HOST = os.environ.get("POLARIS_MEETING_HOST", "")          # 如 <服务器IP>
MEETING_PUSH_USER = os.environ.get("POLARIS_MEETING_USER", "polaris")
MEETING_PUSH_PASSWORD = os.environ.get("POLARIS_MEETING_PASSWORD", "")  # 密码认证
MEETING_PUSH_KEY = os.environ.get("POLARIS_MEETING_KEY", "")            # 密钥认证（优先）
MEETING_PUSH_REMOTE = os.environ.get("POLARIS_MEETING_REMOTE", "~/POLARIS/data/meetings")

# ---- 状态机（catalog 条目 status 字段） ----
STATUS_PENDING_DOWNLOAD = "pending_download"   # 已判定待下载
STATUS_DOWNLOADED = "downloaded"               # 已下载、待转 md
STATUS_INGESTED = "ingested"                   # 已转 md，未总结
STATUS_SUMMARIZED = "summarized"               # 已总结
STATUS_RECOMMENDED = "recommended"             # 本周精选
STATUS_METADATA_ONLY = "metadata_only"         # 仅元数据（继承自 metadata_v3，无文件）
STATUSES = (
    STATUS_PENDING_DOWNLOAD,
    STATUS_DOWNLOADED,
    STATUS_INGESTED,
    STATUS_SUMMARIZED,
    STATUS_RECOMMENDED,
    STATUS_METADATA_ONLY,
)

# ---- 元信息来源（meta_origin 字段） ----
META_ORIGIN_METADATA_V3 = "metadata_v3"   # 老文献，继承自 metadata_v3.json
META_ORIGIN_CROSSREF = "crossref"         # 新文献，来自 Crossref API
META_ORIGIN_MANUAL = "manual"             # 人工补录

# ---- 来源（source 字段） ----
SOURCE_LEGACY = "legacy"                 # 历史存量
SOURCE_WEEKLY = "weekly"                 # 周更流水线
SOURCE_MANUAL = "manual"                 # 手动入库
SOURCE_REF_SNOWBALL = "ref_snowball"     # 引文雪球


def ensure_dirs():
    for d in (DATA_DIR, PDF_DIR, DATABASE_DIR, MEETINGS_DIR, CHAT_DIR,
              TERMS_DIR, ARCHIVE_DIR, IMAGES_DIR, INDEX_DIR, REFS_DIR,
              PROFILE_DIR, REVIEWS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def crossref_mailto() -> str:
    """从 keys.json 读 Crossref 条目的 mailto 字段（Crossref 礼貌邮箱）；缺失回退占位符。"""
    try:
        with open(KEYS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data:
            if entry.get("name") == "Crossref":
                mailto = (entry.get("mailto") or "").strip()
                if mailto:
                    return mailto
    except Exception:
        pass
    return "your_email@example.com"
