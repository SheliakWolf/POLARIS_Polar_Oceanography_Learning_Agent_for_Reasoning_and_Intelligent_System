# -*- coding: utf-8 -*-
"""M6 审稿 - 解析层：MinerU API 封装，把上传的 PDF 稿件解析成 ReviewDoc。

与 catalog 完全隔离：只读写 data/reviews/ 下的目录，不 import catalog、不写 catalog.json。

MinerU API v4 流程（https://mineru.net/apiManage/docs）：
  1. POST /file-urls/batch    files=[{name, is_ocr}] -> batch_id + file_urls（OSS 预签名 URL，24h 有效）
  2. PUT file_urls[0]（无 Content-Type，body=文件二进制）
  3. 轮询 GET /extract-results/batch/{batch_id} -> state + full_zip_url
  4. 下载 full_zip_url -> 解压 -> full.md + images/ + content_list*.json + layout.json + model.json

用法：
  doc = parse_pdf(pdf_path, out_dir)   # out_dir 通常为 data/reviews/{review_id}/
"""
from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import requests

import config

MODEL_VERSION = "vlm"      # MinerU 推荐：pipeline(默认)/vlm(推荐)/MinerU-HTML
DEFAULT_LANGUAGE = "en"    # 学术论文英文为主；MinerU language 参数
DEFAULT_IS_OCR = False     # 数字版文件无需 OCR（更快）；扫描版 PDF 需 True
# MinerU 支持的输入格式（files[].name 需带正确扩展名）
SUPPORTED_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".ppt", ".pptx",
    ".png", ".jpg", ".jpeg", ".jp2", ".webp", ".gif", ".bmp", ".html",
}
# 直接文本格式（绕过 MinerU，原样读取作者原文，避免 OCR/布局噪声）
PLAIN_TEXT_EXTENSIONS = {".md", ".markdown", ".txt"}
# 校对模式（E）允许的输入：docx 直接抽取 + md/txt 纯文本，绝不经 OCR
PROOFREAD_EXTENSIONS = {".docx", ".md", ".markdown", ".txt"}
POLL_INTERVAL = 5          # 轮询间隔（秒）
POLL_TIMEOUT = 600         # 轮询总超时（秒，10 分钟）
MAX_INPUT_TOKENS = 256_000  # 单篇最大输入 token 上限（决策点 6）


@dataclass
class ReviewDoc:
    """一篇稿件解析后的产物。"""
    md_text: str = ""
    md_path: Path = field(default_factory=Path)
    images_dir: Path = field(default_factory=Path)
    image_paths: List[Path] = field(default_factory=list)
    content_list: Optional[List[Any]] = None
    layout: Optional[Any] = None
    model_json: Optional[Dict[str, Any]] = None
    origin_pdf: Path = field(default_factory=Path)
    page_count: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 配置与请求
# --------------------------------------------------------------------------- #
def _mineru_config() -> Dict[str, Any]:
    with open(config.KEYS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    for e in data:
        if e.get("name") == "MinerU":
            return e
    raise RuntimeError("keys.json 缺少 MinerU 条目")


def mineru_token() -> str:
    return _mineru_config()["key"]


def _headers() -> Dict[str, str]:
    return {
        "Authorization": "Bearer " + mineru_token(),
        "Content-Type": "application/json",
    }


# --------------------------------------------------------------------------- #
# 流程四步
# --------------------------------------------------------------------------- #
def apply_upload_url(filename: str, is_ocr: bool = DEFAULT_IS_OCR,
                     language: str = DEFAULT_LANGUAGE,
                     model_version: str = MODEL_VERSION) -> Tuple[str, List[str]]:
    """申请 OSS 预签名上传 URL，返回 (batch_id, file_urls)。"""
    url = _mineru_config()["base_url"] + "/file-urls/batch"
    body = {
        "files": [{"name": filename, "is_ocr": is_ocr}],
        "model_version": model_version,
        "language": language,
        "enable_formula": True,
        "enable_table": True,
    }
    r = requests.post(url, headers=_headers(), json=body, timeout=120)
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError("MinerU 申请上传 URL 失败: code=%s msg=%s" % (j.get("code"), j.get("msg")))
    data = j["data"]
    return data["batch_id"], data["file_urls"]


def upload_file(file_url: str, pdf_path: Path) -> None:
    """PUT 上传文件到预签名 URL（无 Content-Type）。"""
    with open(pdf_path, "rb") as f:
        r = requests.put(file_url, data=f, timeout=900)
    if r.status_code not in (200, 201):
        raise RuntimeError("MinerU 上传失败: HTTP %s" % r.status_code)


def poll_result(batch_id: str, timeout: int = POLL_TIMEOUT,
                interval: int = POLL_INTERVAL) -> Dict[str, Any]:
    """轮询批处理结果，返回 extract_result[0]（含 state/full_zip_url/err_msg）。"""
    url = _mineru_config()["base_url"] + "/extract-results/batch/" + batch_id
    deadline = time.time() + timeout
    while True:
        r = requests.get(url, headers=_headers(), timeout=120)
        j = r.json()
        if j.get("code") != 0:
            raise RuntimeError("MinerU 查询失败: code=%s msg=%s" % (j.get("code"), j.get("msg")))
        results = (j.get("data") or {}).get("extract_result") or []
        res = results[0] if results else {}
        state = res.get("state")
        if state in ("done", "failed"):
            return res
        if time.time() > deadline:
            raise TimeoutError("MinerU 解析超时（%ds），state=%s" % (timeout, state))
        time.sleep(interval)


def download_and_extract(zip_url: str, out_dir: Path) -> None:
    """下载结果 zip 并解压到 out_dir。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(zip_url, timeout=900)
    if r.status_code != 200:
        raise RuntimeError("MinerU 结果下载失败: HTTP %s" % r.status_code)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall(out_dir)


# --------------------------------------------------------------------------- #
# 组装
# --------------------------------------------------------------------------- #
def _assemble(out_dir: Path, meta: Dict[str, Any]) -> ReviewDoc:
    """从解压目录组装 ReviewDoc。"""
    doc = ReviewDoc()
    doc.meta = meta

    md_path = out_dir / "full.md"
    if md_path.exists():
        doc.md_path = md_path
        doc.md_text = md_path.read_text(encoding="utf-8", errors="ignore")

    images_dir = out_dir / "images"
    doc.images_dir = images_dir
    if images_dir.exists():
        doc.image_paths = sorted(images_dir.glob("*.*"))

    cl_v2 = sorted(out_dir.glob("*_content_list_v2.json"))
    cl = sorted(out_dir.glob("*_content_list.json"))
    cl_path = cl_v2[0] if cl_v2 else (cl[0] if cl else None)
    if cl_path:
        try:
            doc.content_list = json.loads(cl_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            doc.content_list = None

    layout_path = out_dir / "layout.json"
    if layout_path.exists():
        try:
            doc.layout = json.loads(layout_path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(doc.layout, list):
                doc.page_count = len(doc.layout)
        except Exception:
            doc.layout = None

    model_paths = sorted(out_dir.glob("*_model.json"))
    if model_paths:
        try:
            doc.model_json = json.loads(model_paths[0].read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            doc.model_json = None

    origin = sorted(out_dir.glob("*_origin.*"))
    if origin:
        doc.origin_pdf = origin[0]

    return doc


# --------------------------------------------------------------------------- #
# 直接文本解析（绕过 MinerU）：md/txt 原样读取 + docx 直接抽取文本层
# --------------------------------------------------------------------------- #
def _clean_control(text: str) -> str:
    """过滤控制字符（保留制表/换行/回车），避免 read 判为二进制。"""
    return "".join(ch for ch in text if ord(ch) in (9, 10, 13) or ord(ch) >= 32)


def _read_text_auto(path: Path) -> str:
    """按 BOM → utf-8 → gb18030 → latin-1 逐级探测解码（中文 Windows 的 txt 常为 ANSI/GBK）。"""
    raw = path.read_bytes()
    if raw.startswith(bytes([0xff, 0xfe])) or raw.startswith(bytes([0xfe, 0xff])):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _assemble_text_doc(out_dir: Path, md_text: str, meta: Dict[str, Any],
                       origin_path: Path) -> ReviewDoc:
    """组装直接文本 ReviewDoc（无图片、无页码）。"""
    doc = ReviewDoc()
    doc.md_text = md_text
    doc.md_path = out_dir / "full.md"
    doc.images_dir = out_dir / "images"
    doc.image_paths = []
    doc.content_list = None
    doc.layout = None
    doc.model_json = None
    doc.origin_pdf = origin_path
    doc.page_count = 0
    doc.meta = meta
    return doc


def parse_plain_text(text_path: Path, out_dir: Path) -> ReviewDoc:
    """md/txt/markdown 直接读取为 ReviewDoc，不经过 MinerU。"""
    text_path = Path(text_path)
    t0 = time.time()
    text = _clean_control(_read_text_auto(text_path))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full.md").write_text(text, encoding="utf-8")
    meta = {
        "parsed_by": "direct_text",
        "input_format": text_path.suffix.lower().lstrip(".") or "txt",
        "filename": text_path.name,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return _assemble_text_doc(out_dir, text, meta, text_path)


def _walk_block_text(el) -> str:
    """按文档顺序抽取一个 XML 元素内的所有文本节点，公式对象以〈〉包裹还原其符号。

    Word 中以公式对象（OMML，m:oMath / m:oMathPara）插入的符号/数字不在 w:t 里，python-docx 的
    Paragraph.text 会整段丢弃它们，导致「其中，为频率，为科氏参量…」这类「变量缺失」误报。
    这里改为：普通文本（w:t）原样抽取，公式（m:t）抽取后用〈〉包裹（如〈ω〉、〈0.34Sv〉），
    既还原符号让句子完整，又让模型能识别出这是公式内容、按「只查文本」规则跳过。
    """
    out = []

    def walk(node):
        for child in node:
            tag = child.tag.split("}")[-1]
            if tag in ("oMath", "oMathPara"):
                mt = "".join(t.text or "" for t in child.iter() if t.tag.split("}")[-1] == "t")
                out.append("⟨" + mt + "⟩")
            elif tag == "t":
                if child.text:
                    out.append(child.text)
            elif tag == "tab":
                out.append(chr(9))
            elif tag in ("br", "cr"):
                out.append(chr(10))
            else:
                walk(child)

    walk(el)
    return "".join(out)


def _extract_docx_text(path: Path) -> str:
    """用 python-docx 抽取 docx 正文文本层（段落 + 表格 + 公式，保持顺序），不经 MinerU/OCR。"""
    import docx  # 惰性导入：审稿（A-D）不依赖 python-docx
    from docx.table import Table

    d = docx.Document(str(path))
    parts = []
    for block in d.element.body.iterchildren():
        tag = block.tag.split("}")[-1]
        if tag == "sectPr":
            continue
        if tag == "tbl":
            for row in Table(block, d).rows:
                parts.append(" | ".join(_walk_block_text(c._tc) for c in row.cells))
        else:
            # w:p 段落 / m:oMathPara 显示公式 / 其它块级元素：按文档顺序抽取文本（含公式符号）
            parts.append(_walk_block_text(block))
    return _clean_control(chr(10).join(parts))


def parse_docx_text(docx_path: Path, out_dir: Path) -> ReviewDoc:
    """docx 直接抽取文本层为 ReviewDoc（校对模式专用，避免 MinerU 布局噪声）。"""
    docx_path = Path(docx_path)
    if docx_path.suffix.lower() != ".docx":
        raise ValueError("parse_docx_text 仅支持 .docx，收到: %s" % docx_path.suffix)
    t0 = time.time()
    text = _extract_docx_text(docx_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full.md").write_text(text, encoding="utf-8")
    meta = {
        "parsed_by": "direct_text",
        "input_format": "docx",
        "filename": docx_path.name,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return _assemble_text_doc(out_dir, text, meta, docx_path)


def parse_proofread(path: Path, out_dir: Path) -> ReviewDoc:
    """校对模式（E）专用入口：只收 docx/md/txt，绕过 MinerU/OCR，硬性隔离 OCR 噪声。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return parse_docx_text(path, out_dir)
    if suffix in PLAIN_TEXT_EXTENSIONS:
        return parse_plain_text(path, out_dir)
    raise ValueError("校对模式仅支持 docx / md / txt（避免 OCR 引入噪声），不支持: %s" % suffix)


def parse_pdf(pdf_path: Path, out_dir: Path, is_ocr: bool = DEFAULT_IS_OCR,
              language: str = DEFAULT_LANGUAGE,
              model_version: str = MODEL_VERSION) -> ReviewDoc:
    """完整流程：申请 URL -> 上传 -> 轮询 -> 下载解压 -> 组装 ReviewDoc。

    支持 PDF / doc / docx / ppt / pptx / 图片 / html（MinerU 原生支持）；md / txt / markdown 直接读取（绕过 MinerU）。
    docx/doc 为电子文档，is_ocr 恒无效（仅对 PDF 图片型生效）；中文稿件请传 language="ch"。
    """
    pdf_path = Path(pdf_path)
    if pdf_path.suffix.lower() in PLAIN_TEXT_EXTENSIONS:
        # md/txt/markdown 直接读取，不走 MinerU
        return parse_plain_text(pdf_path, out_dir)
    if pdf_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("不支持的稿件格式: %s（支持 %s）"
                         % (pdf_path.suffix, ", ".join(sorted(SUPPORTED_EXTENSIONS))))
    t0 = time.time()
    filename = pdf_path.name
    batch_id, file_urls = apply_upload_url(filename, is_ocr=is_ocr,
                                           language=language, model_version=model_version)
    upload_file(file_urls[0], pdf_path)
    res = poll_result(batch_id)
    if res.get("state") == "failed":
        raise RuntimeError("MinerU 解析失败: %s" % res.get("err_msg"))
    zip_url = res.get("full_zip_url")
    if not zip_url:
        raise RuntimeError("MinerU 结果缺少 full_zip_url")
    download_and_extract(zip_url, out_dir)
    meta = {
        "batch_id": batch_id,
        "filename": filename,
        "is_ocr": is_ocr,
        "language": language,
        "model_version": model_version,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return _assemble(out_dir, meta)


# 语义更清晰的别名（docx/doc 等非 PDF 稿件走同一流程）
parse_document = parse_pdf


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="MinerU 解析单篇 PDF 到指定目录")
    ap.add_argument("pdf")
    ap.add_argument("out_dir")
    ap.add_argument("--ocr", action="store_true", help="启用 OCR（扫描版 PDF）")
    args = ap.parse_args()
    doc = parse_pdf(Path(args.pdf), Path(args.out_dir), is_ocr=args.ocr)
    print("md chars:", len(doc.md_text))
    print("images:", len(doc.image_paths))
    print("pages:", doc.page_count)
    print("meta:", json.dumps(doc.meta, ensure_ascii=False))
