# -*- coding: utf-8 -*-
"""M6 审稿命令行：解析 PDF + 六维度评审。

用法（在 DSH 根目录，与 ref_snowball.py 同级）：
  python scripts/review_cli.py /path/to/manuscript.pdf                  # A 预审
  python scripts/review_cli.py /path/to/manuscript.docx --strength B    # B 辅助审稿（Word 也行）
  python scripts/review_cli.py /path/to/manuscript.pdf --ocr            # 扫描版 PDF 开 OCR
  python scripts/review_cli.py /path/to/manuscript.docx --language ch   # 中文文档
  python scripts/review_cli.py /path/to/manuscript.pdf --no-captions    # 跳过图注
  python scripts/review_cli.py /path/to/manuscript.pdf --strength B --tier open   # B 审稿 + 对标综合开放刊
  python scripts/review_cli.py /path/to/manuscript.docx --strength E     # E 校对（仅 docx/md/txt，直接取文本）

审稿数据全部落在 data/reviews/{review_id}/ 下，与 catalog 完全隔离。
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402
import review  # noqa: E402
import review_parse  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="凌泽审稿：MinerU 解析 + 六维度评审")
    ap.add_argument("file", help="待审稿件路径（PDF / Word / 图片）")
    ap.add_argument("--strength", choices=["A", "B", "C1", "C2", "C3", "D", "E"], default="A",
                    help="标准：A 预审 / B 辅助审稿 / C1 学士论文 / C2 硕士论文 / C3 博士论文 / D 课程论文 / E 校对（仅 docx/md/txt）")
    ap.add_argument("--language", choices=["ch", "en"], default="ch",
                    help="文档语言：ch 中文 / en 英文（默认 ch）")
    ap.add_argument("--ocr", action="store_true", help="启用 OCR（扫描版 PDF）")
    ap.add_argument("--no-captions", action="store_true", help="跳过图注环节")
    ap.add_argument("--tier", choices=["nature", "nature_sub", "flagship", "open"], default=None,
                    help="目标期刊档次（仅 A/B 生效；nature=Nature正刊 / nature_sub=Nature子刊 / flagship=领域旗舰(默认) / open=综合开放刊）")
    ap.add_argument("--out", default=None, help="输出目录（默认 data/reviews/{review_id}/）")
    args = ap.parse_args()

    config.ensure_dirs()
    src = Path(args.file)
    if not src.exists():
        print("稿件不存在:", src)
        return 1

    review_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else (config.REVIEWS_DIR / review_id)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, out / ("source" + src.suffix.lower()))

    if args.strength == "E":
        if src.suffix.lower() not in (".docx", ".md", ".markdown", ".txt"):
            print("校对模式（E）仅支持 docx / md / txt（避免 OCR 噪声），不支持:", src.suffix.lower())
            return 1
        print("=== 解析稿件（直接取文本，未经 OCR）===")
        doc = review_parse.parse_proofread(src, out)
        print("md 字符数:", len(doc.md_text), "| 来源:", doc.meta.get("input_format"))
    else:
        print("=== 解析稿件（MinerU API）===")
        doc = review_parse.parse_pdf(src, out, is_ocr=args.ocr, language=args.language)
        print("md 字符数:", len(doc.md_text), "| 图片:", len(doc.image_paths),
              "| 页数:", doc.page_count, "| 耗时:", doc.meta.get("elapsed_sec"), "s")

    print("=== 评审（标准 %s = %s）===" % (args.strength, review.STANDARDS[args.strength]["cn"]))
    report = review.run_review(doc, strength=args.strength, review_dir=out,
                               with_captions=not args.no_captions,
                               target_tier=args.tier or review.DEFAULT_JOURNAL_TIER)

    print("=== 完成 ===")
    print("报告:", out / "report.md")
    print("注入风险:", report["any_injection_alert"])
    if args.strength == "E":
        print("=== 校对统计（E 只检查文本，不检查公式/图/表）===")
        final = report["final_synthesis"] or {}
        counts = final.get("issue_counts") or {}
        print("前后矛盾:", len(final.get("contradiction_issues") or []))
        print("拼写 / 文字规范:", len(final.get("spelling_issues") or []))
        print("主要问题 (Major):", counts.get("major", 0))
        print("次要问题 (Minor):", counts.get("minor", 0))
        print("备注 (Note):", counts.get("note", 0))
        print("总问题数 (Major+Minor):", counts.get("total", counts.get("major", 0) + counts.get("minor", 0)))
    else:
        meta = report["meta_reasoning"]
        print("总体评价:", (meta.get("overall_assessment") or "")[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
