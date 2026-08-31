# -*- coding: utf-8 -*-
"""M5 分词重做：用 jieba 对 data/algorithms/objects 三维做分词频次统计。

背景：旧的无依赖分词器（_m5_tokenize.py）只命中 name.json 领域词典、未命中即跳过，
覆盖不全。本脚本改用 jieba（base 环境已装 0.42.1）：
- 用 name.json 的 Chinese_Name 作为自定义词典（高词频），保证极地术语整词命中；
- 词典未覆盖的通用词/新词由 jieba 自带词典 + HMM 新词发现补齐；
- 英文缩写、连字符串、数字串独立成 token。

产出：data/profile/jieba_freq.json = {dim: {token: count, ...}, "_meta": {...}}
（全量频次，供交互式筛选脚本 m5_filter_tokens.py 与后续骨架推导使用）

用法：
  python scripts/m5_tokenize_jieba.py                 # 三维全跑，各打印前 50
  python scripts/m5_tokenize_jieba.py --dims objects  # 只跑单维
  python scripts/m5_tokenize_jieba.py --top 60        # 打印前 60
"""
import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import jieba

DIMS = ["data", "algorithms", "objects"]

# 最小英文停用词：学术文本里几乎必现、无信息量（其余通用词交给交互式筛选）
EN_STOP = {
    "et", "al", "and", "the", "of", "for", "with", "using", "from",
    "to", "in", "by", "on", "vs", "via", "based", "an", "a", "or", "as", "are", "is",
}


def build_jieba_dict():
    """把 name.json 的 Chinese_Name 加进 jieba 自定义词典，保证术语整词命中。"""
    terms = json.loads((ROOT / "data" / "terms" / "name.json").read_text(encoding="utf-8"))
    n = 0
    for t in terms:
        if not isinstance(t, dict):
            continue
        cn = str(t.get("Chinese_Name", "")).strip()
        if len(cn) >= 2:
            jieba.add_word(cn, freq=100000)
            n += 1
    print("已加载领域词典 %d 词" % n)


def clean_token(tok):
    """返回清洗后的 token，或 None（应丢弃）。"""
    t = tok.strip()
    if not t:
        return None
    if re.fullmatch(r"[\W_]+", t):               # 纯标点/空白
        return None
    if re.fullmatch(r"\d+", t):                  # 纯数字
        return None
    if re.fullmatch(r"[\d.\-+%/°℃]+", t):        # 数值/年份区间/分辨率/单位噪声
        return None
    if len(t) < 2:                               # 单字符（中文单字或英文单字母）
        return None
    if re.fullmatch(r"[A-Za-z0-9.\-+_/]+", t):   # 英文/字母数字串统一小写
        t = t.lower()
        if t in EN_STOP:
            return None
    return t


def tokenize_item(item):
    toks = Counter()
    for seg in jieba.cut(item):
        w = clean_token(seg)
        if w:
            toks[w] += 1
    return toks


def main():
    ap = argparse.ArgumentParser(description="M5 jieba 分词频次统计")
    ap.add_argument("--dims", default=",".join(DIMS), help="逗号分隔维度")
    ap.add_argument("--top", type=int, default=50, help="打印前 N 词")
    args = ap.parse_args()
    dims = [d.strip() for d in args.dims.split(",") if d.strip()]

    build_jieba_dict()
    raw = json.loads((ROOT / "data" / "profile" / "raw_points.json").read_text(encoding="utf-8"))
    papers = raw["papers"]

    freq = {"_meta": {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "jieba",
        "dims": dims,
    }}
    for d in dims:
        agg = Counter()
        for eid, rec in papers.items():
            for it in rec.get(d, []):
                agg.update(tokenize_item(it))
        freq[d] = dict(agg)
        print("==== DIM %s | 唯一 token %d | 总词频 %d ====" % (d, len(agg), sum(agg.values())))
        for w, c in agg.most_common(args.top):
            print("  %6d  %s" % (c, w))
        print()

    out = ROOT / "data" / "profile" / "jieba_freq.json"
    out.write_text(json.dumps(freq, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写入：", out)


if __name__ == "__main__":
    main()
