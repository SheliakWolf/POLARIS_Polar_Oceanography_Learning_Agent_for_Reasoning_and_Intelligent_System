# -*- coding: utf-8 -*-
"""M5 交互式停用词筛选：按频次展示前 150（三列排版），输入编号剔除通用词，动态刷新。

读取 data/profile/dict_freq.json（由 m5_tokenize_dict.py 生成）。
停用词分维度持久化到 data/profile/dict_stopwords.json：{data/algorithms/objects: {tokens:[...]}}，
即「在 data 里删某词，不影响 objects/algorithms」。

交互命令（每轮显示当前维度前 150、三列，编号 1-150，剔除后立即刷新、后面的词自动补位）：
- 编号列表（如 3,17,29）  把对应编号的词加入「当前维度」停用词
- all                    把当前显示的全部加入「当前维度」停用词
- next / n               切到下一个维度（循环）
- prev / p               切回上一个维度
- list                   列出当前维度已剔除的词
- undo <词>              从「当前维度」停用词恢复某个词
- save / s               保存停用词
- q / quit               保存并退出

用法：
  python scripts/m5_filter_tokens.py                     # data -> algorithms -> objects
  python scripts/m5_filter_tokens.py --dims objects      # 只筛 objects
  python scripts/m5_filter_tokens.py --top 120           # 每轮显示前 120
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

FREQ_PATH = ROOT / "data" / "profile" / "dict_freq.json"
STOP_PATH = ROOT / "data" / "profile" / "dict_stopwords.json"
DIMS = ["data", "algorithms", "objects"]


def load_freq():
    return json.loads(FREQ_PATH.read_text(encoding="utf-8"))


def load_stop():
    """返回 {dim: set(tokens)}，分维度。"""
    out = {}
    if STOP_PATH.exists():
        d = json.loads(STOP_PATH.read_text(encoding="utf-8"))
        for dim, v in d.items():
            if dim == "updated_at" or not isinstance(v, dict):
                continue
            out[dim] = set(v.get("tokens", []))
    return out


def save_stop(stop):
    payload = {"updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    for dim in DIMS:
        payload[dim] = {"tokens": sorted(stop.get(dim, set()))}
    STOP_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def shown_words(dim, freq, stop, top):
    agg = Counter(freq.get(dim, {}))
    for w in stop.get(dim, set()):
        agg.pop(w, None)
    return [w for w, _ in agg.most_common(top)]


def disp_width(s):
    """显示宽度：CJK/全角记 2，ASCII 记 1，用于三列对齐。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)


def pad_disp(s, width):
    return s + " " * max(0, width - disp_width(s))


def show(dim, freq, stop, top):
    words = shown_words(dim, freq, stop, top)
    removed = len(stop.get(dim, set()))
    print("\n==== 维度 %s | 剩余唯一词 %d | 已剔除 %d ====" % (dim, len(freq.get(dim, {})) - removed, removed))
    ncol = 3
    colw = 32
    per = (len(words) + ncol - 1) // ncol
    for r in range(per):
        cells = []
        for c in range(ncol):
            idx = c * per + r
            if idx < len(words):
                w = words[idx]
                cells.append("%3d.%5d %s" % (idx + 1, freq[dim][w], w))
        print("  ".join(pad_disp(cell, colw) for cell in cells).rstrip())


def main():
    ap = argparse.ArgumentParser(description="M5 交互式停用词筛选")
    ap.add_argument("--dims", default="data,algorithms,objects")
    ap.add_argument("--top", type=int, default=150)
    args = ap.parse_args()
    dims = [d.strip() for d in args.dims.split(",") if d.strip()]
    freq = load_freq()
    stop = load_stop()
    idx = 0
    print("维度顺序：", " -> ".join(dims), "（next/prev 切换；停用词分维度独立）")
    while True:
        dim = dims[idx]
        show(dim, freq, stop, args.top)
        try:
            cmd = input("\n编号(逗号分隔) / all / next / prev / list / undo 词 / save / q：").strip()
        except (EOFError, KeyboardInterrupt):
            cmd = "q"
        if cmd in ("q", "quit"):
            save_stop(stop)
            print("已保存停用词，退出。")
            break
        if cmd in ("save", "s"):
            save_stop(stop)
            print("已保存停用词。")
            continue
        if cmd in ("next", "n"):
            idx = (idx + 1) % len(dims)
            continue
        if cmd in ("prev", "p"):
            idx = (idx - 1) % len(dims)
            continue
        if cmd == "list":
            removed_here = sorted(w for w in freq.get(dim, {}) if w in stop.get(dim, set()))
            print("本维度已剔除 %d 个：%s" % (len(removed_here), "、".join(removed_here)))
            continue
        if cmd.startswith("undo"):
            parts = cmd.split(None, 1)
            if len(parts) == 2:
                w = parts[1].strip()
                cur = stop.setdefault(dim, set())
                if w in cur:
                    cur.discard(w)
                    print("已恢复：", w)
                else:
                    print("本维度停用词里没有：", w)
            else:
                print("用法：undo <词>")
            continue
        if cmd == "all":
            words = shown_words(dim, freq, stop, args.top)
            stop.setdefault(dim, set()).update(words)
            print("已剔除当前显示的 %d 个。" % len(words))
            continue
        # 解析编号列表
        nums = []
        for p in cmd.replace("，", ",").split(","):
            p = p.strip()
            if p.isdigit():
                nums.append(int(p))
        if not nums:
            print("未识别输入，请输入编号（如 3,17,29）。")
            continue
        words = shown_words(dim, freq, stop, args.top)
        picked = []
        for n in sorted(set(nums), reverse=True):
            if 1 <= n <= len(words):
                picked.append(words[n - 1])
        if picked:
            stop.setdefault(dim, set()).update(picked)
            print("已剔除 %d 个：%s" % (len(picked), "、".join(picked)))
        else:
            print("编号超出范围，未剔除。")


if __name__ == "__main__":
    main()
