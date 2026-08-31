# -*- coding: utf-8 -*-
"""凌泽研究知识库（M5-D 线）阶段 1：零 LLM 解析 summary 的 <要点> 五维。

从 database/NNNN_summary.txt 的 <要点> 段，抽取五维（英文 key）：
  一、涉及海区或坐标   -> regions
  二、使用数据         -> data
  三、使用算法         -> algorithms
  四、研究对象         -> objects
  六、研究对象时间范围 -> time_range
跳过「五、模型/算法关键参数」与「七、其他」。

产出 data/profile/raw_points.json，每篇一个条目：
  {"_meta": {统计}, "papers": {"0000": {"regions": [...], "data": [...], ...}, ...}}
缺 <要点> / 缺文件的篇目仍写空条目（五维均为空列表），保证「每篇一个条目」。

用法（脚本在 DSH 根目录，与 ref_snowball.py 同级）：
  python extract_profile.py --limit 50        # 抽样：解析前 50 篇并打印详细报告（默认不落盘）
  python extract_profile.py --limit 50 --out data/profile/raw_points.sample.json
  python extract_profile.py                   # 全量：解析全部并落盘 raw_points.json
  python extract_profile.py --ids 0000,0470   # 只处理指定编号
  python extract_profile.py --dry-run         # 只统计不落盘
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config  # noqa: E402

# ---- 五个目标维度（英文 key，与 §18.3 阶段 1 一致） ----
DIMENSIONS = ["regions", "data", "algorithms", "objects", "time_range"]
DIMENSION_CN = {
    "regions": "海区/坐标",
    "data": "数据",
    "algorithms": "算法",
    "objects": "对象",
    "time_range": "时间范围",
}

# 段标题行：中文数字 + 、 开头（如「一、涉及海区或坐标：」）
SECTION_RE = re.compile(r'^([一二三四五六七八九十]+)、[ ]*(.*?)[ ]*$')
# 子项行：阿拉伯数字 + . 、 ． ) 开头（如「1.阿蒙森海」「    1.南大洋」）
ITEM_RE = re.compile(r'^([0-9]+)[ ]*[.、．)][ ]*(.+?)[ ]*$')
# 空占位行（如「3.」「2、」等无内容编号），不并入上一项
EMPTY_NUM_RE = re.compile(r'^[0-9]+[.、．)]*$')

# 「不适用」类条目启发式（供阶段 2/3 归并时参考是否剔除/标记）
NA_MARKERS = (
    "不涉及", "未指定", "未提供", "无特定", "无具体", "不适用", "未给出", "暂无",
    "not available", "not applicable", "none", "n/a",
)


def classify_section(raw_title):
    """由段标题返回维度 key；参数/其他等返回 None（跳过）。"""
    t = (raw_title or "").strip()
    t = t.rstrip("：:")
    t = t.strip()
    # 去掉尾部括号说明，如「（如有）」
    t = re.sub(r'[（(][^（）()]*[)）]$', '', t).strip()
    t = t.rstrip("：:").strip()
    if not t:
        return None
    if "参数" in t or "其他" in t:
        return None
    if "时间" in t:
        return "time_range"
    if "海区" in t or "海域" in t or "区域" in t or "坐标" in t:
        return "regions"
    if "数据" in t:
        return "data"
    if "算法" in t:
        return "algorithms"
    if "对象" in t:
        return "objects"
    return None


def parse_key_points(points_text):
    """把 <要点> 段文本解析成 {dimension: [item, ...]}（跳过参数/其他）。"""
    out = {d: [] for d in DIMENSIONS}
    current_dim = None
    current_items = []
    for raw_line in points_text.splitlines():
        line = raw_line.strip()
        m = SECTION_RE.match(line)
        if m:
            if current_dim is not None and current_items:
                out[current_dim].extend(current_items)
            current_items = []
            dim = classify_section(m.group(2))
            current_dim = dim if dim in out else None
            continue
        if current_dim is None:
            continue
        im = ITEM_RE.match(line)
        if im:
            item = im.group(2).strip()
            if item:
                current_items.append(item)
            continue
        if line and current_items and not EMPTY_NUM_RE.match(line):
            # 子项换行续写：拼到上一项
            current_items[-1] = current_items[-1] + " " + line
    if current_dim is not None and current_items:
        out[current_dim].extend(current_items)
    return out


def extract_one(eid):
    """读取一篇 summary 并解析五维；无要点/无文件时返回带 error 的 dict。"""
    p = config.DATABASE_DIR / (str(eid) + "_summary.txt")
    if not p.exists():
        return {"error": "no_summary_file"}
    content = p.read_text(encoding="utf-8", errors="ignore")
    if "<要点>" not in content:
        return {"error": "no_keypoints"}
    points = content.split("<要点>", 1)[1]
    return parse_key_points(points)


def is_na(item):
    low = item.lower()
    return any(m in low for m in NA_MARKERS)


def run(ids):
    """对一组编号解析五维，返回 {_meta, papers}。每篇一个条目（缺要点也写空）。"""
    papers = {}
    no_keypoints = []
    errors = []
    for eid in ids:
        res = extract_one(eid)
        if "error" in res:
            papers[eid] = {d: [] for d in DIMENSIONS}
            if res["error"] == "no_keypoints":
                no_keypoints.append(eid)
            else:
                errors.append(eid)
        else:
            papers[eid] = res
    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(ids),
        "parsed": len(ids) - len(no_keypoints) - len(errors),
        "no_keypoints": no_keypoints,
        "errors": errors,
        "dimension_item_counts": {d: 0 for d in DIMENSIONS},
        "na_item_counts": {d: 0 for d in DIMENSIONS},
    }
    for eid in ids:
        for d in DIMENSIONS:
            items = papers[eid].get(d, [])
            meta["dimension_item_counts"][d] += len(items)
            meta["na_item_counts"][d] += sum(1 for it in items if is_na(it))
    return {"_meta": meta, "papers": papers}


def report(payload, detailed=False, sample_n=10):
    meta = payload["_meta"]
    papers = payload["papers"]
    print("=" * 60)
    print("M5 阶段 1 解析报告")
    print("总篇目 %d | 解析成功 %d | 缺 <要点> %d | 出错 %d" % (
        meta["total"], meta["parsed"], len(meta["no_keypoints"]), len(meta["errors"])))
    print("各维度条目数（含疑似「不适用」计数）：")
    for d in DIMENSIONS:
        print("  %-10s %5d 条（疑似不适用 %d 条）" % (
            DIMENSION_CN[d], meta["dimension_item_counts"][d], meta["na_item_counts"][d]))
    if meta["no_keypoints"]:
        print("缺 <要点> 的篇目：", ",".join(meta["no_keypoints"]))
    if meta["errors"]:
        print("出错篇目：", ",".join(meta["errors"]))
    if detailed:
        print("-" * 60)
        print("抽样明细（最多 %d 篇，按编号顺序）：" % sample_n)
        shown = 0
        for eid, dims in papers.items():
            if not any(dims.get(d) for d in DIMENSIONS):
                continue
            shown += 1
            if shown > sample_n:
                break
            print("【%s】" % eid)
            for d in DIMENSIONS:
                items = dims.get(d, [])
                if not items:
                    continue
                print("  %s:" % DIMENSION_CN[d])
                for it in items:
                    print("    - %s" % it)


def main():
    ap = argparse.ArgumentParser(description="凌泽研究知识库（M5-D）阶段 1 解析")
    ap.add_argument("--limit", type=int, default=None,
                    help="只处理前 N 篇（抽样看格式规整度；默认不落盘）")
    ap.add_argument("--ids", default=None, help="逗号分隔编号，只处理这些")
    ap.add_argument("--dry-run", action="store_true", help="只统计不落盘")
    ap.add_argument("--out", default=None,
                    help="输出路径（默认 data/profile/raw_points.json）")
    args = ap.parse_args()

    if args.ids:
        ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        ids = sorted(p.name.split("_summary")[0]
                     for p in config.DATABASE_DIR.glob("*_summary.txt"))
        if args.limit:
            ids = ids[: args.limit]

    payload = run(ids)
    report(payload, detailed=bool(args.limit), sample_n=10)

    should_write = (not args.dry_run) and (args.out is not None or args.limit is None)
    if should_write:
        out = Path(args.out) if args.out else config.PROFILE_DIR / "raw_points.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print("已写入：", out)


if __name__ == "__main__":
    main()
