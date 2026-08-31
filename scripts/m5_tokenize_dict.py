# -*- coding: utf-8 -*-
"""M5 分词（方案 A）：领域词典最长匹配 + 未命中段 3-8 字 ngram 兜底。

背景：jieba 会把长术语拆散（混合层深度 -> 混合/层/深度），已弃用。
本脚本纯标准库，polaris 环境直接跑：
- 词典两层：name.json 的 Chinese_Name（领域术语整词）+ AUX（方法/数据/实体/变量/通用词）；
- 中文段做正向最长匹配（整词），未命中段用 3-8 字 ngram 兜底（发现词典外新词）；
- 英文/缩写整串（连续字母数字串）计数，统一小写；
- ngram 子串去重：3-8 字 ngram 里被更长词完整包含、且词频不超过更长词的纯碎片自动并入。

产出：data/profile/dict_freq.json = {dim: {token: count}, "_meta": {...}}
用法：
  python scripts/m5_tokenize_dict.py                 # 三维全跑，各打印前 50
  python scripts/m5_tokenize_dict.py --dims objects  # 只跑单维
  python scripts/m5_tokenize_dict.py --top 60        # 打印前 60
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

DIMS = ["data", "algorithms", "objects"]
NGRAM_MIN = 3
NGRAM_MAX = 8

# 最小英文停用词（学术文本必现、无信息量；其余通用词交给交互式筛选）
EN_STOP = {
    "et", "al", "and", "the", "of", "for", "with", "using", "from", "to", "in",
    "by", "on", "vs", "via", "based", "an", "a", "or", "as", "are", "is", "at",
    "into", "during", "between", "over", "under", "al.", "et.", "e.g.", "i.e.", "etc.",
}

# 辅助词表：方法 / 数据来源 / 实体 / 变量 / 通用词（词典外补充，整词匹配用）。
# 注意：2 字通用词也必须列在这里，否则会被 3-8 字 ngram 漏掉。
AUX = [
    # —— 通用 / 描述（待交互剔除）——
    "数据", "数据集", "资料", "分析", "观测", "实测", "模型", "模式", "方法", "算法",
    "计算", "模拟", "输出", "结果", "研究", "实验", "平均", "小时", "历史", "记录",
    "产品", "网格", "现场", "变化", "异常", "表面", "范围", "事件", "上层", "面积",
    "特征", "分布", "趋势", "影响", "作用", "关系", "过程", "机制", "背景", "条件",
    "程度", "基于", "用于", "采用", "进行", "利用", "通过", "根据", "包括", "其中",
    "以及", "对应", "不同", "主要", "显著", "明显", "相关", "统计", "检验", "参数",
    "函数", "方程", "公式", "阈值", "时间", "空间", "尺度", "方案", "估算", "追踪",
    "积分", "平衡", "校正", "拟合", "插值", "分解", "重构", "降维", "滤波", "平滑",
    "估计", "预测", "建模", "参数化", "耦合", "求解", "迭代", "优化", "训练", "学习",
    # —— 方法家族 ——
    "回归", "聚类", "分类", "同化", "反演", "正交", "主成分", "经验正交", "经验正交函数",
    "最小二乘", "最小二乘法", "滑动平均", "滞后相关", "合成分析", "显著性检验", "显著性分析",
    "趋势检验", "相关分析", "回归分析", "聚类分析", "模态分解", "经验模态", "奇异值",
    "最大协方差", "小波", "傅里叶", "卡尔曼", "变分", "数据同化", "随机森林", "支持向量",
    "决策树", "神经网络", "谱分析", "功率谱", "频谱", "频谱分析", "线性回归", "多元回归",
    "逐步回归", "自相关", "互相关", "均值", "中位数", "标准差", "方差", "偏差", "误差",
    # —— 数据来源 / 平台 ——
    "遥感", "卫星", "再分析", "再分析资料", "浮标", "剖面", "站位", "航次", "锚系", "潜标",
    "采样", "地形", "水深", "验潮", "潮汐", "沉积", "同位素", "指数", "强迫", "高度计",
    "测高", "散射计", "辐射计", "被动微波", "红外", "可见光", "海流计", "温盐深", "温盐",
    "浮标数据", "剖面数据", "探空", "雷达", "声学", "漂流", "验潮站",
    # —— 实体 / 变量 ——
    "海洋", "海冰", "冰架", "冰间湖", "水团", "环流", "涡旋", "中尺度涡", "锋面", "跃层",
    "混合层", "混合层深度", "温跃层", "盐跃层", "密跃层", "温度", "盐度", "密度", "流场",
    "流速", "通量", "辐射", "气旋", "反气旋", "涛动", "模态", "磷虾", "浮游", "浮游植物",
    "营养盐", "叶绿素", "溶解铁", "初级生产力", "潜水器", "传感器", "平台", "上升流",
    "下降流", "内波", "洋流", "海流", "冰盖", "冰川", "冰山", "多年冰", "一年冰", "固定冰",
    "融化", "冻结", "深层水", "底层水", "中间水", "中层水", "模态水", "陆架水", "表层水",
    "绕极流", "翻转环流", "经向翻转", "海底", "海盆", "海峡", "陆架", "陆坡", "海沟",
    "海脊", "海冰厚度", "海冰范围", "海冰浓度", "海面水温", "海面高度", "海面", "生物",
    "地化", "风场", "风应力", "气温", "降水", "云量", "气候态", "气候", "边界条件",
    "初始场", "分辨率", "大气", "全球", "南大洋", "南极", "北极", "大西洋", "太平洋",
    "印度洋", "绕极深层水", "南极底层水", "南极绕极流", "南极中间水", "南极中层水",
    "亚南极模态水", "高盐陆架水", "冰架水", "暖深层水", "改性绕极深层水", "威德尔海",
    "罗斯海", "阿蒙森海", "别林斯高晋海", "威德尔海深层水", "北大西洋深层水", "底层水",
    # —— 补充领域词（词典覆盖缺口补齐，M5 分词重做）——
    "溶解氧", "滑翔机", "微结构", "流变学", "海洋热浪", "淡水通量", "热通量",
    "海平面", "海平面气压", "空间分辨率", "密集度", "淡水含量", "水含量", "有孔虫",
    "自动气象站", "多波束", "验潮仪", "水深测量", "世界海洋图集", "世界海洋数据库",
    "海冰密集度", "海表温度", "海表盐度",
]


def is_cjk(ch):
    o = ord(ch)
    return 0x3400 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF


def is_letter(ch):
    o = ord(ch)
    return (65 <= o <= 90) or (97 <= o <= 122)


def is_digit(ch):
    o = ord(ch)
    return 48 <= o <= 57


def build_lexicon():
    """name.json 中文名 + AUX 合并，首字索引 + 长度降序，供最长匹配。"""
    terms = json.loads((ROOT / "data" / "terms" / "name.json").read_text(encoding="utf-8"))
    lex = set()
    for t in terms:
        if isinstance(t, dict):
            cn = str(t.get("Chinese_Name", "")).strip()
            if len(cn) >= 2:
                lex.add(cn)
    for w in AUX:
        if len(w) >= 2:
            lex.add(w)
    lex = [w for w in lex if len(w) >= 2]
    by_first = {}
    for w in lex:
        by_first.setdefault(w[0], []).append(w)
    for k in by_first:
        by_first[k].sort(key=len, reverse=True)
    return by_first


LEX = build_lexicon()


def longest_match_at(seg, i):
    cand = LEX.get(seg[i])
    if cand:
        for w in cand:
            if seg.startswith(w, i):
                return w
    return None


def ngrams(run):
    """对一段未命中的中文，产出 3-8 字滑动窗口 ngram。"""
    out = []
    L = len(run)
    for w in range(NGRAM_MIN, NGRAM_MAX + 1):
        for j in range(L - w + 1):
            out.append(run[j:j + w])
    return out


def suppress_fragments(ngram_counter):
    """子串去重：ngram A 若严格是更长 ngram B 的子串且 count(A)<=count(B)，判为 B 的纯碎片，剔除。"""
    items = sorted(ngram_counter.items(), key=lambda kv: -len(kv[0]))
    remove = set()
    for B, cb in items:
        if B in remove:
            continue
        L = len(B)
        for i in range(L):
            for j in range(i + 3, L + 1):
                if j - i >= L:
                    continue
                sub = B[i:j]
                if sub in ngram_counter and sub not in remove and ngram_counter[sub] <= cb:
                    remove.add(sub)
    for w in remove:
        del ngram_counter[w]
    return len(remove)


def tokenize_item(item):
    """返回 (matched, ngram) 两个计数器：matched=词典整词+英文，ngram=未命中段 3-8 字。"""
    matched = Counter()
    ngram = Counter()
    i = 0
    n = len(item)
    while i < n:
        ch = item[i]
        if is_cjk(ch):
            j = i
            while j < n and is_cjk(item[j]):
                j += 1
            seg = item[i:j]
            k = 0
            m = len(seg)
            buf = []
            while k < m:
                w = longest_match_at(seg, k)
                if w:
                    if buf:
                        for g in ngrams("".join(buf)):
                            ngram[g] += 1
                        buf = []
                    matched[w] += 1
                    k += len(w)
                else:
                    buf.append(seg[k])
                    k += 1
            if buf:
                for g in ngrams("".join(buf)):
                    ngram[g] += 1
            i = j
        elif is_letter(ch):
            j = i + 1
            while j < n and (is_letter(item[j]) or is_digit(item[j]) or item[j] in ".-+"):
                j += 1
            w = item[i:j].lower()
            if len(w) >= 2 and w not in EN_STOP:
                matched[w] += 1
            i = j
        else:
            i += 1
    return matched, ngram


def main():
    ap = argparse.ArgumentParser(description="M5 词典最长匹配 + ngram 分词频次统计")
    ap.add_argument("--dims", default=",".join(DIMS), help="逗号分隔维度")
    ap.add_argument("--top", type=int, default=50, help="打印前 N 词")
    args = ap.parse_args()
    dims = [d.strip() for d in args.dims.split(",") if d.strip()]

    print("词典规模（首字桶数）%d" % len(LEX))
    raw = json.loads((ROOT / "data" / "profile" / "raw_points.json").read_text(encoding="utf-8"))
    papers = raw["papers"]

    freq = {"_meta": {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "dict-longest-match + ngram(%d-%d) + 子串去重" % (NGRAM_MIN, NGRAM_MAX),
        "dims": dims,
    }}
    for d in dims:
        agg_matched = Counter()
        agg_ngram = Counter()
        for eid, rec in papers.items():
            for it in rec.get(d, []):
                m, ng = tokenize_item(it)
                agg_matched.update(m)
                agg_ngram.update(ng)
        n_frag = suppress_fragments(agg_ngram)
        agg = agg_matched + agg_ngram
        freq[d] = dict(agg)
        print("==== DIM %s | 唯一 token %d | 总词频 %d | 剔除碎片 %d ====" % (
            d, len(agg), sum(agg.values()), n_frag))
        for w, c in agg.most_common(args.top):
            print("  %6d  %s" % (c, w))
        print()

    out = ROOT / "data" / "profile" / "dict_freq.json"
    out.write_text(json.dumps(freq, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写入：", out)


if __name__ == "__main__":
    main()
