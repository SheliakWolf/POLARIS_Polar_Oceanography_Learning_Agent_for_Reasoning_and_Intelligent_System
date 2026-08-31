"""凌泽周更流水线公共模块（M3）。

供段①②③共用：
- DeepSeek client 加载（key 收敛进 keys.json，不再硬编码）
- 三任务总结 prompt（OCR 质量评估 + 中文总结 + 关键要点）与解析
- 本周精选 prompt 与解析
- 研究画像读取（data/profile.txt 插槽，决策 7）
- 候选清单（已推 DOI）跨周去重读写
- 从 OCR 文本抽取 DOI
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
import catalog  # noqa: E402

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
SUMMARY_MODEL = "deepseek-v4-flash"
SELECT_MODEL = "deepseek-v4-flash"

PROFILE_PATH = config.DATA_DIR / "profile.txt"
WEEKLY_DIR = config.DATA_DIR / "weekly"
PUSHED_DOIS_PATH = WEEKLY_DIR / "pushed_dois.json"
LAST_INGESTED_PATH = WEEKLY_DIR / "last_ingested.json"

# 从 OCR 文本抽取 DOI（宽松匹配，交给 normalize_doi 收尾）
DOI_FROM_MD_RE = re.compile(r'10\.\d{4,9}/[^\s"<>()]+', re.IGNORECASE)


# --------------------------------------------------------------------------- #
# DeepSeek client
# --------------------------------------------------------------------------- #
def get_deepseek_client(model: Optional[str] = None):
    """返回 DeepSeek OpenAI 兼容 client（默认 SUMMARY_MODEL）。

    统一委托 rag.get_answer_client 走 keys.json 模型注册表（单一 client 入口），
    不再硬编码读条目名。deepseek 已切回官方（api.deepseek.com），
    模型名为不带日期后缀的 deepseek-v4-flash / deepseek-v4-pro（官方映射到新版）。
    """
    import rag  # 惰性 import，避免顶层重依赖
    client, _ = rag.get_answer_client(model or SUMMARY_MODEL)
    return client


# --------------------------------------------------------------------------- #
# DOI / 画像 / 候选清单
# --------------------------------------------------------------------------- #
def extract_doi_from_md(md_text: str) -> str:
    """从 OCR 文本里抽第一个 DOI，返回归一化裸格式（无则空串）。"""
    m = DOI_FROM_MD_RE.search(md_text or "")
    return catalog.normalize_doi(m.group(0)) if m else ""


def load_profile() -> str:
    """读研究画像（data/profile.txt）；不存在返回空串。

    以 # 开头的行视为注释，忽略；其余行拼接成画像正文。
    """
    if not PROFILE_PATH.exists():
        return ""
    lines = []
    for line in PROFILE_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def split_json_header(content: str):
    """把「JSON 头 + 正文」拆成 (header, body)；无头时 (None, content.strip())。

    与 rag.split_json_header_and_body 逻辑一致，此处独立实现以避免 import rag 的重依赖。
    """
    content = (content or "").strip()
    if not content.startswith("{"):
        return None, content
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(content):
        if escape:
            escape = False
        elif ch == "\\":
            escape = True
        elif ch == '"':
            in_string = not in_string
        elif not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(content[:i + 1]), content[i + 1:].strip()
                    except Exception:
                        return None, content
    return None, content


def read_summary_body(eid: str) -> str:
    """读 summary 正文（去 JSON 头），供精选/展示用。"""
    p = config.DATABASE_DIR / (str(eid) + "_summary.txt")
    if not p.exists():
        return ""
    content = p.read_text(encoding="utf-8", errors="ignore")
    _h, body = split_json_header(content)
    return body.strip()


def load_pushed_dois() -> set:
    """读已推下载清单的 DOI 集合（跨周去重）。"""
    if PUSHED_DOIS_PATH.exists():
        try:
            data = json.loads(PUSHED_DOIS_PATH.read_text(encoding="utf-8"))
            return set(data.get("dois", []))
        except Exception:
            return set()
    return set()


def save_pushed_dois(dois: set) -> None:
    PUSHED_DOIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUSHED_DOIS_PATH.write_text(
        json.dumps({"dois": sorted(dois)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_last_ingested() -> list:
    """读「上次入库」记录（ingest_weekly 写），返回本次入库的编号列表。"""
    if not LAST_INGESTED_PATH.exists():
        return []
    try:
        data = json.loads(LAST_INGESTED_PATH.read_text(encoding="utf-8"))
        return [str(i) for i in data.get("ids", []) if str(i)]
    except Exception:
        return []


def save_last_ingested(ids, source: str = "weekly") -> None:
    """写「上次入库」记录，供 select_weekly 只精选本次入库的文献。"""
    WEEKLY_DIR.mkdir(parents=True, exist_ok=True)
    LAST_INGESTED_PATH.write_text(
        json.dumps({
            "ingested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "ids": [str(i) for i in ids],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# 三任务总结（融合 add_new_step3 三任务 + process_orphans 分隔约定）
# --------------------------------------------------------------------------- #
SUMMARY_PROMPT_TEMPLATE = """你是一位严谨的学术评审专家。请基于以下提供的论文信息完成三项任务。{terms_text}

**任务一：OCR 质量评估和文献信息提取（严格基于文本本身）**  
仅从文本内在特征出发（不要假设原始内容），按以下五个维度对 OCR 识别质量进行评分（满分 10 分，最小分度值0.5分，使用严格的评分标准）：
1. 结构完整性（1分）：是否包含标题、摘要、引言、方法、结果、参考文献等基本学术结构？  
2. Markdown格式合理性（1分）：标题层级、列表、表格、数学公式等是否符合 Markdown 规范？  
3. 语言连贯性（3分）：句子是否通顺？是否存在乱码、碎片词、无意义字符或语义断裂？  段落与段落之间是否有关联？是否错位？
4. 学术元素可读性（3分）：公式、图表标题、参考文献条目、专业术语是否清晰可辨？  
5. 异常模式（2分）：是否存在典型 OCR 错误（如字母/数字混淆、断行错位、空格缺失、符号替换等）？

请以如下 JSON 格式输出评估和文献信息结果（仅包含以下字段，不添加解释，也不要添加额外的字段）：
{
  "paper_id": "{paper_id}",
  "title": "不包含公式格式的论文标题",
  "authors": ["作者1", "作者2"],
  "journal": "期刊名称",
  "publication_year": 2023,
  "doi": "doi信息",
  "ocr_quality_scores": {
    "structure_completeness": 0.5,
    "markdown_formatting": 1.0,
    "language_coherence": 2.5,
    "academic_elements_legibility": 3.0,
    "anomaly_patterns": 1.5,
    "total_score": 8.5
  }
}
说明：title项不要翻译；authors项最多给出三名作者。

**任务二：中文文献亮点与贡献总结**  
基于可识别的论文内容（尤其是摘要、引言和结论部分），用中文撰写一篇 800–1200 字的总结，要求包括：
- 研究背景与科学问题的重要性；
- 所采用的核心方法或技术创新点；
- 主要发现或实验结果；
- 该工作对相关领域的贡献或启示；
- （若可识别）模型或数据的局限性。

总结需逻辑清晰、术语准确、避免主观评价，忠实反映原文意图。若原文存在大量关键部分缺失导致无法判断，请在总结开头明确说明"因OCR文本不完整，以下分析基于有限内容推断"并说明可能缺失哪些部分。

**任务三：文献关键要点**  
基于可识别的论文内容，使用下列示例中的格式输出文献的关键要点：
一、涉及海区或坐标：
    1.阿蒙森海
    2.别林斯高晋海
    3.(120W,65S)
    4.Dotson海槽
二、使用数据：
    1.卫星遥感：风云四号红外遥感数据，2022年-2024年
    2.潜标数据
三、使用算法：
    1.K-Means算法
四、研究对象：
    1.中尺度涡
    2.mCDW
五、模型/算法关键参数（如有）
    1.使用了MITgcm模型进行模拟，分辨率为xx……
    2.算法使用了xx参数，迭代次数为xx，收敛阈值为xx……
    3.
六、研究对象时间范围：
    1.2018年
    2.2022-2024年
七、其他：
    1.其他使得论文工作独特的内容和创新点
    2.
    

先输出 JSON 评估结果，紧接着输出中文总结，两者之间插入<总结开始>作为分隔符，随后输出文献关键要点，总结和要点之间插入<要点>作为分隔符。三项任务输出的总长度不超过3000字符（一个汉字计2字符），输出的总结和要点不需要遵守markdown格式，仅作纯文本输出。不要使用```等标识符标记json部分和文本部分。

---以下是论文的完整上下文信息：
{full_context}
"""


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """从文本里提取第一个完整 JSON 对象（容错代码块包裹）。"""
    text = (text or "").strip()
    bt = chr(96)  # 反引号
    if text.startswith(bt * 3):
        text = text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
    if text.endswith(bt * 3):
        text = text[:-3]
    text = text.strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    return None
    return None


def parse_summary_output(raw: str) -> Tuple[Dict[str, Any], str, str]:
    """把三任务输出解析成 (draft_meta, summary, key_points)。"""
    raw = raw or ""
    head, _sep, tail = raw.partition("<总结开始>")
    draft = _extract_json(head) or {}
    tail = tail.strip()
    summary, _sep2, points = tail.partition("<要点>")
    return draft, summary.strip(), points.strip()


def compose_summary_body(summary: str, key_points: str) -> str:
    """拼接 summary 正文：总结 + <要点> + 要点（§9.3 格式）。"""
    parts = [summary.strip()] if summary.strip() else ["[总结生成失败]"]
    if key_points.strip():
        parts.append("<要点>")
        parts.append(key_points.strip())
    return chr(10).join(parts)


# --------------------------------------------------------------------------- #
# 本周精选
# --------------------------------------------------------------------------- #
SELECT_PROMPT_TEMPLATE = """你是一位极地物理海洋学领域的文献精选助手。请从下面的候选论文中，挑选 3-7 篇最值得课题组本周阅读的论文。

评判标准：
1. 与当前研究主题的贴近度；
2. 科学意义与创新性；
3. 覆盖广度（尽量覆盖不同子方向，避免全部挤在单一细分领域）。

{theme}
{profile}

候选论文（编号 / 标题 / 期刊 / 年份 / 摘要）：
{candidates}

请严格输出一个 JSON 数组，每个元素格式：
{"id": "四位编号", "selected": true, "reason": "一句话中文理由", "relevance": 0.85}
其中 selected 为 true 表示入选，false 表示不入选；relevance 为 0-1 的贴近度分数。
只输出 JSON 数组，不要任何其他文字。"""


def parse_select_output(raw: str) -> list:
    """解析精选输出为 [{id, selected, reason, relevance}]，容错。"""
    text = (raw or "").strip()
    bt = chr(96)
    if text.startswith(bt * 3):
        text = text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
    if text.endswith(bt * 3):
        text = text[:-3]
    text = text.strip()
    start = text.find("[")
    if start == -1:
        return []
    try:
        data = json.loads(text[start:])
        if isinstance(data, list):
            return data
    except Exception:
        # 尝试截取到最后一个 ]
        end = text.rfind("]")
        if end != -1:
            try:
                data = json.loads(text[start:end + 1])
                if isinstance(data, list):
                    return data
            except Exception:
                pass
    return []
