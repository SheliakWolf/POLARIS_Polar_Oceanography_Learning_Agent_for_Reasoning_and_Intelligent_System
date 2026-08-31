"""凌泽会议模块：会议单库数据模型 + 纪要生成 + AI 审核 + 插话判断。

纪要库与文献库分开（决策 12）：data/meetings/YYYYMMDD/ 下存 meta.json、
transcript.jsonl、minutes.json、interjections.jsonl。
"""
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
import meeting_asr  # noqa: E402
import rag  # noqa: E402


# --------------------------------------------------------------------------- #
# 会议目录 / 数据
# --------------------------------------------------------------------------- #
def meeting_dir(date_str):
    return config.MEETINGS_DIR / date_str


def list_meetings():
    if not config.MEETINGS_DIR.exists():
        return []
    return sorted([p.name for p in config.MEETINGS_DIR.iterdir() if p.is_dir()], reverse=True)


def ensure_meeting(date_str, title=""):
    d = meeting_dir(date_str)
    d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"date": date_str, "title": title, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "recording"}
    if title and not meta.get("title"):
        meta["title"] = title
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def read_transcript(date_str):
    p = meeting_dir(date_str) / "transcript.jsonl"
    if not p.exists():
        return []
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def transcript_to_text(sentences, with_speaker=True):
    """把转写句子列表拼成给 LLM 的文本。"""
    lines = []
    for s in sentences:
        text = (s.get("sentence") or "").strip()
        if not text:
            continue
        spk = s.get("speaker_id", -1)
        if with_speaker and spk is not None and spk >= 0:
            lines.append("发言人%d：%s" % (spk, text))
        else:
            lines.append(text)
    return chr(10).join(lines)


# --------------------------------------------------------------------------- #
# LLM 调用
# --------------------------------------------------------------------------- #
def _chat(messages, model=None, temperature=0.3, max_tokens=8000, user=None):
    client, m = rag.get_answer_client(model, user=user)
    kwargs = {"model": m, "messages": messages, "temperature": temperature}
    if not rag.is_lingya_model(m):
        kwargs["max_tokens"] = max_tokens
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- #
# 纪要生成 + AI 审核
# --------------------------------------------------------------------------- #
MINUTES_TEMPLATE = "你是「凌泽」的会议纪要助手。下面是一场海洋科学课题组会议的实时转写（已按说话人匿名编号标注）。请生成结构化会议纪要，严格忠于转写内容，不要编造，用中文输出：一、议题；二、结论/共识；三、待办事项（尽量标注负责人）；四、分歧/未决问题；五、提到的文献/数据/方法。转写如下："

REVIEW_TEMPLATE = "你是会议纪要质检员。请核对下面纪要是否忠于转写原文、有无编造或遗漏关键信息。先输出简短审核意见（不超过100字），最后一行单独输出结论，只能是「通过」或「需修改」。转写原文：%s。纪要草稿：%s"


def generate_minutes(sentences, model=None, user=None):
    text = transcript_to_text(sentences, with_speaker=True)
    if not text.strip():
        return "（暂无转写内容）"
    prompt = MINUTES_TEMPLATE + chr(10) + chr(10) + text
    return _chat([{"role": "user", "content": prompt}], model=model, temperature=0.3, max_tokens=8000, user=user)


def ai_review(sentences, minutes_text, model=None, user=None):
    text = transcript_to_text(sentences, with_speaker=True)
    prompt = REVIEW_TEMPLATE % (text, minutes_text)
    return _chat([{"role": "user", "content": prompt}], model=model, temperature=0.2, max_tokens=2000, user=user)


def save_minutes(date_str, minutes_text, review_text=""):
    d = meeting_dir(date_str)
    d.mkdir(parents=True, exist_ok=True)
    data = {
        "minutes": minutes_text,
        "review": review_text,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (d / "minutes.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_minutes(date_str):
    p = meeting_dir(date_str) / "minutes.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 插话双触发（决策 13）
# --------------------------------------------------------------------------- #
JUDGE_TEMPLATE = "你是会议实时助手。下面是会议最近一段转写。判断当前讨论是否值得补充文献资料（例如正在探讨具体研究问题、方法、术语，或有人提问需要查证）。只输出一个词：「需要」或「不需要」。转写如下："


def should_interject(window_text, model=None, user=None):
    if not window_text.strip():
        return False
    prompt = JUDGE_TEMPLATE + chr(10) + chr(10) + window_text
    # 坑14：推理模型思考 token 计入 max_tokens，留足空间，否则「需要」判断会被截断
    ans = _chat([{"role": "user", "content": prompt}], model=model, temperature=0.0, max_tokens=4096, user=user)
    return "需要" in ans


INTERJECT_RERANK_COUNT = 50    # 插话：参与重排的文献数（复用问文献 summary RAG）
INTERJECT_CONTEXT_COUNT = 20   # 插话：送给模型的 summary 数
INTERJECT_MAX_TOKENS = 65536   # 插话回复 token 上限（坑14：推理模型思考 token 计入，需设大）


def interject_search(window_text, context_count=INTERJECT_CONTEXT_COUNT, user=None):
    """用 RAG 检索与当前讨论相关的文献，返回 sources（复用问文献 summary RAG）。"""
    index, records = rag.load_index()
    return rag.search(
        window_text, top_k=rag.DEFAULT_TOP_K,
        rerank_count=INTERJECT_RERANK_COUNT, context_count=context_count,
        index=index, records=records, user=user,
    )


INTERJECT_SYSTEM_PROMPT = (
    "你是「凌泽」，面向极地物理海洋学的科研智能体，正在一场课题组会议上做实时文献补充。"
    "你会根据提供的文献资料，就会议正在讨论的内容补充相关研究背景、方法、数据或结论，帮助与会者判断与查证。"
    "要求：" + chr(10) +
    "1. 只依据提供的文献资料回答，不要编造资料中不存在的内容；若资料不足以回应讨论，请明确说明。" + chr(10) +
    "2. 在引用某篇文献处，必须标注四位数字编号、第一作者和年份，格式为 [NNNN.pdf]（第一作者, 年份），例如 [0470.pdf]（Bintanja, 2013）。" + chr(10) +
    "3. 用中文，紧扣当前讨论，条理清晰；可以展开关键点，但不要离题、不要冗长堆砌。" + chr(10) +
    "4. 科学严谨、客观陈述，不夸大、不卖俏皮话。"
)


def synthesize_interjection(query, sources, model=None, user=None):
    """把检索到的文献摘要合成一段会议插话（复用问文献的 summary RAG）。

    只依据检索命中的文献 summary 组织语言，引用标注 [NNNN.pdf]（第一作者, 年份）。
    无命中时返回空串。
    """
    if not sources:
        return ""
    context = (chr(10) + chr(10)).join(rag.format_sources_blocks(sources))
    user = (
        "以下是会议里正在讨论的内容，请据此判断需要补充哪方面的文献资料：" + chr(10) +
        "===== 会议讨论 =====" + chr(10) + query + chr(10) + chr(10) +
        "===== 检索到的文献资料（摘要）=====" + chr(10) + context + chr(10) + chr(10) +
        "请就讨论内容做一段「凌泽补充」：简明说明相关文献做了什么、与当前讨论有何关联、可参考的点在哪里。"
    )
    messages = [{"role": "system", "content": INTERJECT_SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    return _chat(messages, model=model, temperature=0.3, max_tokens=INTERJECT_MAX_TOKENS, user=user)


def find_wake_context(sentences, window=6):
    """找最近出现「凌泽/小泽」的句子，返回其前后 window 句上下文；(无, -1)。"""
    for i in range(len(sentences) - 1, -1, -1):
        text = sentences[i].get("sentence") or ""
        if any(w in text for w in meeting_asr.WAKE_WORDS):
            start = max(0, i - window // 2)
            end = min(len(sentences), i + window // 2 + 1)
            return sentences[start:end], i
    return None, -1