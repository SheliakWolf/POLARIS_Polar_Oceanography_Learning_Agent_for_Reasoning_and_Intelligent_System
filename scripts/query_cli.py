"""命令行问答测试（M1 冒烟 / 调试用）。

用法：
    python scripts/query_cli.py "南大洋海冰扩张的原因是什么？"
    python scripts/query_cli.py "你的问题" --rerank-count 60 --context-count 25 --model deepseek-v4-flash
"""
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(errors="replace")  # GBK 控制台兜底

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import rag  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=rag.DEFAULT_TOP_K)
    ap.add_argument("--rerank-count", type=int, default=rag.DEFAULT_RERANK_COUNT)
    ap.add_argument("--context-count", type=int, default=rag.DEFAULT_CONTEXT_COUNT)
    ap.add_argument("--model", type=str, default=rag.ANSWER_MODEL)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=rag.DEFAULT_MAX_TOKENS)
    args = ap.parse_args()

    index, records = rag.load_index()
    sources = rag.search(args.question, top_k=args.top_k,
                         rerank_count=args.rerank_count, context_count=args.context_count,
                         index=index, records=records)
    print("== 召回来源 ==")
    for i, s in enumerate(sources, 1):
        rec = s["record"]
        sc = s.get("relevance_score")
        sc = "" if sc is None else " %.3f" % sc
        print("[%d] %s 《%s》%s (%s)" % (i, rec["filename"], rec["title"], sc, rec["year"]))

    messages = rag.build_messages(args.question, sources)
    print("\n== 回答 ==")
    for piece in rag.answer_stream(messages, model=args.model,
                                   temperature=args.temperature, max_tokens=args.max_tokens):
        print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
