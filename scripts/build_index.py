"""M1 建库脚本：用 data/database/*_summary.txt 构建 FAISS 索引到 data/index/。

用法：
    python scripts/build_index.py                 # 全量
    python scripts/build_index.py --limit 20      # 试跑前 20 篇
    python scripts/build_index.py --batch 5       # 自定义批大小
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
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 篇（试跑用）")
    ap.add_argument("--batch", type=int, default=10, help="嵌入批大小")
    args = ap.parse_args()
    rag.build_index(batch_size=args.batch, limit=args.limit)


if __name__ == "__main__":
    main()
