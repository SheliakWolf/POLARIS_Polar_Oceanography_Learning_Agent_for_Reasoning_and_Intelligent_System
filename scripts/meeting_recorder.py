"""凌泽会议拾音脚本：麦克风 -> 腾讯云实时语音识别 V2（说话人分离）-> transcript.jsonl。

用法：
  python scripts/meeting_recorder.py --date 20260901 --title "组会"

说明：
  - 独立进程运行（pyaudio 独占麦克风 + WebSocket 长连接，不适合塞进 Streamlit）。
  - 转写逐句追加到 data/meetings/YYYYMMDD/transcript.jsonl，会议页轮询展示。
  - Ctrl+C 结束并发送 end 信号。
"""
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
import meeting  # noqa: E402
import meeting_asr  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="凌泽会议拾音（腾讯云实时语音识别V2 + 说话人分离）")
    parser.add_argument("--date", required=True, help="会议日期 YYYYMMDD")
    parser.add_argument("--title", default="", help="会议标题")
    parser.add_argument("--strategy", type=int, default=0, help="分句策略 0=单句 1=段落（默认0）")
    args = parser.parse_args()

    d = meeting.ensure_meeting(args.date, args.title)
    print("会议目录：", d)

    recorder = meeting_asr.MeetingRecorder(
        d, sentence_strategy=args.strategy, verbose=True,
    )
    recorder.run()
    print("已结束，转写文件：", recorder.transcript_path)


if __name__ == "__main__":
    main()