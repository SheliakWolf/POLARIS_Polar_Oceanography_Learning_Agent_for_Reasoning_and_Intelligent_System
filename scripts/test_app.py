"""用 AppTest 驱动一次真实问答，验证 app.py 查询链路（M1 验收）。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

ROOT = Path(__file__).resolve().parent.parent
app_path = ROOT / "app" / "app.py"

from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(app_path), default_timeout=120)
at.run()
if list(at.exception):
    print("INITIAL EXCEPTIONS:", len(list(at.exception)))
    for e in at.exception:
        print("---", getattr(e, "message", str(e)))
else:
    print("初始渲染 OK")

# 模拟提问
try:
    at.chat_input[0].set_value("南极海冰扩张的原因是什么？").run()
    errs = list(at.exception)
    if errs:
        print("QUERY EXCEPTIONS:", len(errs))
        for e in errs:
            print("---", getattr(e, "message", str(e)))
    else:
        print("问答执行 OK")
        print("assistant 消息数:", len(at.chat_message))
except Exception as e:
    print("AppTest 交互失败:", repr(e))
