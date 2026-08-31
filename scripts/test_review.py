"""凌泽 M6 审稿页验收（AppTest 驱动，纯前端无 LLM/MinerU 调用）。

验证：
1. 初始渲染无异常 + 标题
2. 强度 radio（A/B）存在
3. OCR / 图注 两个 checkbox 存在
4. 「开始评审」按钮存在
5. 初始无报告展示（评审前不应有「审稿报告」标题）

用法：polaris 环境 python scripts/test_review.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

ROOT = Path(__file__).resolve().parent.parent
page_path = ROOT / "app" / "pages" / "review.py"

from streamlit.testing.v1 import AppTest

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("[PASS] " if cond else "[FAIL] ") + name + ((" | " + detail) if detail else ""))


at = AppTest.from_file(str(page_path), default_timeout=60)
at.run()

check("初始渲染无异常", not list(at.exception), str(list(at.exception))[:200])
titles = [t.value for t in at.title]
check("标题渲染", any("凌泽 · 审稿" in v for v in titles), str(titles[:3]))

# 强度 radio（A/B）
check("强度 radio 存在", len(at.radio) >= 1, "radio 数量=%d" % len(at.radio))
if len(at.radio) >= 1:
    opts = [str(o) for o in at.radio[0].options]
    check("含预审/辅助审稿", any("预审" in o for o in opts) and any("辅助期刊审稿" in o for o in opts), str(opts))
    check("含学位论文三档", all(any(k in o for o in opts) for k in ["学士", "硕士", "博士"]), str(opts))
    check("含课程论文审核", any("课程" in o for o in opts), str(opts))
    check("含校对档", any("校对" in o for o in opts), str(opts))

# 两个 checkbox：OCR / 图注
check("checkbox 数量 >= 2", len(at.checkbox) >= 2, "checkbox 数量=%d" % len(at.checkbox))

# 目标期刊档次选择（A/B 时显示，默认 strength=A 应存在）
check("目标期刊档次选择存在", len(at.selectbox) >= 1, "selectbox 数量=%d" % len(at.selectbox))
if len(at.selectbox) >= 1:
    opts = [str(o) for o in at.selectbox[0].options]
    check("含四档期刊锚点", all(any(k in o for o in opts) for k in ["正刊", "子刊", "领域旗舰", "综合开放"]), str(opts))
    check("默认对标领域旗舰", str(at.selectbox[0].value) == "flagship", str(at.selectbox[0].value))

# 按钮
btns = [b.label for b in at.button]
check("开始评审按钮存在", any("开始评审" in (b or "") for b in btns), str(btns))

# 初始无报告展示
subs = [s.value for s in at.subheader]
check("初始无报告展示", not any("审稿报告" in str(v) for v in subs), str(subs[:3]))

# 选择 E 校对：OCR/图注 checkbox、语言 radio、期刊档次 selectbox 应全部隐藏
at.radio[0].set_value("E").run()
check("E 下 checkbox 隐藏", len(at.checkbox) == 0, "checkbox 数量=%d" % len(at.checkbox))
check("E 下语言 radio 隐藏", len(at.radio) == 1, "radio 数量=%d" % len(at.radio))
check("E 下期刊档次隐藏", len(at.selectbox) == 0, "selectbox 数量=%d" % len(at.selectbox))
warns = [str(w.value) for w in at.warning]
check("E 下显著提醒只查文本", any("只检查文本" in w for w in warns), str(warns[:3]))

n_pass = sum(1 for _, ok, _ in results if ok)
n_fail = len(results) - n_pass
print("")
print("验收: %d/%d 通过" % (n_pass, len(results)))
sys.exit(0 if n_fail == 0 else 1)
