"""凌泽 M4-A 术语词典页验收（AppTest 驱动，纯前端无 LLM 调用）。

验证：
1. 初始渲染无异常 + 标题/总条数提示
2. 英文子串搜索（sea ice）
3. 中文子串搜索（海冰）
4. 英文别名搜索（bay -> 海湾 01.0051，逗号拆分别名参与匹配）
5. 无匹配时的提示

用法：polaris 环境 python scripts/test_glossary.py（如 <anaconda>/envs/polaris/python.exe）
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(errors="replace")

ROOT = Path(__file__).resolve().parent.parent
page_path = ROOT / "app" / "pages" / "glossary.py"

from streamlit.testing.v1 import AppTest

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("[PASS] " if cond else "[FAIL] ") + name + ((" | " + detail) if detail else ""))


# 1) 初始渲染
at = AppTest.from_file(str(page_path), default_timeout=60)
at.run()
check("初始渲染无异常", not list(at.exception), str(list(at.exception))[:200])
titles = [t.value for t in at.title]
caps = [c.value for c in at.caption]
check("标题渲染", any("凌泽 · 术语词典" in v for v in titles), str(titles[:3]))
check("总条数提示", any("3117" in str(v) for v in caps), str(caps[:3]))

# 2) 英文子串搜索 sea ice
at.text_input[0].set_value("sea ice").run()
check("英文搜索无异常", not list(at.exception), str(list(at.exception))[:200])
md2 = [m.value for m in at.markdown]
check("英文 sea ice 命中", any("sea ice" in v and "**" in v for v in md2), str(md2[:3]))

# 3) 中文搜索 海冰
at.text_input[0].set_value("海冰").run()
md3 = [m.value for m in at.markdown]
check("中文 海冰 命中", any("海冰" in v and "**" in v for v in md3), str(md3[:3]))

# 4) 英文别名 bay -> 海湾 01.0051（English_Name="bay, gulf"）
at.text_input[0].set_value("bay").run()
md4 = [m.value for m in at.markdown]
check("英文别名 bay 命中海湾", any("01.0051" in v for v in md4), str(md4[:3]))

# 5) 无匹配提示
at.text_input[0].set_value("zzzzzzzz").run()
infos = [str(i.value) for i in at.info]
check("无匹配提示", any("未找到" in i for i in infos), str(infos[:2]))

n_pass = sum(1 for _, ok, _ in results if ok)
n_fail = len(results) - n_pass
print("")
print("验收: %d/%d 通过" % (n_pass, len(results)))
sys.exit(0 if n_fail == 0 else 1)
