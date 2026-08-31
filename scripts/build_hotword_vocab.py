# -*- coding: utf-8 -*-
"""从旧热词库生成腾讯云「词|权重」热词表文件。

旧库：F:/PhDworks/POGO/Audio/get_hot_vac_id.py（阿里云 VocabularyService 格式
      {"text","weight","lang"}，共 500 条海洋术语，weight 统一 4）。
腾讯云格式：「词|权重」每行，UTF-8/GBK，权重 1-10 通用 / 11 超级 / 100 增强。
- 海洋术语 -> weight 4（通用热词，对应旧库阿里云 4）
- 唤醒词 凌泽/小泽 -> weight 8（较高但不是最高，用户确认）
- 控制台上传会做 UTF-8 -> GBK 转换，故所有字符必须能被 GBK 编码；
  非 GBK 字符（如 ñ）统一做去变音符转 ASCII（el niño -> el nino）。
"""
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

LEGACY = Path(r"F:\PhDworks\POGO\Audio\get_hot_vac_id.py")
OUT = ROOT / "data" / "hotwords.txt"
WAKE = [("凌泽", 8), ("小泽", 8)]
MARINE_WEIGHT = 4
EN_MAX_CHARS = 30   # 英文热词最长 30 字符
ZH_MAX_CHARS = 10   # 中文热词最长 10 个汉字


def is_zh(s):
    return bool(re.search(r"[一-龥]", s))


def zh_len(s):
    return len(re.findall(r"[一-龥]", s))


def gbk_safe(s):
    """把无法被 GBK 编码的字符转成可编码形式（主要是去拉丁变音符）。"""
    out = []
    for ch in s:
        try:
            ch.encode("gbk")
            out.append(ch)
        except UnicodeEncodeError:
            a = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode("ascii")
            out.append(a if a else ch)
    return "".join(out)


def main():
    text = LEGACY.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(r'"text":\s*"([^"]+)"\s*,\s*"weight":\s*\d+\s*,\s*"lang":\s*"(zh|en)"')
    raw = [(m.group(1), m.group(2)) for m in pat.finditer(text)]

    items = []
    skipped = []
    for t, lang in raw:
        t = t.replace("[", "").replace("]", "").strip()
        parts = [p.strip() for p in t.split(",")] if "," in t else [t]
        for p in parts:
            if not p:
                continue
            p = gbk_safe(p).strip()
            if not p:
                continue
            if is_zh(p) and zh_len(p) > ZH_MAX_CHARS:
                skipped.append((p, "中文超10字"))
                continue
            if (not is_zh(p)) and len(p) > EN_MAX_CHARS:
                skipped.append((p, "英文超30字符"))
                continue
            items.append(p)

    seen = set()
    uniq = [t for t in items if not (t in seen or seen.add(t))]

    lines = ["%s|%d" % (t, MARINE_WEIGHT) for t in uniq]
    for w, wt in WAKE:
        lines.append("%s|%d" % (w, wt))

    content = "\n".join(lines) + "\n"
    # 最终 GBK 校验
    try:
        content.encode("gbk")
        gbk_ok = True
    except UnicodeEncodeError as e:
        gbk_ok = False
        print("!! 仍存在非 GBK 字符:", e)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(content, encoding="utf-8")

    print("旧库原始条目:", len(raw))
    print("海洋术语（清洗去重后）:", len(uniq), "条")
    print("唤醒词:", len(WAKE), "条")
    print("总热词:", len(lines), "条")
    print("GBK 可编码:", "是" if gbk_ok else "否")
    if skipped:
        print("被过滤 %d 条:" % len(skipped))
        for s, why in skipped:
            print("  - %s (%s)" % (s, why))
    print("已写入:", OUT)


if __name__ == "__main__":
    main()
