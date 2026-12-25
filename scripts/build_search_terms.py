"""Compile the display-only terminology for 文献检索. No reranking or translation."""
import ast
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "M5_lab/lex5095/full/audit/terms.csv"
LIB = ROOT / "M5_lab/sixth5095/output/library.json"
DEST = ROOT / "data/m5/term_names.json"


def values(s):
    return [v.strip() for v in s.split(" | ") if v.strip()]


def distinct(items, exclude=()):
    seen = {x.casefold() for x in exclude}
    out = []
    for v in items:
        if v and v.casefold() not in seen:
            out.append(v)
            seen.add(v.casefold())
    return out


def compile_names():
    # Read only the literal alias table, including 海豹观测 and 温盐深.
    engine = (ROOT / "app/m5_engine.js").read_text("utf8")
    extra = ast.literal_eval(engine.split("const extras=", 1)[1].split(";", 1)[0])
    vocab = json.loads(LIB.read_bytes())["vocab"]
    with LEX.open(encoding="utf-8-sig", newline="") as f:
        source = {r["英文词条"]: r for r in csv.DictReader(f)}
    entries, roles, exact = {}, {}, {}
    for key, r in source.items():
        zh = values(r["中文"])
        entries[key] = dict(en=key, zh=zh, short=values(r["缩写"]),
                            ambiguous=values(r["多义缩写"]), aliases=values(r["写法"]),
                            status=r["中文状态"] if zh else "")
    for kind, terms in vocab.items():
        for name, v in terms.items():
            key = v["key"]
            if v.get("uid") and v["uid"] != source[key]["ID"]:
                raise ValueError("Vocabulary snapshot differs for " + name)
            roles[kind + "/" + name] = key
            if v["family"] == "海域" and v["zh"]:
                roles["region/" + v["zh"]] = key
            t = entries.setdefault(key, dict(en=key, zh=[], short=[], ambiguous=[], aliases=[], status=""))
            variants = v["aliases"]
            # Match the English headword exactly. A more specific alias may denote
            # a sensor variant, a different model version or a related technique.
            for a in variants:
                if a.lower() == key and a != key:
                    t["en"] = a
                    break
            if name in ("CMIP5", "CMIP6"):
                t["en"] = next(a for a in variants if a.startswith("Coupled Model "))
            if name.casefold() == key and t["en"].casefold() == key:
                t["en"] = name
            elif re.fullmatch(r"[A-Za-z0-9/-]+", name) and sum(c.isupper() for c in name) >= 2:
                t["short"] = distinct([name] + t["short"])
            if key not in source and not t["zh"] and v["zh"]:
                # A role label may summarize multiple concepts, not an approved translation.
                t["aliases"].extend(v["zh"].split("、"))
            t["aliases"].extend([name, *variants, *extra.get(name, [])])

    # Only link a project name by its exact code, never by an ambiguous acronym.
    glossary = json.loads((ROOT / "data/terms/name.json").read_bytes())
    for item in glossary:
        names = [s.strip() for s in item["English_Name"].split(",")]
        if len(names) < 2:
            continue
        for alias in names[1:]:
            key = alias.casefold()
            if key in entries and key not in source and entries[key]["en"].casefold() == key:
                entries[key]["glossary"] = [names[0], item["Chinese_Name"], item["id"]]
    for key, t in entries.items():
        t["aliases"] = distinct(t["aliases"], [t["en"], *t["short"], *t["zh"]])
        # No fuzzy matching or automatic expansion of an ambiguous abbreviation.
        for s in distinct([key, t["en"], *t["short"], *t["zh"], *t["aliases"]]):
            exact.setdefault(s.casefold(), []).append(key)
    return {"entries": entries, "roles": roles, "exact": exact}


if __name__ == "__main__":
    data = compile_names()
    DEST.parent.mkdir(exist_ok=True)
    path = DEST.with_suffix(".tmp")
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    path.replace(DEST)
    print(len(data["entries"]), len(data["roles"]), DEST.stat().st_size)
