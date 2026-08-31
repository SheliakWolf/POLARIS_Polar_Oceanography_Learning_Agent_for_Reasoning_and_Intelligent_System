import json
import re
from pathlib import Path
from collections import defaultdict

def normalize_title_for_exact_match(title: str) -> str:
    """移除所有非字母数字字符并转小写，用于精准去重"""
    return re.sub(r'[^a-zA-Z0-9]', '', title).lower()

def main():
    metadata_path = Path("./metadata_v3.json")
    output_path = Path("./new_references_by_journal.json")
    output_dir = Path("./output")

    if not metadata_path.exists():
        raise FileNotFoundError(f"{metadata_path} 不存在")

    # 加载已有文献标题（标准化）
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    existing_titles_norm = set()
    for item in metadata:
        title = item.get("title", "")
        if title:
            existing_titles_norm.add(normalize_title_for_exact_match(title))

    print(f"📚 已加载 {len(existing_titles_norm)} 个标准化后的现有文献标题")

    # 使用嵌套字典：journal -> norm_title -> {ref_info, count, source_papers}
    journal_new_refs = defaultdict(lambda: defaultdict(lambda: {
        "title": "",
        "authors": [],
        "year": None,
        "count": 0,
        "source_papers": set()
    }))

    processed_count = 0
    new_ref_total = 0

    for paper_dir in output_dir.iterdir():
        if not paper_dir.is_dir():
            continue

        ref_file = paper_dir / "top_references_v2.json"
        if not ref_file.exists():
            continue

        try:
            with open(ref_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"⚠️ 无法读取 {ref_file}: {e}")
            continue

        refs = data.get("top_references", [])
        if not isinstance(refs, list):
            continue

        for ref in refs:
            title = ref.get("title", "").strip()
            if not title:
                continue

            norm_title = normalize_title_for_exact_match(title)
            if norm_title in existing_titles_norm:
                continue  # 已存在于全局 metadata，跳过

            journal = (ref.get("journal") or "Unknown").strip()

            # 更新该期刊下该标题的计数和信息
            entry = journal_new_refs[journal][norm_title]
            if entry["title"] == "":
                # 首次出现，初始化信息（保留原始 title、作者、年份）
                entry["title"] = title
                entry["authors"] = ref.get("authors", [])
                entry["year"] = ref.get("year")
            entry["count"] += 1
            entry["source_papers"].add(paper_dir.name)

            new_ref_total += 1  # 注意：这里统计的是原始引用次数（包括重复）
            processed_count += 1

    print(f"✅ 共处理 {processed_count} 条引用，发现 {len(journal_new_refs)} 个期刊中的新参考文献")

    # 转换为最终结构：按期刊分组，每组内按 count 降序排列，并转换 source_papers 为 list
    result = {}
    for journal, refs_dict in sorted(journal_new_refs.items()):
        ref_list = []
        for norm_title, info in refs_dict.items():
            ref_list.append({
                "title": info["title"],
                "authors": info["authors"],
                "year": info["year"],
                "count": info["count"],
                "source_papers": list(info["source_papers"])
            })
        # 按 count 降序排序
        ref_list.sort(key=lambda x: x["count"], reverse=True)
        result[journal] = ref_list

    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"📊 新文献已按期刊分组、去重、计数并排序，保存至: {output_path}")

if __name__ == "__main__":
    main()