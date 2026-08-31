import os
import json
import re
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
import dashscope
from dashscope import Generation

# 配置 API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
if not dashscope.api_key:
    raise EnvironmentError("请设置环境变量 DASHSCOPE_API_KEY")

TEXT_MODEL = "qwen-plus"

def load_metadata_v3(metadata_path: str) -> Dict[str, Any]:
    """加载 metadata_v3.json，返回 {filename: item} 映射"""
    if not Path(metadata_path).exists():
        return {}
    with open(metadata_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {item['filename']: item for item in data}

def save_metadata_v3(metadata_dict: Dict[str, Any], metadata_path: str):
    """将字典保存为 metadata_v3.json 列表格式"""
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(list(metadata_dict.values()), f, ensure_ascii=False, indent=2)

def read_md_head(auto_dir: Path, limit: int = 5000) -> Optional[str]:
    md_files = list(auto_dir.glob("*.md"))
    if not md_files:
        return None
    try:
        content = md_files[0].read_text(encoding='utf-8')
        return content[:limit]
    except Exception as e:
        print(f"❌ 读取 {md_files[0]} 头部失败: {e}")
        return None

def extract_doi_from_text(text: str) -> str:
    """从文本中正则提取 DOI"""
    doi_patterns = [
        r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+',
        r'DOI:\s*(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)',
        r'doi:\s*(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)'
    ]
    for pattern in doi_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1) if len(match.groups()) > 0 else match.group(0)
    return ""

def call_qwen_plus_for_metadata(md_head: str, paper_id: str) -> Optional[Dict]:
    prompt = f"""你是一位学术信息提取专家。请从以下论文 OCR 文本的开头部分，严格提取以下字段：

- title: 论文完整标题
- authors: 作者列表（字符串数组）
- journal: 期刊名称（若无法确定则为空字符串）
- year: 出版年份（四位数字，若无法确定则为 null）
- doi: 数字对象标识符（如 "10.xxxx/xxxxx"，若无则为空字符串）

同时评估 OCR 质量（满分10分）：
- structure_completeness (1分)
- markdown_formatting (1分)
- language_coherence (3分)
- academic_elements_legibility (3分)
- anomaly_patterns (2分)
- total_score: 各项之和

输出格式必须是严格 JSON，不要任何额外文本：
{{
  "paper_id": "{paper_id}",
  "title": "...",
  "authors": ["...", "..."],
  "journal": "...",
  "publication_year": 2020,
  "doi": "10.xxxx/xxxx",
  "ocr_quality_scores": {{
    "structure_completeness": 1.0,
    "markdown_formatting": 1.0,
    "language_coherence": 3.0,
    "academic_elements_legibility": 3.0,
    "anomaly_patterns": 2.0,
    "total_score": 10.0
  }}
}}

---OCR 文本开头---
{md_head}
"""

    try:
        response = Generation.call(
            model=TEXT_MODEL,
            prompt=prompt,
            temperature=0.1,
            top_p=0.95,
            result_format='text',
            max_tokens=1024
        )
        if response.status_code != 200:
            raise RuntimeError(f"{response.code}: {response.message}")
        text = response.output.text.strip()
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            return json.loads(json_str)
        else:
            print(f"⚠️ 未找到有效 JSON: {text[:200]}...")
            return None
    except Exception as e:
        print(f"❌ Qwen-Plus 调用失败: {e}")
        return None

def fuzzy_get(data: dict, key: str):
    key_lower = key.lower()
    candidates = {
        'author': ['author', 'authors'],
        'title': ['title'],
        'journal': ['journal', 'publication'],
        'year': ['year', 'publication_year'],
        'doi': ['doi']
    }
    for k in candidates.get(key, [key]):
        if k in data:
            return data[k]
    return None

def main():
    current_dir = Path(".")
    output_root = current_dir / "output"
    metadata_path = current_dir / "metadata_v3.json"

    meta_dict = load_metadata_v3(str(metadata_path))

    for item in sorted(output_root.iterdir()):
        if not (item.is_dir() and item.name.isdigit() and len(item.name) == 4):
            continue

        filename = f"{item.name}.pdf"
        print(f"\n🔍 检查文献: {filename}")

        ai_file = item / "ai_analysis_v2.txt"
        auto_dir = item / "auto"

        extracted_meta = None

        # 尝试从现有 ai_analysis_v2.txt 提取
        if ai_file.exists() and ai_file.stat().st_size > 2048:
            try:
                content = ai_file.read_text(encoding='utf-8')
                json_part = content.split('<总结开始>')[0].strip()
                extracted_meta = json.loads(json_part)
                print("  → 从 ai_analysis_v2.txt 成功解析元信息")
            except Exception as e:
                print(f"  ⚠️ 解析 ai_analysis_v2.txt 失败: {e}")

        # 如果失败，且存在 .md，则临时调用模型（不写回文件！）
        if extracted_meta is None:
            md_head = read_md_head(auto_dir, 5000)
            if md_head:
                print("  → ai_analysis_v2.txt 无效或缺失，临时调用 Qwen-Plus 补全元信息（仅用于 metadata）...")
                paper_id = hashlib.sha256(filename.encode()).hexdigest()[:16]
                extracted_meta = call_qwen_plus_for_metadata(md_head, paper_id)
                if extracted_meta:
                    print("  → 临时元信息获取成功")
                else:
                    print("  ❌ 无法获取元信息，跳过")
                    continue
            else:
                print("  ❌ 无 .md 文件，无法补全")
                continue

        # 构造标准条目
        entry = {
            "filename": filename,
            "author": ", ".join(fuzzy_get(extracted_meta, "author") or []) if fuzzy_get(extracted_meta, "author") else "",
            "title": fuzzy_get(extracted_meta, "title") or "",
            "journal": fuzzy_get(extracted_meta, "journal") or "",
            "year": str(fuzzy_get(extracted_meta, "year")) if fuzzy_get(extracted_meta, "year") else "",
            "doi": fuzzy_get(extracted_meta, "doi") or "",
            "ocr_quality_scores": extracted_meta.get("ocr_quality_scores", {})
        }

        # 额外尝试从 .md 正则提取 DOI（即使模型没给出）
        if not entry["doi"]:
            md_head = read_md_head(auto_dir, 10000)
            if md_head:
                doi_candidate = extract_doi_from_text(md_head)
                if doi_candidate:
                    entry["doi"] = doi_candidate
                    print(f"  → 从 .md 正则补充 DOI: {doi_candidate}")

        # 立即更新 metadata_v3.json
        meta_dict[filename] = entry
        save_metadata_v3(meta_dict, str(metadata_path))
        print(f"  ✅ 已更新 {filename} 到 metadata_v3.json")

    print(f"\n🎉 校验与修复完成！仅 metadata_v3.json 被修改。")

if __name__ == "__main__":
    main()