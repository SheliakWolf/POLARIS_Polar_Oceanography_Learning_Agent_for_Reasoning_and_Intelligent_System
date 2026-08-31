import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import dashscope
from dashscope import Generation

# 配置 API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
if not dashscope.api_key:
    raise EnvironmentError("请设置环境变量 DASHSCOPE_API_KEY")

TEXT_MODEL = "qwen-plus"
MAX_INPUT_CHARS = 1200000  # 防止超长输入（约 30k tokens）

def load_metadata(metadata_path: str) -> List[Dict[str, Any]]:
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def read_full_md_content(paper_id: str) -> Optional[str]:
    md_path = Path("./output") / paper_id / "auto" / f"{paper_id}.md"
    if not md_path.exists():
        print(f"⚠️ 未找到 Markdown 文件: {md_path}")
        return None
    try:
        return md_path.read_text(encoding='utf-8')
    except Exception as e:
        print(f"❌ 读取失败 {md_path}: {e}")
        return None

def is_already_processed(paper_id: str) -> bool:
    out_file = Path("./output") / paper_id / "top_references_v2.json"
    if not out_file.exists():
        return False
    try:
        with open(out_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict) and "top_references" in data:
            return True
    except (json.JSONDecodeError, KeyError, OSError):
        pass
    return False

def safe_json_loads(text: str) -> Optional[Dict]:
    """尝试从可能包含 ```json 的文本中提取并解析 JSON"""
    # 移除 markdown code block
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```$', '', text, flags=re.MULTILINE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

def find_exact_matches(refs: List[Dict], existing_titles: List[str]) -> List[str]:
    """检查返回的参考文献是否与现有文献中的标题完全匹配（忽略大小写）"""
    matched = []
    print(f"全部返回文献{refs}")
    existing_titles_lower = [t.lower() for t in existing_titles if t]  # 预处理为小写
    for ref in refs:
        ref_title = ref.get("title", "")
        if not ref_title:
            continue
        if ref_title.lower() in existing_titles_lower:
            matched.append(ref_title)

    print(f"匹配文献{matched}")
    return matched

def call_qwen_for_top_references(full_text: str, title: str, paper_id: str) -> Dict[str, Any]:
    # 截断超长文本
    if len(full_text) > MAX_INPUT_CHARS:
        full_text = full_text[:MAX_INPUT_CHARS]
        print(f"  → 文本已截断至 {MAX_INPUT_CHARS} 字符")

    prompt = f"""你是一位严谨的学术专家。请通读以下整篇学术论文（OCR 识别后的 Markdown 文本），从中识别出对本文研究**最重要、最具影响力的5篇参考文献**。

要求：
1. 这些文献应是本文的理论基础、方法来源、关键对比工作或被多次引用的核心文献。
2. 返回一个 **纯 JSON 对象**，仅包含一个字段："top_references"，其值是一个包含5个对象的列表。
3. 每个对象必须包含以下字段（若无法确定，请留空字符串或 null）：
   - "authors": 字符串列表（如 ["Zhang, Y.", "Li, X."])
   - "year": 整数（如 2021；若无法确定年份，可设为 null）
   - "title": 论文标题（字符串）
   - "journal": 期刊/会议名称（字符串）
4. **不要包含任何解释、前缀、后缀、Markdown 格式或额外字段**。
5. 如果论文中参考文献极少或无法识别，请返回空列表。

论文标题：《{title}》

论文全文（OCR 识别结果）：
{full_text}
"""

    try:
        response = Generation.call(
            model=TEXT_MODEL,
            prompt=prompt,
            temperature=0.1,
            top_p=0.95,
            result_format='text',
            max_tokens=2048
        )
        if response.status_code != 200:
            raise RuntimeError(f"API Error {response.code}: {response.message}")
        
        raw_output = response.output.text.strip()
        parsed = safe_json_loads(raw_output)
        if parsed is not None:
            return parsed
        else:
            # 解析失败，返回错误信息供后续检查
            return {
                "error": "JSON parsing failed",
                "raw_output": raw_output
            }
    except Exception as e:
        return {
            "error": f"Exception during API call: {str(e)}",
            "paper_id": paper_id
        }

def main():
    metadata_path = Path("./metadata_v3.json")
    log_path = Path("./process_log.json")
    if not metadata_path.exists():
        raise FileNotFoundError("metadata_v3.json 不存在")

    metadata_list = load_metadata(str(metadata_path))
    existing_titles = [item.get("title", "") for item in metadata_list if item.get("title")]
    candidates = []

    for item in metadata_list:
        try:
            year = int(item.get("year", 0))
            total_score = item.get("ocr_quality_scores", {}).get("total_score", 0)
            if year >= 2020 and total_score >= 8.0:
                filename = item["filename"]
                paper_id = filename.replace(".pdf", "")
                candidates.append((paper_id, item))
        except (ValueError, TypeError, KeyError):
            continue

    print(f"🔍 共找到 {len(candidates)} 篇符合条件的论文（2020年后 & OCR总分≥8）")

    # 加载已有日志
    if log_path.exists():
        with open(log_path, 'r', encoding='utf-8') as f:
            log_data = json.load(f)
    else:
        log_data = {"papers": {}, "summary": {}}

    success_count = 0
    for paper_id, meta in candidates:
        print(f"\n📄 处理论文: {meta.get('title', paper_id)} ({paper_id})")

        # 断点检查
        if is_already_processed(paper_id):
            print("  → 已处理，跳过")
            # 仍更新日志（若之前未记录）
            if paper_id not in log_data["papers"]:
                log_data["papers"][paper_id] = {
                    "status": "skipped_already_processed",
                    "timestamp": datetime.now().isoformat(),
                    "title": meta.get("title", ""),
                    "year": meta.get("year"),
                    "ocr_total_score": meta.get("ocr_quality_scores", {}).get("total_score")
                }
            success_count += 1
            continue

        # 读取全文
        md_content = read_full_md_content(paper_id)
        if not md_content:
            print("  → 跳过：无有效 Markdown 内容")
            log_data["papers"][paper_id] = {
                "status": "skipped_no_content",
                "timestamp": datetime.now().isoformat(),
                "title": meta.get("title", ""),
                "year": meta.get("year"),
                "ocr_total_score": meta.get("ocr_quality_scores", {}).get("total_score")
            }
            continue

        # 调用模型
        print("  → 正在调用 Qwen-Plus...")
        result = call_qwen_for_top_references(md_content, meta.get("title", ""), paper_id)

        # 保存结果（无论成功失败）
        out_file = Path("./output") / paper_id / "top_references_v2.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"  → ✅ 结果已保存至 {out_file}")
        except Exception as e:
            print(f"  → ❌ 保存失败: {e}")

        # 检查返回的参考文献是否与现有文献完全匹配（仅基于 title）
        matched_existing = []
        if "top_references" in result and isinstance(result["top_references"], list):
            matched_existing = find_exact_matches(result["top_references"], existing_titles)
            print(f"  → 找到 {len(matched_existing)} 个完全匹配的参考文献标题")

        # 更新日志
        log_data["papers"][paper_id] = {
            "status": "completed" if "error" not in result else "error",
            "timestamp": datetime.now().isoformat(),
            "title": meta.get("title", ""),
            "year": meta.get("year"),
            "ocr_total_score": meta.get("ocr_quality_scores", {}).get("total_score"),
            "result_file": str(out_file),
            "matched_existing_titles": matched_existing
        }

        if "error" not in result:
            success_count += 1

        # 立即写入日志文件，确保断点续跑安全
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
        print(f"  → 📝 日志已更新至 {log_path}")

    # 更新汇总信息
    log_data["summary"] = {
        "total_candidates": len(candidates),
        "successful": success_count,
        "last_run": datetime.now().isoformat()
    }

    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 处理完成！成功: {success_count}/{len(candidates)} 篇。")
    print(f"📊 详细日志已保存至: {log_path}")
    print("每篇结果已单独保存，支持随时断点续跑。")

if __name__ == "__main__":
    main()