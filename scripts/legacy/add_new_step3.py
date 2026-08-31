import os
import json
import hashlib
import re
from pathlib import Path
from typing import Dict, Any, Optional, List
import dashscope
from dashscope import MultiModalConversation, Generation
from concurrent.futures import ThreadPoolExecutor, as_completed

# 配置 API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
if not dashscope.api_key:
    raise EnvironmentError("请设置环境变量 DASHSCOPE_API_KEY")

TEXT_MODEL = "deepseek-v4-flash"
VL_MODEL = "qwen3-vl-flash"

def load_metadata_v3(metadata_path: str) -> Dict[str, Any]:
    """加载 metadata_v3.json，返回 {filename: item} 映射"""
    if not Path(metadata_path).exists():
        return {}
    with open(metadata_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {item['filename']: item for item in data}

def is_fully_processed(output_dir: Path) -> bool:
    """检查 ai_analysis_v2.txt 和 summary.txt 是否均存在且 >2KB"""
    ai_file = output_dir / "ai_analysis_v2.txt"
    summary_file = output_dir / "summary.txt"
    if ai_file.exists() and summary_file.exists():
        if ai_file.stat().st_size > 2048 and summary_file.stat().st_size > 1024:
            return True
    return False

def read_md_content(base_dir: Path, base_name: str) -> Optional[str]:
    """读取 auto 目录下的 .md 文件内容"""
    auto_dir = base_dir / "auto"
    md_files = list(auto_dir.glob("*.md"))
    if not md_files:
        print(f"⚠️ 未找到 {auto_dir} 下的 .md 文件")
        return None
    md_file = md_files[0]
    try:
        return md_file.read_text(encoding='utf-8')
    except Exception as e:
        print(f"❌ 读取 {md_file} 失败: {e}")
        return None

def list_image_files(image_dir: Path) -> List[Path]:
    """列出 images 目录下的图片文件"""
    if not image_dir.exists():
        return []
    return sorted([p for p in image_dir.iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']])

def extract_referenced_images(md_content: str, image_dir: Path) -> List[Path]:
    """
    从Markdown内容中提取所有引用的图片路径，并返回对应的Path对象列表。
    """
    # 匹配Markdown中的图片引用，如 ![alt](path/to/image.png)
    pattern = re.compile(r'!\[.*?\]\((.*?)\)', re.IGNORECASE)
    image_refs = pattern.findall(md_content)
    print(f"   - 从Markdown中提取到的图片引用: {image_refs}")
    
    # 将相对路径转换为绝对路径，并检查文件是否存在
    resolved_paths = []
    for ref in image_refs:
        # 尝试构建完整路径，考虑相对路径
        full_path = image_dir / ref
        if full_path.exists():
            resolved_paths.append(full_path)
        else:
            print(f"   - 警告: 引用的图片路径不存在: {full_path}")
    print(f"   - 解析后存在的图片路径: {[p.name for p in resolved_paths]}")
    return resolved_paths

def get_context_around_image(md_content: str, image_filename: str, context_length: int = 2000) -> str:
    """
    在给定的Markdown内容中查找特定图片，并返回其前后指定长度的上下文。
    """
    # 使用正则表达式进行模糊匹配，同时忽略大小写
    pattern = re.compile(r'(!\[.*?\]\()?([^\s\)]*?)' + re.escape(image_filename) + r'([^\s\)]*?\))?', re.IGNORECASE)
    matches = pattern.finditer(md_content)

    found_match = False
    context = ""
    for match in matches:
        img_tag_full = match.group(0)
        start_index = match.start()
        
        # 计算开始和结束位置以获取上下文
        start_context = max(0, start_index - context_length)
        end_context = min(len(md_content), start_index + len(img_tag_full) + context_length)
        
        context = md_content[start_context:end_context]
        found_match = True
        break # 只处理第一个匹配项

    if not found_match:
        print(f"   - 警告: 在Markdown中未找到图片 {image_filename} 的引用")
        return "未找到对应的图片"

    return context

def generate_image_caption(image_path: Path, paper_title: str, md_content: str) -> str:
    print(f"   - 正在处理图片: {image_path.name}")
    # 获取图片周围的上下文
    context = get_context_around_image(md_content, image_path.name)
    if context == "未找到对应的图片":
        print(f"   - 未能获取图片 {image_path.name} 的上下文，跳过处理")
        return "[图注生成失败: 未在文档中找到图片引用或上下文]"

    prompt = (
        f"你正在分析一篇题为《{paper_title}》的学术论文。\n"
        "请根据这张图片获文本扫描件及其上下文节选内容，生成一段 50–300 字的学术性图注（figure caption），"
        "描述图中展示的数据、方法、结果或结构，并尽可能联系论文上下文。\n"
        "如果图片内容为公式，请说明""该图片内容为一公式，其内容如下：""，并使用LaTeX格式转写公示内容，无需给出图注和说明。\n"
        "如果内容为文本扫描，请直接说明""上传内容为文本，其内容如下""，然后给出文本内容，无需给出说明。 \n"
        "不要编造未在图中出现的信息,请用上下文使用的同一语种（中文/英文）进行图注。\n\n"
        f"{context}"
    )
    
    try:
        # 检查图片路径是否存在
        if not image_path.exists():
            print(f"   - 错误: 图片文件不存在: {image_path.absolute()}")
            return "[图注生成失败: 图片文件不存在]"
        
        response = MultiModalConversation.call(
            model=VL_MODEL,
            messages=[
                {
                    'role': 'user',
                    'content': [
                        {'image': f'file://{image_path.absolute()}'},
                        {'text': prompt}
                    ]
                }
            ],
            max_tokens=2048
        )

        usage = response.usage
        print(f"  📊 [Qwen3-VL] 分析 | "
              f"输入: {usage.get('input_tokens', 'N/A')} tokens, "
              f"输出: {usage.get('output_tokens', 'N/A')} tokens, "
              f"请求ID: {response.request_id}")

        text = response.output.choices[0].message.content[0]['text']
        print(f"   - 模型返回的图注: {text[:100]}...")
        return text.strip()
    except Exception as e:
        print(f"  ❌ [Qwen3-VL] 图 {image_path.name} 调用失败: {e}")
        return f"[图注生成失败: {str(e)}]"

def call_qwen_plus(prompt: str) -> str:
    try:
        response = Generation.call(
            model='deepseek-v4-flash',
            prompt=prompt,
            temperature=0.0,
            max_tokens=5600,
        )
        if response.status_code != 200:
            raise RuntimeError(f"{response.code}: {response.message}")
        # 提取实际文本内容
        text = response.output.choices[0].message.content
        return text.strip()
    except Exception as e:
        print(f"❌ Qwen-Plus 调用失败: {e}")
        return f"[ERROR] {str(e)}"

def fuzzy_match(key: str, target_dict: Dict) -> Any:
    """模糊匹配键名"""
    key_lower = key.lower()
    
    # 定义模糊匹配规则
    match_rules = {
        'author': ['author', 'authors'],
        'title': ['title'],
        'journal': ['journal', 'publication'],
        'year': ['year', 'publication_year'],
        'ocr_quality_scores': ['ocr_quality_scores']
    }
    
    for canonical_key, possible_keys in match_rules.items():
        if key_lower in [k.lower() for k in possible_keys]:
            for k in possible_keys:
                if k in target_dict:
                    return target_dict[k]
    
    # 如果没有匹配规则，直接尝试访问
    if key in target_dict:
        return target_dict[key]
    
    return None

def generate_paper_id(title: str) -> str:
    return hashlib.sha256(title.encode('utf-8')).hexdigest()[:16]

def load_name_mapping(name_json_path: str = "./name.json") -> Dict[str, str]:
    """加载 name.json，返回 English_Name -> Chinese_Name 映射"""
    path = Path(name_json_path)
    if not path.exists():
        print(f"⚠️ 未找到 {name_json_path}，跳过术语映射")
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        mapping = {}
        for item in data:
            en = item.get("English_Name", "").strip()
            zh = item.get("Chinese_Name", "").strip()
            if en and zh:
                mapping[en] = zh
        print(f"✅ 成功加载 {len(mapping)} 个术语翻译")
        return mapping
    except Exception as e:
        print(f"❌ 加载 name.json 失败: {e}")
        return {}

def extract_terms_from_md(md_content: str, term_mapping: Dict[str, str]) -> Dict[str, str]:
    """
    扫描 md_content，找出所有出现在 term_mapping 中的英文术语（不区分大小写匹配）
    返回实际出现的 {英文: 中文} 映射
    注意：返回的 key 仍为原始 term_mapping 中定义的大写形式
    """
    found_terms = {}
    content_lower = md_content.lower()  # 预先转小写用于比较

    for eng, chn in term_mapping.items():
        if eng.lower() in content_lower:
            found_terms[eng] = chn  # 注意：保存的是原始英文名（如 "BERT"）

    if found_terms:
        print(f"🔍 发现 {len(found_terms)} 个已知术语: {list(found_terms.keys())}")
    return found_terms

def main():
    current_dir = Path(".")
    output_root = current_dir / "output"
    metadata_path = current_dir / "metadata_v3.json"
    # 加载术语映射
    name_mapping = load_name_mapping("./name.json")

    # 加载已有元数据
    existing_meta = load_metadata_v3(str(metadata_path))
    processed_filenames = set(existing_meta.keys())

    # 收集所有四位数字目录
    new_entries = []
    for item in sorted(output_root.iterdir()):
        if not (item.is_dir() and item.name.isdigit() and len(item.name) == 4):
            continue

        filename = f"{item.name}.pdf"
        print(f"\n--- 检查文献: {filename} ---")

        # 跳过已记录的
        #if filename in processed_filenames:
        #    print("  → 已在 metadata_v3.json 中，跳过")
        #    continue

        # 跳过已完整处理的
        if is_fully_processed(item):
            print("  → 已存在完整分析结果，跳过")
            # 但仍需从 ai_analysis_v2.txt 中提取元数据并加入 metadata_v3
            ai_file = item / "ai_analysis_v2.txt"
            with open(ai_file, 'r', encoding='utf-8') as f:
                content = f.read()
            json_part = content.split('<总结开始>')[0].strip()
            try:
                ai_data = json.loads(json_part)
                # 构造 metadata 条目（使用模糊匹配）
                entry = {
                    "filename": filename,
                    "author": ", ".join(fuzzy_match("author", ai_data) or []) if fuzzy_match("author", ai_data) else "",
                    "title": fuzzy_match("title", ai_data) or "",
                    "journal": fuzzy_match("journal", ai_data) or "",
                    "year": str(fuzzy_match("year", ai_data)) if fuzzy_match("year", ai_data) else "",
                    "doi": "",
                    "ocr_quality_scores": fuzzy_match("ocr_quality_scores", ai_data) or {}
                }
                new_entries.append(entry)
                print("  → 从已有分析中提取元数据")
            except Exception as e:
                print(f"  → 解析已有分析失败: {e}")
            continue

        # 读取 Markdown 内容
        md_content = read_md_content(item, item.name)
        if not md_content:
            print("  → 无有效 Markdown 内容，跳过")
            continue

        # 提取图片路径
        image_dir = item / "auto"   # 根据你描述的结构
        print(f"   - 正在从 Markdown 中解析引用的图片...")
        image_paths = extract_referenced_images(md_content, image_dir)

        if not image_paths:
            print(f"   - 未在 Markdown 中找到任何有效的图片引用，跳过图片处理步骤。")
            captions_text = "无图像或图注生成失败。"
        else:
            # 第一阶段：为每张引用的图生成图注
            print(f"   - 发现 {len(image_paths)} 张引用的图片，开始生成图注...")
            image_captions = []

            # 调整并发数量
            max_workers = min(10, len(image_paths))
            print(f"   - 使用 {max_workers} 个线程池处理图片...")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_img = {executor.submit(generate_image_caption, img_path, item.name, md_content): img_path for img_path in image_paths}
                
                for future in as_completed(future_to_img):
                    img_path = future_to_img[future]
                    try:
                        caption = future.result()
                        print(f"  - 处理完成: {img_path.name}")
                        image_captions.append({
                            "image": img_path.name,
                            "caption": caption
                        })
                    except Exception as exc:
                        print(f"  ❌ 图 {img_path.name} 注释失败: {exc}")

            # 构造图注文本块
            captions_text = "\n\n".join(
                f"[图 {i+1}: {item['image']}]\n{item['caption']}"
                for i, item in enumerate(image_captions)
            ) if image_captions else "无图像或图注生成失败。"
            print(f"   - 生成了 {len(image_captions)} 个有效图注。")

        # 提取术语并构造术语参考文本
        detected_terms = extract_terms_from_md(md_content, name_mapping)
        terms_text = ""
        if detected_terms:
            terms_list = "\n".join([f"- {eng} → {chn}" for eng, chn in detected_terms.items()])
            terms_text = f"\n\n【术语翻译参考】\n以下是在文中检测到的专业术语及其官方中文翻译，请你在理解和生成内容时优先采用这些译法：\n{terms_list}\n"
        else:
            terms_text = "\n\n【术语翻译参考】\n未检测到预定义术语。"

        # 构造上下文用于模型输入
        full_context = f"""OCR 识别文本（Markdown）：
{md_content[:200000]}  <!-- 截断避免超限 -->

图像图注（由 Qwen3-VL-Flash 生成）：
{captions_text}{terms_text}"""

        final_prompt = f"""你是一位严谨的学术评审专家。请基于以下提供的论文信息完成三项任务。{terms_text}

**任务一：OCR 质量评估和文献信息提取（严格基于文本本身）**  
仅从文本内在特征出发（不要假设原始内容），按以下五个维度对 OCR 识别质量进行评分（满分 10 分，最小分度值0.5分，使用严格的评分标准）：
1. 结构完整性（1分）：是否包含标题、摘要、引言、方法、结果、参考文献等基本学术结构？  
2. Markdown格式合理性（1分）：标题层级、列表、表格、数学公式等是否符合 Markdown 规范？  
3. 语言连贯性（3分）：句子是否通顺？是否存在乱码、碎片词、无意义字符或语义断裂？  段落与段落之间是否有关联？是否错位？
4. 学术元素可读性（3分）：公式、图表标题、参考文献条目、专业术语是否清晰可辨？  
5. 异常模式（2分）：是否存在典型 OCR 错误（如字母/数字混淆、断行错位、空格缺失、符号替换等）？

请以如下 JSON 格式输出评估和文献信息结果（仅包含以下字段，不添加解释，也不要添加额外的字段）：
{{
  "paper_id": "{generate_paper_id(item.name)}",
  "title": "不包含公式格式的论文标题",
  "authors": ["作者1", "作者2"],
  "journal": "期刊名称",
  "publication_year": 2023,
  "doi": "doi信息",
  "ocr_quality_scores": {{
    "structure_completeness": 0.5,
    "markdown_formatting": 1.0,
    "language_coherence": 2.5,
    "academic_elements_legibility": 3.0,
    "anomaly_patterns": 1.5,
    "total_score": 8.5
  }}
}}
说明：title项不要翻译；authors项最多给出三名作者。

**任务二：中文文献亮点与贡献总结**  
基于可识别的论文内容（尤其是摘要、引言和结论部分），用中文撰写一篇 800–1200 字的总结，要求包括：
- 研究背景与科学问题的重要性；
- 所采用的核心方法或技术创新点；
- 主要发现或实验结果；
- 该工作对相关领域的贡献或启示；
- （若可识别）模型或数据的局限性。

总结需逻辑清晰、术语准确、避免主观评价，忠实反映原文意图。若原文存在大量关键部分缺失导致无法判断，请在总结开头明确说明"因OCR文本不完整，以下分析基于有限内容推断"并说明可能缺失哪些部分。

**任务三：文献关键要点**  
基于可识别的论文内容，使用下列示例中的格式输出文献的关键要点：
一、涉及海区或坐标：
    1.阿蒙森海
    2.别林斯高晋海
    3.(120W,65S)
    4.Dotson海槽
二、使用数据：
    1.卫星遥感：风云四号红外遥感数据，2022年-2024年
    2.潜标数据
三、使用算法：
    1.K-Means算法
四、研究对象：
    1.中尺度涡
    2.mCDW
五、模型/算法关键参数（如有）
    1.使用了MITgcm模型进行模拟，分辨率为xx……
    2.算法使用了xx参数，迭代次数为xx，收敛阈值为xx……
    3.
六、研究对象时间范围：
    1.2018年
    2.2022-2024年
七、其他：
    1.其他使得论文工作独特的内容和创新点
    2.
    

先输出 JSON 评估结果，紧接着输出中文总结，两者之间插入<总结开始>作为分隔符，随后输出文献关键要点，总结和要点之间插入<要点>作为分隔符。三项任务输出的总长度不超过3000字符（一个汉字计2字符），输出的总结和要点不需要遵守markdown格式，仅作纯文本输出。不要使用```等标识符标记json部分和文本部分。

---以下是论文的完整上下文信息：
{full_context}
"""

        print(f"  → 准备调用 {TEXT_MODEL}，上下文长度: {len(full_context)} 字符")
        print(f"  → 最终提示长度: {len(final_prompt)} 字符")
        result = call_qwen_plus(final_prompt)

        # 保存原始结果
        ai_analysis_file = item / "ai_analysis_v2.txt"
        ai_analysis_file.write_text(result, encoding='utf-8')

        # 分割 JSON 和总结
        parts = result.split('<总结开始>', 1)
        json_part = parts[0].strip()
        summary_part = parts[1].strip() if len(parts) > 1 else "[总结生成失败]"

        summary_file = item / "summary.txt"
        summary_file.write_text(summary_part, encoding='utf-8')

        # 解析 JSON 并构造 metadata 条目（使用模糊匹配）
        try:
            ai_data = json.loads(json_part)
            entry = {
                "filename": filename,
                "author": ", ".join(fuzzy_match("author", ai_data) or []) if fuzzy_match("author", ai_data) else "",
                "title": fuzzy_match("title", ai_data) or "",
                "journal": fuzzy_match("journal", ai_data) or "",
                "year": str(fuzzy_match("year", ai_data)) if fuzzy_match("year", ai_data) else "",
                "doi": "",
                "ocr_quality_scores": fuzzy_match("ocr_quality_scores", ai_data) or {}
            }
            new_entries.append(entry)
            print(f"  → 成功处理，标题: {entry['title'][:50]}...")
        except Exception as e:
            print(f"  → 解析结果失败: {e}")
            # 仍保留原始结构
            new_entries.append({
                "filename": filename,
                "author": "",
                "title": "",
                "journal": "",
                "year": "",
                "doi": "",
                "ocr_quality_scores": {}
            })

    # 更新 metadata_v3.json
    all_metadata = list(existing_meta.values()) + new_entries
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 共新增 {len(new_entries)} 条文献记录，metadata_v3.json 已更新！")

if __name__ == "__main__":
    main()



