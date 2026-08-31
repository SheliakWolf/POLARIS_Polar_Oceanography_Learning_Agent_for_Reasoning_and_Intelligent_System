import os
import json
import shutil
import re
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

def fuzzy_match(key, target_dict):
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

def extract_json_and_summary(file_path):
    """从ai_analysis_v2.txt中提取JSON部分和总结部分"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 分割JSON和总结部分
    parts = content.split('<总结开始>')
    if len(parts) >= 2:
        json_part = parts[0].strip()
        summary_part = parts[1].strip()
    else:
        json_part = content.strip()
        summary_part = ""
    
    # 解析JSON部分
    try:
        json_data = json.loads(json_part)
    except json.JSONDecodeError:
        print(f"无法解析JSON: {file_path}")
        json_data = {}
    
    return json_data, summary_part

def copy_pdf_files_without_dirs(pdf_files, output_dir):
    """将没有对应目录的PDF文件复制到新的目录中"""
    copied_files = []
    dir_counter = 1
    
    for pdf_file in pdf_files:
        filename = Path(pdf_file).name
        expected_dir = output_dir / filename.replace('.pdf', '')
        
        if not expected_dir.exists():
            new_dir = output_dir / f"file{dir_counter}"
            new_dir.mkdir(exist_ok=True)
            new_file_path = new_dir / filename
            shutil.copy2(pdf_file, new_file_path)
            copied_files.append(filename)
            dir_counter += 1
            print(f"已复制 {filename} 到 {new_dir}")
    
    return copied_files

def main():
    current_dir = Path('.')
    output_dir = current_dir / 'output'
    
    # 获取所有PDF文件
    pdf_files = list(current_dir.glob('*.pdf'))
    
    # 读取metadata.json
    metadata_path = current_dir / 'metadata.json'
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # 步骤1：复制没有对应目录的PDF文件
    copied_files = copy_pdf_files_without_dirs(pdf_files, output_dir)
    
    # 创建checkout.txt用于记录合并过程
    checkout_path = current_dir / 'checkout.txt'
    with open(checkout_path, 'w', encoding='utf-8') as checkout_file:
        checkout_file.write("文件合并过程记录\n")
        checkout_file.write("="*50 + "\n\n")
    
    # 准备合并后的元数据
    merged_metadata = []
    
    # 收集所有OCR质量分数用于绘图
    ocr_scores = []
    
    # 处理metadata.json中的每个条目
    for entry in metadata:
        filename = entry['filename']
        file_path = current_dir / filename
        expected_dir = output_dir / filename.replace('.pdf', '')
        
        # 初始化合并结果
        merged_entry = {
            "filename": filename,
            "author": "",
            "title": "",
            "journal": "",
            "year": "",
            "ocr_quality_scores": {}
        }
        
        # 检查是否有对应的目录和ai_analysis_v2.txt
        ai_analysis_path = expected_dir / 'ai_analysis_v2.txt'
        if expected_dir.exists() and ai_analysis_path.exists():
            # 读取ai_analysis_v2.txt
            ai_data, summary = extract_json_and_summary(ai_analysis_path)
            
            # 提取总结并保存到summary.txt
            summary_path = expected_dir / 'summary.txt'
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(summary)
            
            # 从ai_analysis中提取OCR质量分数
            ocr_quality_scores = fuzzy_match('ocr_quality_scores', ai_data)
            if ocr_quality_scores:
                if isinstance(ocr_quality_scores, dict) and 'total_score' in ocr_quality_scores:
                    ocr_scores.append(ocr_quality_scores['total_score'])
            
            # 优先使用ai_analysis_v2.txt中的内容
            author = fuzzy_match('author', ai_data)
            if author is not None:
                if isinstance(author, list):
                    merged_entry['author'] = ', '.join(author)
                else:
                    merged_entry['author'] = str(author)
            
            title = fuzzy_match('title', ai_data)
            if title is not None:
                merged_entry['title'] = str(title)
            
            journal = fuzzy_match('journal', ai_data)
            if journal is not None:
                merged_entry['journal'] = str(journal)
            
            year = fuzzy_match('year', ai_data)
            if year is not None:
                merged_entry['year'] = str(year)
            
            if ocr_quality_scores:
                merged_entry['ocr_quality_scores'] = ocr_quality_scores
        
        # 如果ai_analysis_v2.txt中没有某些字段，则使用metadata.json中的内容
        for key in ['author', 'title', 'journal', 'year']:
            if not merged_entry[key]:  # 如果为空字符串
                if key in entry and entry[key]:
                    merged_entry[key] = entry[key]
        
        # 添加到合并后的元数据
        merged_metadata.append(merged_entry)
        
        # 记录合并过程
        with open(checkout_path, 'a', encoding='utf-8') as checkout_file:
            checkout_file.write(f"文件: {filename}\n")
            checkout_file.write(f"  原始metadata - 作者: {entry.get('author', '')}, 标题: {entry.get('title', '')}\n")
            if expected_dir.exists() and ai_analysis_path.exists():
                ai_data, _ = extract_json_and_summary(ai_analysis_path)
                ai_author = fuzzy_match('author', ai_data)
                ai_title = fuzzy_match('title', ai_data)
                checkout_file.write(f"  AI分析 - 作者: {ai_author}, 标题: {ai_title}\n")
            checkout_file.write(f"  最终结果 - 作者: {merged_entry['author']}, 标题: {merged_entry['title']}\n")
            checkout_file.write("-" * 30 + "\n")
    
    # 处理没有在metadata.json中但有对应目录的PDF文件
    for pdf_file in pdf_files:
        filename = pdf_file.name
        expected_dir = output_dir / filename.replace('.pdf', '')
        
        # 检查是否已经在merged_metadata中
        if not any(item['filename'] == filename for item in merged_metadata):
            ai_analysis_path = expected_dir / 'ai_analysis_v2.txt'
            if expected_dir.exists() and ai_analysis_path.exists():
                # 读取ai_analysis_v2.txt
                ai_data, summary = extract_json_and_summary(ai_analysis_path)
                
                # 提取总结并保存到summary.txt
                summary_path = expected_dir / 'summary.txt'
                with open(summary_path, 'w', encoding='utf-8') as f:
                    f.write(summary)
                
                # 从ai_analysis中提取OCR质量分数
                ocr_quality_scores = fuzzy_match('ocr_quality_scores', ai_data)
                if ocr_quality_scores:
                    if isinstance(ocr_quality_scores, dict) and 'total_score' in ocr_quality_scores:
                        ocr_scores.append(ocr_quality_scores['total_score'])
                
                # 创建新的条目
                new_entry = {
                    "filename": filename,
                    "author": "",
                    "title": "",
                    "journal": "",
                    "year": "",
                    "ocr_quality_scores": {}
                }
                
                # 使用ai_analysis_v2.txt中的内容
                author = fuzzy_match('author', ai_data)
                if author is not None:
                    if isinstance(author, list):
                        new_entry['author'] = ', '.join(author)
                    else:
                        new_entry['author'] = str(author)
                
                title = fuzzy_match('title', ai_data)
                if title is not None:
                    new_entry['title'] = str(title)
                
                journal = fuzzy_match('journal', ai_data)
                if journal is not None:
                    new_entry['journal'] = str(journal)
                
                year = fuzzy_match('year', ai_data)
                if year is not None:
                    new_entry['year'] = str(year)
                
                if ocr_quality_scores:
                    new_entry['ocr_quality_scores'] = ocr_quality_scores
                
                merged_metadata.append(new_entry)
    
    # 保存合并后的元数据
    metadata_v2_path = current_dir / 'metadata_v2.json'
    with open(metadata_v2_path, 'w', encoding='utf-8') as f:
        json.dump(merged_metadata, f, ensure_ascii=False, indent=2)
    
    print(f"已生成 metadata_v2.json，包含 {len(merged_metadata)} 条记录")
    
    # 绘制OCR质量分数直方图
    if ocr_scores:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 使用支持英文的字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题
        
        plt.figure(figsize=(12, 8))
        plt.hist(ocr_scores, bins=15, edgecolor='black', linewidth=1.2)
        plt.title('OCR Quality Score Distribution Histogram', fontsize=16)
        plt.xlabel('OCR Quality Score', fontsize=14)
        plt.ylabel('Frequency', fontsize=14)
        plt.grid(axis='y', alpha=0.75)
        
        # 调整刻度标签字体大小
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        
        # 保存图像
        plt.savefig('ocr_quality_histogram.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"已生成OCR质量评分直方图，共 {len(ocr_scores)} 个评分")
    else:
        print("没有找到OCR质量评分数据")

if __name__ == "__main__":
    main()



