import os
import json
import re
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# 全局变量（只读，用于子进程共享）
global_pattern = None
global_pattern_to_id = None

def init_worker(pattern, pattern_to_id):
    """初始化每个 worker 进程的全局变量"""
    global global_pattern, global_pattern_to_id
    global_pattern = pattern
    global_pattern_to_id = pattern_to_id

def process_file(md_file):
    """处理单个 Markdown 文件，返回该文件中各 term_id 的出现次数（局部计数）"""
    global global_pattern, global_pattern_to_id
    with open(md_file, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read().lower()

    matches = re.findall(global_pattern, content)
    local_count = defaultdict(int)
    for match in matches:
        term_id = global_pattern_to_id.get(match)
        if term_id:
            local_count[term_id] += 1
    return dict(local_count)

def load_terms(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    terms = []
    for item in data:
        en_names = [name.strip().lower() for name in item['English_Name'].split(',')]
        ch_name = item['Chinese_Name']
        term_id = item['id']
        terms.append((term_id, ch_name, en_names))

    def max_len(term):
        return max(len(name) for name in term[2])
    
    terms.sort(key=max_len, reverse=True)
    return terms

def find_md_files(root_dir):
    md_files = []
    output_dir = os.path.join(root_dir, 'output')
    if not os.path.exists(output_dir):
        raise FileNotFoundError(f"目录 {output_dir} 不存在")
    
    for subdir in os.listdir(output_dir):
        auto_dir = os.path.join(output_dir, subdir, 'auto')
        if os.path.isdir(auto_dir):
            for file in os.listdir(auto_dir):
                if file.endswith('.md'):
                    md_files.append(os.path.join(auto_dir, file))
    return md_files

def count_term_occurrences_parallel(md_files, terms):
    # 构建 pattern_to_id 映射
    pattern_to_id = {}
    for term_id, ch_name, en_names in terms:
        for en in en_names:
            if en not in pattern_to_id:
                pattern_to_id[en] = term_id

    all_keywords = sorted(pattern_to_id.keys(), key=len, reverse=True)
    escaped_keywords = [re.escape(kw) for kw in all_keywords]
    pattern = r'\b(?:' + '|'.join(escaped_keywords) + r')\b'

    # 初始化全局计数器
    total_count = defaultdict(int)
    id_info = {term[0]: (term[1], term[2]) for term in terms}

    # 使用多进程并行处理，针对24核CPU优化
    num_workers = min(24, len(md_files))  # 限制为24个进程，避免进程过多开销
    print(f"使用 {num_workers} 个CPU核心进行并行处理...")

    with Pool(processes=num_workers, initializer=init_worker, initargs=(pattern, pattern_to_id)) as pool:
        # 使用tqdm显示进度条
        results = list(tqdm(pool.imap(process_file, md_files), total=len(md_files), desc="处理文件"))

    # 合并结果
    for local_count in results:
        for term_id, count in local_count.items():
            total_count[term_id] += count

    return total_count, id_info

def main():
    root = '.'
    json_path = os.path.join(root, 'name.json')
    
    if not os.path.exists(json_path):
        raise FileNotFoundError("未找到 name.json 文件")

    terms = load_terms(json_path)
    md_files = find_md_files(root)
    
    if not md_files:
        print("未找到任何 .md 文件")
        return

    print(f"共找到 {len(md_files)} 个 Markdown 文件，开始并行统计...")

    count_by_id, id_info = count_term_occurrences_parallel(md_files, terms)

    # 输出结果
    sorted_ids = sorted(count_by_id.keys())
    print("\n{:<12} {:<30} {:<50} {:<10}".format("ID", "中文名", "英文名", "频次"))
    print("-" * 90)
    for tid in sorted_ids:
        ch_name, en_names = id_info[tid]
        en_str = ", ".join(en_names)
        freq = count_by_id[tid]
        print(f"{tid:<12} {ch_name:<30} {en_str:<50} {freq:<10}")

if __name__ == '__main__':
    main()



