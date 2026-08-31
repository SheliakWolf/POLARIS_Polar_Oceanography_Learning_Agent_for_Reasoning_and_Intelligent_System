import os
import json
import shutil

def main():
    output_dir = './output'
    database_dir = './database'
    metadata_file = './metadata_v3.json'

    # 读取 metadata_v3.json
    with open(metadata_file, 'r', encoding='utf-8') as f:
        metadata_list = json.load(f)

    # 构建以四位数字为 key 的 metadata 字典
    metadata_dict = {}
    for item in metadata_list:
        filename = item.get('filename')
        if filename and filename.endswith('.pdf'):
            key = filename[:-4]  # 去掉 .pdf 后缀，如 '0000.pdf' → '0000'
            metadata_dict[key] = item

    # 创建 database 目录
    os.makedirs(database_dir, exist_ok=True)

    # 遍历 output 下的每个子目录
    for dirname in sorted(os.listdir(output_dir)):
        dir_path = os.path.join(output_dir, dirname)
        if not os.path.isdir(dir_path):
            continue

        # 确保 dirname 是四位数字
        if not (dirname.isdigit() and len(dirname) == 4):
            continue

        # 获取对应的 metadata
        meta = metadata_dict.get(dirname)
        if meta is None:
            print(f"警告: {dirname} 在 metadata_v3.json 中未找到，跳过。")
            continue

        # 序列化 metadata 为 JSON 字符串（带换行）
        meta_str = json.dumps(meta, ensure_ascii=False, indent=2)

        # 处理 summary.txt
        summary_src = os.path.join(dir_path, 'summary.txt')
        if os.path.isfile(summary_src):
            summary_dst = os.path.join(database_dir, f"{dirname}_summary.txt")
            with open(summary_src, 'r', encoding='utf-8') as src_f, \
                 open(summary_dst, 'w', encoding='utf-8') as dst_f:
                dst_f.write(meta_str + '\n\n')
                shutil.copyfileobj(src_f, dst_f)
        else:
            print(f"警告: {summary_src} 不存在，跳过 summary 处理。")

        # 处理 auto 下的 .md 文件
        auto_dir = os.path.join(dir_path, 'auto')
        if os.path.isdir(auto_dir):
            md_files = [f for f in os.listdir(auto_dir) if f.endswith('.md')]
            if len(md_files) == 1:
                md_file = md_files[0]
                md_src = os.path.join(auto_dir, md_file)
                md_dst = os.path.join(database_dir, f"{dirname}_md.txt")
                with open(md_src, 'r', encoding='utf-8') as src_f, \
                     open(md_dst, 'w', encoding='utf-8') as dst_f:
                    dst_f.write(meta_str + '\n\n')
                    shutil.copyfileobj(src_f, dst_f)
            elif len(md_files) == 0:
                print(f"警告: {auto_dir} 中没有 .md 文件。")
            else:
                print(f"警告: {auto_dir} 中有多个 .md 文件，跳过处理。")
        else:
            print(f"警告: {auto_dir} 不存在或不是目录。")

    print("处理完成！")

if __name__ == '__main__':
    main()