import os
import shutil
import sys
from pathlib import Path

def get_next_index(pdf_dir: Path) -> int:
    """获取当前目录下最大的四位数字编号 + 1"""
    max_index = -1
    for file in pdf_dir.glob("????.pdf"):
        try:
            idx = int(file.stem)
            if idx > max_index:
                max_index = idx
        except ValueError:
            continue
    return max_index + 1

def build_size_to_existing_file_map(dst_dir: Path):
    """构建 {文件大小: Path} 映射，用于快速查重和输出重复源"""
    size_map = {}
    for f in dst_dir.glob("????.pdf"):
        if f.is_file():
            size = f.stat().st_size
            # 如果多个文件同大小，只记录第一个（足够用于提示）
            if size not in size_map:
                size_map[size] = f
    return size_map

def copy_unique_pdfs(src_dir: Path, dst_dir: Path, start_index: int):
    """复制 src_dir 中所有 PDF 到 dst_dir，跳过重复大小的文件，返回实际复制的文件列表"""
    size_to_existing = build_size_to_existing_file_map(dst_dir)
    copied_files = []
    current_index = start_index

    for pdf_file in src_dir.rglob("*.pdf"):
        if not pdf_file.is_file():
            continue
        size = pdf_file.stat().st_size

        if size in size_to_existing:
            existing_file = size_to_existing[size]
            print(f"⚠️ 重复跳过: '{pdf_file}' 与已存在文件 '{existing_file}' 大小相同 ({size} 字节)")
            continue

        # 生成新文件名
        new_name = f"{current_index:04d}.pdf"
        dst_file = dst_dir / new_name

        # 复制文件
        shutil.copy2(pdf_file, dst_file)
        print(f"✅ 复制: {pdf_file} -> {dst_file}")

        # 记录新文件（防止后续同批文件重复）
        size_to_existing[size] = dst_file
        copied_files.append(dst_file)
        current_index += 1

    return copied_files

def group_files_into_dirs(copied_files, base_dir: Path, date_str: str):
    """将 copied_files 每group_size个一组，放入 yyyymmdd_<order> 目录"""
    group_size = 5
    for i in range(0, len(copied_files), group_size):
        group = copied_files[i:i + group_size]
        order = (i // group_size) + 1
        new_dir = base_dir / f"{date_str}_{order}"
        new_dir.mkdir(exist_ok=True)
        for f in group:
            shutil.copy2(f, new_dir / f.name)
        print(f"📁 创建分组目录: {new_dir}，包含 {len(group)} 个文件")

def main():
    if len(sys.argv) != 2:
        print("用法: python import_pdfs.py <输入目录>")
        sys.exit(1)

    input_dir = Path(sys.argv[1]).resolve()
    if not input_dir.is_dir():
        print(f"错误: 输入路径 '{input_dir}' 不是有效目录")
        sys.exit(1)

    current_dir = Path(".").resolve()

    # 步骤1: 获取下一个编号
    next_index = get_next_index(current_dir)
    print(f"📌 下一个PDF编号: {next_index:04d}")

    # 步骤2: 复制不重复的PDF，并输出重复详情
    copied = copy_unique_pdfs(input_dir, current_dir, next_index)
    if not copied:
        print("ℹ️ 没有新文件需要复制。")
        return

    # 步骤3: 按4个一组分组到新目录
    from datetime import datetime
    today = datetime.now().strftime("%Y%m%d")
    group_files_into_dirs(copied, current_dir, today)

    print("\n✅ 所有任务完成！")

if __name__ == "__main__":
    main()