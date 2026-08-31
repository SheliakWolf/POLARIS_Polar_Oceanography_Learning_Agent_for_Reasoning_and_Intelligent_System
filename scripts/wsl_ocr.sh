#!/bin/bash
# 通用 mineru OCR（分组批量版）：把待处理 PDF 每 5 个一组放入临时目录，mineru 以目录为输入批量处理。
# 相比逐个 PDF 处理，目录批量只需加载一次模型，显著更快（参考 legacy/add_new_step2.sh）。
# 用法（在 WSL 里跑，自动激活 mineru1）：
#   bash scripts/wsl_ocr.sh 3699 3700 3701 ...
# 输出：/home/wolf/mineru_work/batch_N.log + F:/.../DSH/data/database/{id}_md.txt
source /home/wolf/anaconda3/etc/profile.d/conda.sh
conda activate mineru1
WORK=/home/wolf/mineru_work
mkdir -p "$WORK"
cd "$WORK"

SRC="/mnt/f/PhDworks/POLARISv1_凌泽/DSH/data/pdf"
DST="/mnt/f/PhDworks/POLARISv1_凌泽/DSH/data/database"
IMG="/mnt/f/PhDworks/POLARISv1_凌泽/DSH/data/images"
GROUP=5

ids=("$@")
total=${#ids[@]}
if [ "$total" -eq 0 ]; then
  echo "用法: bash scripts/wsl_ocr.sh <id1> <id2> ..."
  exit 1
fi

echo "共 $total 个 PDF，每 $GROUP 个一组"
for ((start=0; start<total; start+=GROUP)); do
  batch_no=$((start / GROUP + 1))
  batch_dir="$WORK/batch_$batch_no"
  rm -rf "$batch_dir"; mkdir -p "$batch_dir"
  for id in "${ids[@]:start:GROUP}"; do
    if [ -f "$SRC/$id.pdf" ]; then
      cp "$SRC/$id.pdf" "$batch_dir/$id.pdf"
    else
      echo "MISSING_PDF $id"
    fi
  done
  echo "=== batch $batch_no 开始 ==="
  mineru -p "$batch_dir" -o "$WORK/output" -d cuda -m auto --source modelscope -l en -b pipeline > "$WORK/batch_$batch_no.log" 2>&1
  for id in "${ids[@]:start:GROUP}"; do
    if [ -f "$WORK/output/$id/auto/$id.md" ]; then
      cp "$WORK/output/$id/auto/$id.md" "$DST/${id}_md.txt" && echo "RESULT $id MD_SUCCESS"
      if [ -d "$WORK/output/$id/auto/images" ]; then
        mkdir -p "$IMG/$id"
        cp "$WORK/output/$id/auto/images/"* "$IMG/$id/" 2>/dev/null
        echo "  $id 图片 $(ls "$IMG/$id" 2>/dev/null | wc -l) 张"
      fi
      rm -rf "$WORK/output/$id"
    else
      echo "RESULT $id FAIL_OCR（见 batch_$batch_no.log）"
    fi
  done
  rm -rf "$batch_dir"
done
echo "ALL_DONE"
