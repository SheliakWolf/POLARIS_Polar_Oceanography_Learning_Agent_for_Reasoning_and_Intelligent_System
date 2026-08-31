#!/bin/bash
source /home/wolf/anaconda3/etc/profile.d/conda.sh
conda activate mineru1
mkdir -p /home/wolf/mineru_work
cd /home/wolf/mineru_work

SRC="/mnt/f/PhDworks/POLARISv1_凌泽/DSH/data/pdf"
echo "=== copying PDFs ==="
for id in 0220 0252 0470 1176 1961 1964 2306 2394 2598 2624 2625 2626 2627 2628 2629 2630 2631 2632 2913; do
  if [ -f "$SRC/$id.pdf" ]; then
    cp "$SRC/$id.pdf" . && echo "copied $id" || echo "FAIL_COPY $id"
  else
    echo "MISSING $id"
  fi
done
echo "=== copied pdf count ==="
ls *.pdf 2>/dev/null | wc -l

echo "=== mineru version ==="
mineru --version 2>&1 | head -3

echo "=== test mineru on 0252 ==="
mineru -p 0252.pdf -o ./output -d cuda -m auto --source modelscope -l en -b pipeline 2>&1 | tail -40
echo "=== check output ==="
find output -name "*.md" 2>/dev/null
ls -la output/0252/auto/ 2>/dev/null || echo "NO_AUTO_DIR_0252"
