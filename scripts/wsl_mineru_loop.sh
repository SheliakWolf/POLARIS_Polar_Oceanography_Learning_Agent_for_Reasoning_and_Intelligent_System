#!/bin/bash
source /home/wolf/anaconda3/etc/profile.d/conda.sh
conda activate mineru1
cd /home/wolf/mineru_work
mkdir -p output
RESULTS=/home/wolf/mineru_work/results.txt
> "$RESULTS"

for id in 0220 0252 0470 1176 1961 1964 2306 2394 2598 2624 2625 2626 2627 2628 2629 2630 2631 2632 2913; do
  echo "START $id $(date +%H:%M:%S)"
  if [ ! -f "$id.pdf" ]; then
    echo "RESULT $id MISSING_PDF" | tee -a "$RESULTS"
    continue
  fi
  timeout 600 mineru -p "$id.pdf" -o ./output -d cuda -m auto --source modelscope -l en -b pipeline > "/home/wolf/mineru_work/$id.log" 2>&1
  rc=$?
  if [ -f "output/$id/auto/$id.md" ]; then
    echo "RESULT $id SUCCESS" | tee -a "$RESULTS"
  else
    echo "RESULT $id FAIL rc=$rc" | tee -a "$RESULTS"
  fi
done
echo "ALL_DONE $(date +%H:%M:%S)"
