#!/bin/bash
SRC=/home/wolf/mineru_work/output
DST="/mnt/f/PhDworks/POLARISv1_凌泽/DSH/data/database"
for id in 0470 2598 2624 2625 2626 2627 2628 2629 2630 2631 2632; do
  if [ -f "$SRC/$id/auto/$id.md" ]; then
    cp "$SRC/$id/auto/$id.md" "$DST/$id"_md.txt && echo "copied $id"
  else
    echo "MISSING_MD $id"
  fi
done
