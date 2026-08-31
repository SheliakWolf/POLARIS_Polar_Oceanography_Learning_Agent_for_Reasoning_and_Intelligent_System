#!/bin/bash
# 记得每一次使用前改数值嗷！
batch_count=2

cd ./

pwd

# 逐个进入每个 batch 目录，再返回原目录
for (( i=1; i<=batch_count; i++ )); do
    batch_dir="20260810_$i"
    echo batch_dir
    if [ -d "$batch_dir" ]; then
        echo "进入目录: $batch_dir"
        cd "$batch_dir" 

        echo "当前所在目录: $(pwd)"
        mineru -p ./ -o ../output -d cuda -m auto --source modelscope -l en -b pipeline
        cd ../
        echo "已返回原目录"
    fi
done

echo "所有操作完成。"
