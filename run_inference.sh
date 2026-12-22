#!/bin/bash
# MoFaNeRF inference 一键脚本（环境由 CodeBuddy 配置）
# 用法: bash run_inference.sh [图片目录] [图片文件名]
#       默认: bash run_inference.sh ./data/fit/ 1.png
# 结果: <图片目录>/fitting/segRelRes_<名字>/           拟合结果与过程快照
#       <图片目录>/fitting/segRelRes_<名字>/render/    新视角渲染
set -e

ROOT=/root/autodl-tmp/mofanerf
PYENV=/root/autodl-tmp/envs/mofanerf
IMGDIR=${1:-./data/fit/}
IMG=${2:-1.png}
IMGDIR=${IMGDIR%/}
NAME=$(basename "$IMG" .png)

cd "$ROOT"
export PYTHONPATH="$ROOT/tools"
export TMPDIR=/root/autodl-tmp/tmp

echo "[1/3] 预处理: $IMGDIR$IMG"
"$PYENV/bin/python" -u ./tools/wildData_preprocess.py --filePath "$IMGDIR/"

echo "[2/3] 拟合: $NAME (2000 iter)"
"$PYENV/bin/python" -u run_fit.py --filePath "$IMGDIR/segRelRes/$IMG"

echo "[3/3] 新视角渲染: $NAME"
"$PYENV/bin/python" -u run_fit.py --filePath "$IMGDIR/segRelRes/$IMG" --renderType rendering

echo "完成。结果目录: $ROOT/$IMGDIR/fitting/segRelRes_$NAME/"
