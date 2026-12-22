#!/bin/bash
R=/root/autodl-tmp/3dface
S=$R/algorithm/Sparfels
E=$R/envs/sparfels
export CUDA_VISIBLE_DEVICES=0
export CUDAHOSTCXX=/usr/bin/g++ CXX=/usr/bin/g++
export CUDA_HOME=$E
export PATH=$E/bin:/usr/bin:/bin
export PYTHONPATH="$S:$S/utils:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TMPDIR=/root/autodl-tmp/tmp

echo "###### 修复 matplotlib 版本兼容"
$E/bin/pip install --no-cache-dir -q "matplotlib<3.10" 2>&1 | tail -2
$E/bin/python -c "import matplotlib; print('matplotlib', matplotlib.__version__)"

cd $S
echo "###### step2 train (save@500)"
$E/bin/python train.py --iterations 1000 --save_iterations 500 --test_iterations 100 \
  -s $R/data/sparfels3 -m $R/logs/sparfels_out -r 1 --optim_pose 2>&1 | tail -3
echo "###### step2 rc=$?"
ls $R/logs/sparfels_out/point_cloud 2>/dev/null

echo "###### step3 render"
$E/bin/python render.py -m $R/logs/sparfels_out -s $R/data/sparfels3 2>&1 | tail -3
echo "###### step3 rc=$?"
echo "###### DONE"
