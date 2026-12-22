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
cd $S

echo "###### step2 train start $(date +%H:%M:%S)"
$E/bin/python train.py --iterations 1000 --save_iterations 500 --test_iterations 500 \
  -s $R/data/sparfels3 -m $R/logs/sparfels_out -r 1 --optim_pose > /root/logs/spar_train.log 2>&1
echo "###### step2 rc=$? $(date +%H:%M:%S)"
tail -3 /root/logs/spar_train.log
ls $R/logs/sparfels_out/point_cloud 2>/dev/null

echo "###### step3 render start"
$E/bin/python render.py -m $R/logs/sparfels_out -s $R/data/sparfels3 > /root/logs/spar_render.log 2>&1
echo "###### step3 rc=$?"
tail -3 /root/logs/spar_render.log
echo "###### DONE"
