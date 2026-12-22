#!/bin/bash
R=/root/autodl-tmp/3dface
S=/root/autodl-tmp/3dface/algorithm/Sparfels
E=/root/autodl-tmp/3dface/envs/sparfels
export CUDA_VISIBLE_DEVICES=0
export CUDAHOSTCXX=/usr/bin/g++ CXX=/usr/bin/g++
export CUDA_HOME=$E
export PATH=$E/bin:/usr/bin:/bin
export PYTHONPATH="$S:$S/utils:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TMPDIR=/root/autodl-tmp/tmp
cd $S

echo "###### step1 MASt3R coarse init"
$E/bin/python coarse_init_infer_mast3r_matches.py --img_base_path $R/data/sparfels3 --n_views 3 --focal_avg
echo "###### step1 rc=$?"

echo "###### step2 train"
$E/bin/python train.py --iterations 1000 -s $R/data/sparfels3 -m $R/logs/sparfels_out -r 1 --optim_pose
echo "###### step2 rc=$?"

echo "###### step3 render"
$E/bin/python render.py -m $R/logs/sparfels_out -s $R/data/sparfels3
echo "###### step3 rc=$?"
echo "###### SPARFELS RUN DONE"
