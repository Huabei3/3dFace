#!/bin/bash
R=/root/autodl-tmp/3dface
A=$R/algorithm
S=$A/Sparfels
ES=$R/envs/sparfels
L=$R/logs
mkdir -p $L/sparfels_london/3view
for id in 001 002 003; do
  d=$R/data/london/scenes/${id}_3view/images
  w=$R/data/london/spar_${id}_3view
  rm -rf $w; mkdir -p $w/images
  cp -f $d/*.jpg $w/images/
  cd $S
  export CUDA_VISIBLE_DEVICES=0 CUDAHOSTCXX=/usr/bin/g++ CXX=/usr/bin/g++
  export CUDA_HOME=$ES
  export PATH=$ES/bin:/usr/bin:/bin
  export PYTHONPATH="$S:$S/utils"
  export PYTHONUNBUFFERED=1 TMPDIR=/root/autodl-tmp/tmp
  echo "###### [$id] coarse init $(date +%H:%M:%S)"
  $ES/bin/python -u coarse_init_infer_mast3r_matches.py --img_base_path $w --n_views 3 --focal_avg >> $L/sparfels_3view.log 2>&1
  echo "###### [$id] coarse rc=$?"
  echo "###### [$id] train $(date +%H:%M:%S)"
  $ES/bin/python -u train.py --iterations 1000 --save_iterations 500 --test_iterations 500 \
    -s $w -m $L/sparfels_london/3view/$id -r 1 --optim_pose >> $L/sparfels_3view.log 2>&1
  echo "###### [$id] train rc=$?"
  echo "###### [$id] render $(date +%H:%M:%S)"
  $ES/bin/python -u render.py -m $L/sparfels_london/3view/$id -s $w >> $L/sparfels_3view.log 2>&1
  echo "###### [$id] render rc=$?"
  mkdir -p $L/sparfels_london/3view/$id/ply
  cp -f $L/sparfels_london/3view/$id/point_cloud/iteration_1000/point_cloud.ply \
        $L/sparfels_london/3view/$id/ply/${id}_3view.ply 2>/dev/null
  echo "###### [$id] ply: $(ls -la $L/sparfels_london/3view/$id/ply 2>/dev/null | tail -1)"
done
echo "###### SPARFELS LOOP DONE"
