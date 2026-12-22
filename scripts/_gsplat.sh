#!/bin/bash
E=/root/autodl-tmp/3dface/envs/flare
export CUDA_HOME=$E PATH=$E/bin:$PATH MAX_JOBS=8 TMPDIR=/root/autodl-tmp/tmp
echo "###### $(date +%H:%M:%S) gsplat 1.4.0 (no-deps, 不动 torch)"
$E/bin/pip install --no-cache-dir --no-deps --no-build-isolation --timeout 300 "gsplat==1.4.0"
echo "###### gsplat rc=$?"
$E/bin/python -c "import torch;print('torch',torch.__version__)
from gsplat.rendering import rasterization; print('gsplat rasterization ok')" 2>&1 | tail -5
echo "###### DONE $(date +%H:%M:%S)"
