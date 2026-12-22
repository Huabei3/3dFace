#!/bin/bash
export PATH=/root/miniconda3/bin:$PATH
export TMPDIR=/root/autodl-tmp/tmp
R=/root/autodl-tmp/3dface
A=$R/algorithm
E=$R/envs/sparfels
S=$A/Sparfels
say(){ echo; echo "###### [$(date +%H:%M:%S)] $* ######"; }

say "等待 FLARE 完成"
for i in $(seq 1 120); do
  grep -q "FLARE DONE" /root/logs/flare4.log && break
  sleep 20
done
grep -q "FLARE DONE" /root/logs/flare4.log || { say "FLARE 未完成，退出"; exit 1; }
$R/envs/flare/bin/python -c "import torch;assert torch.cuda.is_available()" || { say "flare torch 不可用，退出"; exit 1; }

say "1) 克隆 flare 环境 (复用 torch cu121 + nvcc + pytorch3d)"
conda create -y -p $E --clone $R/envs/flare
$E/bin/python -c "import torch;print('sparfels base torch',torch.__version__,torch.cuda.is_available())"
say "clone rc=$?"

export CUDA_HOME=$E; export PATH=$E/bin:$PATH; export MAX_JOBS=8

say "2) 基础依赖"
$E/bin/pip install --no-cache-dir --timeout 60 kornia plyfile scikit-image
say "deps rc=$?"

say "3) simple-knn"
cd $S/submodules/simple-knn
mkdir -p simple_knn && touch simple_knn/__init__.py
$E/bin/pip install --no-cache-dir --no-build-isolation -e .
say "simple-knn rc=$?"

say "4) diff-surfel-rasterization"
cd $S/submodules/diff-surfel-rasterization
$E/bin/pip install --no-cache-dir --no-build-isolation -e .
say "diff-surfel rc=$?"

say "5) MASt3R 依赖"
cd $S/submodules/mast3r/dust3r && $E/bin/pip install --no-cache-dir --timeout 60 -r requirements.txt
cd $S/submodules/mast3r && $E/bin/pip install --no-cache-dir --timeout 60 -r requirements.txt
say "mast3r deps rc=$?"

say "6) curope 扩展"
cd $S/submodules/mast3r/dust3r/croco/models/curope && $E/bin/python setup.py build_ext --inplace
say "curope rc=$?"

say "7) FAISS + ASMK"
$E/bin/pip install --no-cache-dir faiss-cpu==1.8.0 cython
cd $A && rm -rf asmk && (git clone --depth 1 https://ghfast.top/https://github.com/jenicek/asmk.git asmk || git clone --depth 1 https://github.com/jenicek/asmk.git asmk)
cd $A/asmk/cython && $E/bin/cythonize -i *.pyx
cd $A/asmk && $E/bin/pip install --no-cache-dir --no-build-isolation -e .
say "asmk rc=$?"

say "8) extras + numpy>=2 栈"
$E/bin/pip install --no-cache-dir --timeout 60 mediapy embreex evo tqdm matplotlib tensorboard lpips
$E/bin/pip install --no-cache-dir --timeout 60 --upgrade "numpy>=2.0,<3" "scipy>=1.13,<2" "scikit-learn>=1.4,<2"
$E/bin/pip install --no-cache-dir --timeout 60 --upgrade "open3d>=0.18.0"
say "extras rc=$?"

say "9) 放置 MASt3R 权重"
mkdir -p $S/submodules/mast3r/checkpoints
ln -sf $R/checkpoints/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth \
       $S/submodules/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
ls -lh $S/submodules/mast3r/checkpoints/

say "10) 验证"
$E/bin/python -c "
import sys, torch
print('py', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())
import numpy as np; print('numpy', np.__version__)
import open3d, kornia, plyfile, mediapy; print('open3d/kornia ok')
import simple_knn, diff_surfel_rasterization; print('rasterizers ok')
import pytorch3d; print('pytorch3d', pytorch3d.__version__)
try:
    import asmk; print('asmk ok')
except Exception as e: print('asmk FAILED:', e)
"
say "SPARFELS DONE"
du -sh $E; df -h /root/autodl-tmp | tail -1
