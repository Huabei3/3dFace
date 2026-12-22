#!/bin/bash
export PATH=/root/miniconda3/bin:$PATH
R=/root/autodl-tmp/3dface
A=$R/algorithm
E=$R/envs/flare
say(){ echo; echo "###### [$(date +%H:%M:%S)] $* ######"; }

say "1) create env py3.10"
conda create -y -p $E python=3.10 >/dev/null 2>&1
$E/bin/pip install -q -U pip setuptools wheel ninja

say "2) torch 2.5.1+cu121"
$E/bin/pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3

say "3) cuda-toolkit (nvcc)"
conda install -y -p $E -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/nvidia/ -c defaults cuda-toolkit=12.1 2>&1 | tail -5
ls -l $E/bin/nvcc 2>/dev/null && $E/bin/nvcc --version | tail -2

say "4) pytorch3d 预编译 wheel"
$E/bin/pip install --no-index --no-cache-dir pytorch3d==0.7.8 -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/download.html 2>&1 | tail -3

say "5) FLARE 推理所需依赖（跳过 visloc 类 kapture/poselib/pycolmap）"
$E/bin/pip install --no-cache-dir roma matplotlib tqdm opencv-python scipy einops trimesh "huggingface-hub>=0.22" pillow h5py scikit-image imageio lpips joblib plyfile open3d 2>&1 | tail -5

say "6) gsplat 源码编译"
export CUDA_HOME=$E
export PATH=$E/bin:$PATH
$E/bin/pip install --no-cache-dir "git+https://github.com/nerfstudio-project/gsplat.git" 2>&1 | tail -8

say "7) 验证 import"
cd $A/FLARE
$E/bin/python -c "
import torch, sys
print('py', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())
import roma, trimesh, cv2, einops, gsplat
print('gsplat', gsplat.__version__ if hasattr(gsplat,'__version__') else 'ok')
import pytorch3d; print('pytorch3d', pytorch3d.__version__)
"
say "FLARE DONE rc=$?"
du -sh $E; df -h /root/autodl-tmp | tail -1
