#!/bin/bash
export PATH=/root/miniconda3/bin:$PATH
R=/root/autodl-tmp/3dface
A=$R/algorithm
E=$R/envs/flare
say(){ echo; echo "###### [$(date +%H:%M:%S)] $* ######"; }

say "2) torch 2.5.1+cu121 (aliyun mirror)"
$E/bin/pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu121
say "torch rc=$?"

say "3) cuda-toolkit (nvcc)"
conda install -y -p $E -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/nvidia/ -c defaults cuda-toolkit=12.1
ls -l $E/bin/nvcc && $E/bin/nvcc --version | tail -2
say "cuda-toolkit rc=$?"

say "4) pytorch3d 预编译 wheel"
$E/bin/pip install --no-index --no-cache-dir pytorch3d==0.7.8 \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/download.html
say "pytorch3d rc=$?"

say "5) FLARE 推理依赖"
$E/bin/pip install --no-cache-dir roma matplotlib tqdm opencv-python scipy einops trimesh \
  "huggingface-hub>=0.22" pillow h5py scikit-image imageio lpips joblib plyfile
say "deps rc=$?"

say "6) gsplat 编译"
export CUDA_HOME=$E
export PATH=$E/bin:$PATH
$E/bin/pip install --no-cache-dir "git+https://github.com/nerfstudio-project/gsplat.git"
say "gsplat rc=$?"

say "7) 验证"
$E/bin/python -c "
import torch, sys
print('py', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())
import roma, trimesh, cv2, einops
print('roma/trimesh/cv2/einops ok')
import pytorch3d; print('pytorch3d', pytorch3d.__version__)
import gsplat; print('gsplat ok')
"
say "FLARE DONE"
du -sh $E; df -h /root/autodl-tmp | tail -1
