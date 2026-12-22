#!/bin/bash
export PATH=/root/miniconda3/bin:$PATH
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p $TMPDIR
R=/root/autodl-tmp/3dface
A=$R/algorithm
E=$R/envs/flare
say(){ echo; echo "###### [$(date +%H:%M:%S)] $* ######"; }

say "0) 清理 pip 临时残留"
rm -rf /tmp/pip-* /tmp/tmp* 2>/dev/null
df -h / | tail -1

say "2) torch 2.5.1+cu121 (SJTU 索引)"
$E/bin/pip install --no-cache-dir --timeout 60 torch==2.5.1 torchvision==0.20.1 \
  --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu121
rc=$?
if [ $rc -ne 0 ]; then
  say "SJTU 失败，改用阿里云直链"
  $E/bin/pip install --no-cache-dir --timeout 60 \
    "https://mirrors.aliyun.com/pytorch-wheels/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl" \
    "https://mirrors.aliyun.com/pytorch-wheels/cu121/torchvision-0.20.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
  rc=$?
fi
say "torch rc=$rc"
$E/bin/python -c "import torch;print('torch',torch.__version__)"

[ $rc -ne 0 ] && { say "ABORT: torch 安装失败"; exit 1; }

say "3) cuda-toolkit 12.1 (nvidia 官方通道)"
conda install -y -p $E -c nvidia -c defaults cuda-toolkit=12.1
ls -l $E/bin/nvcc && $E/bin/nvcc --version | tail -2
say "cuda rc=$?"

say "4) pytorch3d 0.7.8 预编译 wheel（依赖先补齐）"
$E/bin/pip install --no-cache-dir iopath fvcore
$E/bin/pip install --no-cache-dir --no-index --no-deps pytorch3d==0.7.8 \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/download.html
$E/bin/python -c "import pytorch3d;print('pytorch3d',pytorch3d.__version__)"
say "pytorch3d rc=$?"

say "5) FLARE 推理依赖"
$E/bin/pip install --no-cache-dir --timeout 60 roma matplotlib tqdm opencv-python scipy einops trimesh \
  "huggingface-hub>=0.22" pillow h5py scikit-image imageio lpips joblib plyfile
say "deps rc=$?"

say "6) gsplat 编译"
export CUDA_HOME=$E
export PATH=$E/bin:$PATH
export MAX_JOBS=8
$E/bin/pip install --no-cache-dir --timeout 120 "git+https://github.com/nerfstudio-project/gsplat.git"
say "gsplat rc=$?"

say "7) 验证"
$E/bin/python -c "
import torch, sys
print('py', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())
import roma, trimesh, cv2, einops
import pytorch3d; print('pytorch3d', pytorch3d.__version__)
import gsplat; print('gsplat ok')
"
say "FLARE DONE"
du -sh $E; df -h /root/autodl-tmp | tail -1; df -h / | tail -1
