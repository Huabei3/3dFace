import os, sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import SimilarityTransform, warp

DECA_DIR = '/root/autodl-tmp/3dface/DECA'
sys.path.insert(0, DECA_DIR)
os.chdir(DECA_DIR)
from decalib.deca import DECA
from decalib.datasets import datasets
from decalib.utils.config import cfg

IMG = '/root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg'
MSK = '/root/autodl-tmp/mask/f01i/H3K.JPG'
STAGE = '/root/autodl-tmp/_probe_stage'
os.makedirs(STAGE, exist_ok=True)
for f in os.listdir(STAGE):
    os.remove(os.path.join(STAGE, f))
os.symlink(IMG, os.path.join(STAGE, os.path.basename(IMG)))

td = datasets.TestData(STAGE, iscrop=True, face_detector='fan')
it = td[0]
images = it['image'][None].cuda()
m224 = warp((cv2.imread(MSK, 0) > 127).astype(np.float32),
            SimilarityTransform(matrix=it['tform'].numpy()).inverse,
            output_shape=(224, 224), order=0) > 0.5
cfg.model.use_tex = False
cfg.rasterizer_type = 'pytorch3d'
deca = DECA(config=cfg, device='cuda')
with torch.no_grad():
    opdict, _ = deca.decode(deca.encode(images))

uv = np.clip(opdict['uv_texture_gt'][0].permute(1, 2, 0).cpu().numpy(), 0, 1)
uvp = deca.render.world2uv(opdict['trans_verts'])
ne = (uvp[0].abs().max(0)[0] > 0).cpu().numpy()
face = (deca.uv_face_mask[0, 0] > 0.5).cpu().numpy()
fe = (deca.uv_face_eye_mask[0, 0] > 0.5).cpu().numpy()
warped = F.grid_sample(torch.tensor(m224.astype(np.float32), device='cuda')[None, None],
                       uvp[:, :2].permute(0, 2, 3, 1), mode='nearest')[0, 0].cpu().numpy() > 0.5
m = warped & ne & face

grey = np.abs(uv - 0.7).max(-1) < 0.02
print('uv_mask texels = %d' % m.sum())
print('其中"0.7 灰填"的 texel = %d (%.2f%%)' % ((m & grey).sum(), 100. * (m & grey).sum() / m.sum()))
print('uv 全图上 0.7 灰的 texel = %d (%.1f%%)' % (grey.sum(), 100. * grey.mean()))
print('uv_face_mask ⊂ uv_face_eye_mask ?', bool((face & ~fe).sum() == 0),
      ' face 不在 face_eye 里的 texel = %d' % (face & ~fe).sum())
# 被 mask 挖掉的洞（眼睛/嘴）在 uv 里的面积
hole = warped & ne & fe & ~face
print('warped∩not_empty∩face_eye 但不在 face 里（≈眼/嘴洞）= %d' % hole.sum())
