"""量化 uv_mask 三种口径对平均 Lab 的影响：
   A) cover = uv_face_eye_mask（含眼睛）
   B) cover = uv_face_mask（不含眼睛）
   C) 只 warped（不做任何覆盖修正）
"""
import os, sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.transform import SimilarityTransform, warp

sys.path.insert(0, '/root/autodl-tmp/3dface/DECA')
os.chdir('/root/autodl-tmp/3dface/DECA')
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

uv_gt = np.clip(opdict['uv_texture_gt'][0].permute(1, 2, 0).cpu().numpy(), 0, 1)
lab_uv = rgb2lab(uv_gt)
uvp = deca.render.world2uv(opdict['trans_verts'])
not_empty = (uvp[0].abs().max(0)[0] > 0).cpu().numpy()
face_eye = (deca.uv_face_eye_mask[0, 0] > 0.5).cpu().numpy()
face_only = (deca.uv_face_mask[0, 0] > 0.5).cpu().numpy()
warped = F.grid_sample(torch.tensor(m224.astype(np.float32), device='cuda')[None, None],
                       uvp[:, :2].permute(0, 2, 3, 1), mode='nearest')[0, 0].cpu().numpy() > 0.5
eye_only = face_eye & ~face_only
print('eye_only texels = %d (%.1f%% of uv canvas)' % (eye_only.sum(), 100. * eye_only.mean()))
print('warped ∩ eye_only = %d' % (warped & eye_only & not_empty).sum())

cases = {
    'C 只 warped（无覆盖修正）': warped,
    'B warped∩not_empty∩face': warped & not_empty & face_only,
    'A warped∩not_empty∩face_eye': warped & not_empty & face_eye,
    'D warped∩not_empty∩face∩face_eye': warped & not_empty & face_only & face_eye,
}
res = {}
for k in ['C 只 warped（无覆盖修正）', 'B warped∩not_empty∩face', 'A warped∩not_empty∩face_eye',
          'D warped∩not_empty∩face∩face_eye']:
    m = cases[k]
    mu = lab_uv[m].mean(0)
    res[k] = mu
    print('%-30s n=%6d  mean Lab = %6.2f %6.2f %6.2f' % (k, m.sum(), *mu))

print('\nΔE00(A vs B) = %.2f' % deltaE_ciede2000(
    res['A warped∩not_empty∩face_eye'].reshape(1, 1, 3),
    res['B warped∩not_empty∩face'].reshape(1, 1, 3))[0, 0])
print('ΔE00(A vs C) = %.2f' % deltaE_ciede2000(
    res['A warped∩not_empty∩face_eye'].reshape(1, 1, 3),
    res['C 只 warped（无覆盖修正）'].reshape(1, 1, 3))[0, 0])

# 面积加权 vs 不加权：用 mask224 的像素面积近似（等权重 vs 按 texel 计数）
img224 = images[0].permute(1, 2, 0).cpu().numpy()
mu_img = rgb2lab(img224)[m224].mean(0)
print('\n[基准] 图像空间(224) mean Lab = %.2f %.2f %.2f' % tuple(mu_img))
for k in cases:
    print('  ΔE00(图像空间 vs %-24s) = %.2f' % (k[:24], deltaE_ciede2000(
        mu_img.reshape(1, 1, 3), np.asarray(res[k]).reshape(1, 1, 3))[0, 0]))
