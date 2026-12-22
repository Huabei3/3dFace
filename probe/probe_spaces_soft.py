# -*- coding: utf-8 -*-
"""
统计 2D / 3D / UV 三个空间的"像素/texel 数"与肤色区域占比，
并对比 uv_mask 的硬权重 vs 软权重求平均。
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import deltaE_ciede2000, rgb2lab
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
msk0 = cv2.imread(MSK, 0)
m224 = warp((msk0 > 127).astype(np.float32),
            SimilarityTransform(matrix=it['tform'].numpy()).inverse,
            output_shape=(224, 224), order=0) > 0.5

cfg.model.use_tex = False
cfg.rasterizer_type = 'pytorch3d'
deca = DECA(config=cfg, device='cuda')
with torch.no_grad():
    opdict, _ = deca.decode(deca.encode(images))

uv_gt = np.clip(opdict['uv_texture_gt'][0].permute(1, 2, 0).cpu().numpy(), 0, 1)
lab_uv = rgb2lab(uv_gt)
img224 = images[0].permute(1, 2, 0).cpu().numpy()
mu_224 = rgb2lab(img224)[m224].mean(0)

uvp = deca.render.world2uv(opdict['trans_verts'])
ne = (uvp[0].abs().max(0)[0] > 0).cpu().numpy()
face_f = deca.uv_face_mask[0, 0].cpu().numpy()        # 连续 [0,1]
fe_f = deca.uv_face_eye_mask[0, 0].cpu().numpy()
face_b = face_f > 0.5
fe_b = fe_f > 0.5

m224f = torch.tensor(m224.astype(np.float32), device='cuda')[None, None]
grid = uvp[:, :2].permute(0, 2, 3, 1)
warped_b = F.grid_sample(m224f, grid, mode='nearest')[0, 0].cpu().numpy() > 0.5
warped_s = F.grid_sample(m224f, grid, mode='bilinear')[0, 0].cpu().numpy().astype(np.float32)

print('=' * 74)
print('[A] 三个空间的"单元"总数')
print('=' * 74)
H, W = msk0.shape
print('2D 原图        : %d x %d = %d pixel' % (W, H, H * W))
print('2D crop 224    : 224 x 224 = %d pixel' % (224 * 224))
print('UV 平面        : 256 x 256 = %d texel' % (256 * 256))
V = opdict['verts'].shape[1]
Fc = deca.render.faces.shape[1]
print('3D 网格(coarse): %d vertex, %d triangle' % (V, Fc))
print('3D 网格(detail): 59315 vertex（upsample_mesh 生成，仅存 obj 用）')

print()
print('=' * 74)
print('[B] 肤色区域内的单元数')
print('=' * 74)
print('2D 原图   mask>127 : %d px  (%.2f%% of image)' % (int((msk0 > 127).sum()),
                                                        100. * (msk0 > 127).mean()))
print('2D crop   mask     : %d px  (%.2f%% of crop)' % (int(m224.sum()), 100. * m224.mean()))
print('UV  有几何(非空)   : %d texel (%.2f%%)' % (ne.sum(), 100. * ne.mean()))
print('UV  face∩face_eye  : %d texel (%.2f%%)  <- 数据有效 ∩ 皮肤' % (
    (face_b & fe_b).sum(), 100. * (face_b & fe_b).mean()))
um = warped_b & ne & face_b & fe_b
print('UV  uv_mask        : %d texel (%.2f%%)' % (um.sum(), 100. * um.mean()))

# ---- 3D 层面：按 UV 归属判断顶点/面 是否属于肤色区域 ----
uvc = deca.render.raw_uvcoords[0].cpu().numpy()          # [V,2] in [0,1]
vi = np.clip((uvc * 256).astype(int), 0, 255)
v_skin = um[vi[:, 1], vi[:, 0]]
faces = deca.render.faces[0].cpu().numpy()               # [F,3]
f_all_skin = v_skin[faces].all(1)
f_any_skin = v_skin[faces].any(1)
verts3d = opdict['verts'][0].cpu().numpy()
a = verts3d[faces[:, 0]]; b = verts3d[faces[:, 1]]; c = verts3d[faces[:, 2]]
area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
print('3D 顶点 在 uv_mask 内 : %d / %d vertex (%.1f%%)' % (
    v_skin.sum(), V, 100. * v_skin.mean()))
print('3D 面片 全在 uv_mask   : %d / %d tri (%.1f%%)' % (
    f_all_skin.sum(), Fc, 100. * f_all_skin.mean()))
print('3D 面片 任一 corner 在 : %d / %d tri (%.1f%%)' % (
    f_any_skin.sum(), Fc, 100. * f_any_skin.mean()))
print('3D 表面积 全部         : %.4f m^2 (%.1f cm^2)' % (area.sum(), area.sum() * 1e4))
print('3D 表面积 肤色面片     : %.4f m^2 (%.1f cm^2)  占 %.1f%%' % (
    area[f_all_skin].sum(), area[f_all_skin].sum() * 1e4,
    100. * area[f_all_skin].sum() / area.sum()))

print()
print('=' * 74)
print('[C] 硬权重 vs 软权重')
print('=' * 74)
mu_224_lab = mu_224
hard = um
w_soft = warped_s * ne * (face_f * fe_f)
mu_hard = lab_uv[hard].mean(0)
mu_soft = (lab_uv * w_soft[..., None]).sum((0, 1)) / w_soft.sum()
print('硬权重 n=%d          mean Lab = %.2f %.2f %.2f  dE00(vs 2D)=%.2f' % (
    hard.sum(), *mu_hard, deltaE_ciede2000(mu_224_lab.reshape(1, 1, 3),
                                           mu_hard.reshape(1, 1, 3))[0, 0]))
print('软权重 Σw=%.1f(有效) mean Lab = %.2f %.2f %.2f  dE00(vs 2D)=%.2f' % (
    w_soft.sum(), *mu_soft, deltaE_ciede2000(mu_224_lab.reshape(1, 1, 3),
                                             mu_soft.reshape(1, 1, 3))[0, 0]))
print('ΔE00(硬 vs 软) = %.3f' % deltaE_ciede2000(mu_hard.reshape(1, 1, 3),
                                              mu_soft.reshape(1, 1, 3))[0, 0])
print('权重分布：min=%.3f  p1=%.3f  median=%.3f  max=%.3f  含分数权重 texel=%d' % (
    w_soft.min(), np.percentile(w_soft, 1), np.median(w_soft), w_soft.max(),
    int(((w_soft > 1e-3) & (w_soft < 1 - 1e-3)).sum())))
