#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
probe_lab_compare.py  --  3D 资产平均 Lab  vs  图像空间平均 Lab

这是回答导师那个问题的核心脚本，做四件事：
  ① 原图全分辨率、mask 内的平均 Lab
  ② DECA 224 crop 内的平均 Lab（说明 DECA 视角的"底噪"）
  ③ UV 空间、有效 texel 上的平均 Lab（= 3D 资产的平均 Lab）
  ④ 统一 Lab 偏移后，"2D 直接改图(A)" 与 "改 UV 再渲染回 2D(B)" 的逐像素 dE00

关键：UV 版 mask = grid_sample(mask, uv_pverts) * (uv_pverts != 0) * uv_face_eye_mask
     （不乘这两个掩码，平均 Lab 会偏 ~10 个 dE00，见 notes.md 3.1 节）

用法（在 DECA 目录下，face38 环境，需要 GPU）：
  cd /root/autodl-tmp/3dface/DECA
  /root/autodl-tmp/envs/face38/bin/python ../probe/probe_lab_compare.py \
      --img  /root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg \
      --mask /root/autodl-tmp/mask/f01i/H3K.JPG \
      --target 62,14,18 --out /root/autodl-tmp/_probe_vis
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='/root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg')
    ap.add_argument('--mask', default='/root/autodl-tmp/mask/f01i/H3K.JPG')
    ap.add_argument('--target', default='62,14,18', help='target_ave_Lab, 逗号分隔 L,a,b')
    ap.add_argument('--out', default='/root/autodl-tmp/_probe_vis')
    args = ap.parse_args()
    T = np.array([float(x) for x in args.target.split(',')])
    os.makedirs(args.out, exist_ok=True)
    os.chdir(DECA_DIR)

    from decalib.deca import DECA
    from decalib.datasets import datasets
    from decalib.utils.config import cfg

    # ---------- ① 原图 + 原图空间 mask ----------
    raw = cv2.imread(args.img)[:, :, ::-1] / 255.0          # BGR->RGB, 0-1
    msk0 = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    assert msk0.shape[:2] == raw.shape[:2], 'mask 与原图尺寸不一致: %s vs %s' \
        % (msk0.shape[:2], raw.shape[:2])
    m0 = msk0 > 127
    lab0 = rgb2lab(raw)
    mu_full = lab0[m0].mean(0)
    print('[1] 原图 %s  mask 占比 %.4f  n=%d' % (raw.shape, m0.mean(), m0.sum()))
    print('    image-space(full-res) mean Lab = %.2f %.2f %.2f' % tuple(mu_full))

    # ---------- ② 用 DECA 的 crop 把图与 mask 一起 warp 到 224 ----------
    stage = '/root/autodl-tmp/_probe_stage'
    os.makedirs(stage, exist_ok=True)
    for f in os.listdir(stage):
        os.remove(os.path.join(stage, f))
    os.symlink(os.path.abspath(args.img), os.path.join(stage, os.path.basename(args.img)))

    td = datasets.TestData(stage, iscrop=True, face_detector='fan')
    it = td[0]
    images = it['image'][None].cuda()                        # [1,3,224,224]
    m224 = warp((msk0 > 127).astype(np.float32),
                SimilarityTransform(matrix=it['tform'].numpy()).inverse,
                output_shape=(224, 224), order=0) > 0.5
    print('[2] 224 crop 内 mask 占比 = %.4f' % m224.mean())

    cfg.model.use_tex = False            # 与 run_rendered2max.py 一致
    cfg.model.extract_tex = True
    cfg.rasterizer_type = 'pytorch3d'
    deca = DECA(config=cfg, device='cuda')
    with torch.no_grad():
        codedict = deca.encode(images)
        opdict, _visdict = deca.decode(codedict)

    img224 = images[0].permute(1, 2, 0).cpu().numpy()
    lab_img = rgb2lab(img224)
    mu_224 = lab_img[m224].mean(0)
    print('    image-space(224 crop) mean Lab = %.2f %.2f %.2f  n=%d'
          % (*mu_224, m224.sum()))

    # ---------- ③ UV 空间平均 Lab ----------
    uv_gt = np.clip(opdict['uv_texture_gt'][0].permute(1, 2, 0).cpu().numpy(), 0, 1)
    uvp = deca.render.world2uv(opdict['trans_verts'])         # [1,3,256,256]
    # 数据有效性（岛外是 0.7 灰填）来自 uv_face_eye_mask；皮肤定义（不含眼）来自 uv_face_mask
    # 两者是硬掩码，缺一不可：只用 face 会把 1217 个灰填 texel 算进肤色
    cover_data = (deca.uv_face_eye_mask[0, 0] > 0.5).cpu().numpy()
    cover_skin = (deca.uv_face_mask[0, 0] > 0.5).cpu().numpy()
    cover_soft = deca.uv_face_mask[0, 0].cpu().numpy() * deca.uv_face_eye_mask[0, 0].cpu().numpy()
    not_empty = (uvp[0].abs().max(0)[0] > 0).cpu().numpy()

    grid_uv = uvp[:, :2].permute(0, 2, 3, 1)
    m224_t = torch.tensor(m224.astype(np.float32), device='cuda')[None, None]
    warped = F.grid_sample(m224_t, grid_uv, mode='nearest')[0, 0].cpu().numpy() > 0.5
    warped_s = F.grid_sample(m224_t, grid_uv, mode='bilinear')[0, 0].cpu().numpy()

    uv_mask = warped & not_empty & cover_data & cover_skin      # 硬掩码：用于平移与计数
    w_soft = warped_s * not_empty * cover_soft                  # 软权重：用于求平均
    print('[3] warped=%d  ∩not_empty=%d  ∩(face∩face_eye)=%d  -> uv_mask=%d  (Σ软权重=%.1f)'
          % (warped.sum(), (warped & not_empty).sum(),
             (warped & not_empty & cover_data & cover_skin).sum(),
             uv_mask.sum(), w_soft.sum()))

    lab_uv = rgb2lab(uv_gt)
    # 软权重平均：边界 texel 按覆盖率打折，避免双线性混入的灰填等权参与
    mu_uv = (lab_uv * w_soft[..., None]).sum((0, 1)) / w_soft.sum()
    mu_uv_hard = lab_uv[uv_mask].mean(0)
    print('    UV-space(valid) mean Lab = %.2f %.2f %.2f  (软权重) / %.2f %.2f %.2f (硬掩码)'
          % (*mu_uv, *mu_uv_hard))
    for nm, a, b in [('full vs 224', mu_full, mu_224), ('224 vs UV', mu_224, mu_uv)]:
        print('    dE00(%s) = %.2f' % (nm, deltaE_ciede2000(
            np.asarray(a).reshape(1, 1, 3), np.asarray(b).reshape(1, 1, 3))[0, 0]))

    # ---------- ④ A: 2D 平移   vs   B: UV 平移后渲染回 2D ----------
    labA = lab_img.copy()
    labA[m224] += (T - mu_224)                       # A：图像空间整体平移
    labU = lab_uv.copy()
    labU[uv_mask] += (T - mu_uv)                     # B：UV 空间整体平移（只用有效 texel 求均值）

    grid = opdict['grid'].cuda()                     # [1,224,224,2]  输出像素 -> UV 坐标
    labB = F.grid_sample(torch.tensor(labU, device='cuda').permute(2, 0, 1)[None].float(),
                         grid, mode='bilinear', align_corners=False)[0].permute(1, 2, 0).cpu().numpy()

    d = deltaE_ciede2000(labA[m224], labB[m224])
    print('[4] target Lab = %s' % T)
    print('    A vs B (whole skin mask) dE00 mean=%.2f median=%.2f p95=%.2f max=%.2f'
          % (d.mean(), np.median(d), np.percentile(d, 95), d.max()))
    print('    mean Lab  A = %.2f %.2f %.2f   B = %.2f %.2f %.2f'
          % (*labA[m224].mean(0), *labB[m224].mean(0)))

    # 纯重采样往返误差（不改颜色），用来给上面的差值定"底噪"
    labB0 = F.grid_sample(torch.tensor(lab_uv, device='cuda').permute(2, 0, 1)[None].float(),
                          grid, mode='bilinear', align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
    d0 = deltaE_ciede2000(lab_img[m224], labB0[m224])
    print('    round-trip only (no colour change) dE00 mean=%.2f median=%.2f p95=%.2f'
          % (d0.mean(), np.median(d0), np.percentile(d0, 95)))

    # ---------- ⑤ B（我用 grid_sample 贴回 2D） vs C（DECA 原生渲染器 SRenderY） ----------
    # 注意：SRenderY.forward 会就地把 transformed_vertices[:,:,2] += 10，必须传 clone，
    #       否则会污染 opdict['trans_verts']（后面 world2uv 还要用）。
    from skimage.color import lab2rgb
    uv_rgb_shifted = np.clip(lab2rgb(labU), 0, 1).astype(np.float32)      # [256,256,3]
    albedo_t = torch.tensor(uv_rgb_shifted, device='cuda').permute(2, 0, 1)[None].float()
    with torch.no_grad():
        opsC = deca.render(opdict['verts'].clone(), opdict['trans_verts'].clone(),
                           albedo_t, h=224, w=224)                        # lights=None
    imgC = opsC['images'][0].permute(1, 2, 0).cpu().numpy()               # 已乘 alpha
    imgB = F.grid_sample(albedo_t, grid, align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
    dBC = deltaE_ciede2000(rgb2lab(np.clip(imgB, 0, 1))[m224],
                           rgb2lab(np.clip(imgC, 0, 1))[m224])
    print('[C] DECA 原生渲染器 vs 我的 grid_sample 回贴：dE00 mean=%.2f median=%.2f p95=%.2f'
          % (dBC.mean(), np.median(dBC), np.percentile(dBC, 95)))
    print('[C] alpha 内像素占比 = %.3f' % (opsC['alpha_images'][0, 0].cpu().numpy()[m224] > 0.5).mean())

    # ---------- 存可视化 ----------
    stem = os.path.splitext(os.path.basename(args.img))[0]
    uv_vis = uv_gt.copy()
    uv_vis[~cover] = 1.0                                  # 岛外涂白，便于看边界
    uv_vis[uv_mask] = uv_vis[uv_mask] * 0.4 + np.array([0.0, 0.6, 1.0]) * 0.6
    cv2.imwrite(os.path.join(args.out, stem + '_uv_gt_mask.jpg'),
                (uv_vis[:, :, ::-1] * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(args.out, stem + '_uv_mask.png'),
                (uv_mask * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(args.out, stem + '_crop224.jpg'),
                (img224[:, :, ::-1] * 255).astype(np.uint8))
    print('[5] 可视化写入 %s' % args.out)


if __name__ == '__main__':
    main()
