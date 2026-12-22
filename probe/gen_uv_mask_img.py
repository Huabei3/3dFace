# -*- coding: utf-8 -*-
"""
生成 uv_mask * uv_gt 的可视化图：
  {stem}_uv_gt.png         原始 UV 贴图（256x256）
  {stem}_uv_mask.png       掩码（白=1）
  {stem}_uv_gt_masked.png  uv_gt * uv_mask，mask=0 处为黑   ← 你要的这张
  {stem}_uv_strip.png      三联拼图（4x 最近邻放大，方便肉眼看）
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import SimilarityTransform, warp

DECA_DIR = '/root/autodl-tmp/3dface/DECA'
sys.path.insert(0, DECA_DIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='/root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg')
    ap.add_argument('--mask', default='/root/autodl-tmp/mask/f01i/H3K.JPG')
    ap.add_argument('--out', default='/root/autodl-tmp/_probe_vis')
    ap.add_argument('--cover', default='both', choices=['face', 'face_eye', 'both'],
                    help='face=uv_face_mask(不含眼睛) face_eye=uv_face_eye_mask(含眼睛) '
                         'both=两者交集(推荐：无灰填且不含眼)')
    ap.add_argument('--scale', type=int, default=4, help='拼图放大倍数')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.chdir(DECA_DIR)

    from decalib.deca import DECA
    from decalib.datasets import datasets
    from decalib.utils.config import cfg

    stage = '/root/autodl-tmp/_probe_stage'
    os.makedirs(stage, exist_ok=True)
    for f in os.listdir(stage):
        os.remove(os.path.join(stage, f))
    os.symlink(os.path.abspath(args.img), os.path.join(stage, os.path.basename(args.img)))

    td = datasets.TestData(stage, iscrop=True, face_detector='fan')
    it = td[0]
    images = it['image'][None].cuda()
    m224 = warp((cv2.imread(args.mask, 0) > 127).astype(np.float32),
                SimilarityTransform(matrix=it['tform'].numpy()).inverse,
                output_shape=(224, 224), order=0) > 0.5

    cfg.model.use_tex = False
    cfg.rasterizer_type = 'pytorch3d'
    deca = DECA(config=cfg, device='cuda')
    with torch.no_grad():
        opdict, _ = deca.decode(deca.encode(images))

    uv_gt = np.clip(opdict['uv_texture_gt'][0].permute(1, 2, 0).cpu().numpy(), 0, 1)
    uvp = deca.render.world2uv(opdict['trans_verts'])
    not_empty = (uvp[0].abs().max(0)[0] > 0).cpu().numpy()
    fe = (deca.uv_face_eye_mask[0, 0] > 0.5).cpu().numpy()
    fm = (deca.uv_face_mask[0, 0] > 0.5).cpu().numpy()
    cover = {'face': fm, 'face_eye': fe, 'both': fm & fe}[args.cover]
    warped = F.grid_sample(torch.tensor(m224.astype(np.float32), device='cuda')[None, None],
                           uvp[:, :2].permute(0, 2, 3, 1), mode='nearest')[0, 0].cpu().numpy() > 0.5
    uv_mask = warped & not_empty & cover
    print('warped=%d not_empty=%d cover=%s(%d) -> uv_mask=%d'
          % (warped.sum(), not_empty.sum(), args.cover, cover.sum(), uv_mask.sum()))

    masked = uv_gt * uv_mask[..., None]          # ← 你要的乘积
    stem = os.path.splitext(os.path.basename(args.img))[0]
    s = args.scale

    def save(name, arr3):
        bgr = (np.clip(arr3, 0, 1)[:, :, ::-1] * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(args.out, stem + name), bgr)
        return cv2.resize(bgr, (256 * s, 256 * s), interpolation=cv2.INTER_NEAREST)

    a = save('_uv_gt.png', uv_gt)
    b = save('_uv_gt_masked.png', masked)
    c = save('_uv_mask.png', np.repeat(uv_mask[..., None].astype(np.float32), 3, axis=2))
    strip = np.concatenate([a, np.full((256 * s, 8, 3), 255, np.uint8), b,
                            np.full((256 * s, 8, 3), 255, np.uint8), c], axis=1)
    cv2.imwrite(os.path.join(args.out, stem + '_uv_strip.png'), strip)
    print('saved to %s  (strip = 原图 | 掩码乘积 | 掩码)' % args.out)


if __name__ == '__main__':
    main()
