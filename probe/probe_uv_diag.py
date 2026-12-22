#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
probe_uv_diag.py  --  DECA 输出与 UV 空间的"体检"脚本

用途：在动手算 3D 资产的平均 Lab 之前，先确认三件事
  ① DECA 的 .mat 里到底存了什么，uv_texture 是不是全 0（= 有没有开 useTex）
  ② UV 布局里有多少 texel 是"空的"（没有三角形覆盖，uv_pverts = 0）
  ③ 2D 肤色 mask warp 到 UV 之后，有多少 texel 真正落在有效覆盖内

对应笔记：notes.md 第 3.1 节「三个坑」、第 9 节「脚本清单」

用法（在 DECA 目录下，用 face38 环境）：
  cd /root/autodl-tmp/3dface/DECA
  /root/autodl-tmp/envs/face38/bin/python ../probe/probe_uv_diag.py \
      --img /root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg \
      --mask /root/autodl-tmp/mask/f01i/H3K.JPG \
      --mat /root/autodl-tmp/3dface/_out/deca_smoke/f01ih3k_33/f01ih3k_33.mat

只跑 ①②（不加载网络）时加 --no-net。
"""
import argparse
import os
import sys

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

DECA_DIR = '/root/autodl-tmp/3dface/DECA'
sys.path.insert(0, DECA_DIR)


def part1_mat(mat_path):
    print('\n' + '=' * 72)
    print('[1] .mat 内容体检：', mat_path)
    print('=' * 72)
    if not os.path.exists(mat_path):
        print('  .mat 不存在，跳过')
        return
    d = sio.loadmat(mat_path)
    keys = sorted(k for k in d if not k.startswith('__'))
    print('  keys(%d): %s' % (len(keys), ', '.join(keys)))
    for k in ['uv_texture', 'uv_texture_gt', 'alpha_images', 'grid', 'displacement_map']:
        if k not in d:
            print('  %-18s <缺失>' % k)
            continue
        v = d[k]
        print('  %-18s %-14s %-8s min=%.4f max=%.4f mean=%.4f'
              % (k, str(v.shape), v.dtype, v.min(), v.max(), v.mean()))
    if 'uv_texture' in d:
        allzero = float(np.abs(d['uv_texture']).max()) == 0.0
        print('  --> uv_texture 全 0 ? %s   (= useTex False，贴图颜色 100%% 来自原图采样)'
              % allzero)
    if 'uv_pverts' not in d:
        print('  --> 注意：.mat 里没有 uv_pverts，要算 UV 平均 Lab 必须自己重算 '
              'deca.render.world2uv(opdict["trans_verts"])')
    print('  --> 注意：.mat 里没有 shapecode/expcode/posecode/cam，FLAME 系数不落盘')


def part2_data_files():
    print('\n' + '=' * 72)
    print('[2] data/ 依赖文件检查（决定 --useTex 能不能开）')
    print('=' * 72)
    need = ['deca_model.tar', 'generic_model.pkl', 'head_template.obj',
            'landmark_embedding.npy', 'texture_data_256.npy',
            'fixed_displacement_256.npy', 'uv_face_mask.png',
            'uv_face_eye_mask.png', 'mean_texture.jpg',
            'FLAME_albedo_from_BFM.npz']
    for f in need:
        p = os.path.join(DECA_DIR, 'data', f)
        ok = os.path.exists(p)
        size = os.path.getsize(p) if ok else -1
        tag = 'OK ' if ok else 'MISSING'
        print('  %-28s %-8s %12d' % (f, tag, size))
    missing = os.path.exists(os.path.join(DECA_DIR, 'data', 'FLAME_albedo_from_BFM.npz'))
    print('  --> --useTex True 需要的 BFM 纹理 PCA 基底 %s，'
          % ('存在' if missing else '缺失'))
    if not missing:
        print('      缺失时 FLAMETex.__init__ 会直接 FileNotFoundError，'
              '官方 fetch_data.sh 也不会帮你下这个文件')


def part3_uv_space(img_path, mask_path):
    """跑一次 DECA，统计 UV 空间的空 texel / 覆盖率 / mask warp 三步计数"""
    from skimage.transform import SimilarityTransform, warp
    from decalib.deca import DECA
    from decalib.datasets import datasets
    from decalib.utils.config import cfg

    print('\n' + '=' * 72)
    print('[3] UV 空间覆盖率体检')
    print('=' * 72)

    stage = '/root/autodl-tmp/_probe_stage'
    os.makedirs(stage, exist_ok=True)
    for f in os.listdir(stage):
        os.remove(os.path.join(stage, f))
    os.symlink(img_path, os.path.join(stage, os.path.basename(img_path)))

    td = datasets.TestData(stage, iscrop=True, face_detector='fan')
    it = td[0]
    images = it['image'][None].cuda()
    msk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    m224 = warp((msk > 127).astype(np.float32),
                SimilarityTransform(matrix=it['tform'].numpy()).inverse,
                output_shape=(224, 224), order=0) > 0.5
    print('  原图 mask 占比 = %.4f ；224 crop 内 mask 占比 = %.4f'
          % ((msk > 127).mean(), m224.mean()))

    cfg.model.use_tex = False          # 与 run_rendered2max.py 一致
    cfg.rasterizer_type = 'pytorch3d'
    deca = DECA(config=cfg, device='cuda')
    with torch.no_grad():
        opdict, _ = deca.decode(deca.encode(images))

    uvp = deca.render.world2uv(opdict['trans_verts'])          # [1,3,256,256]
    empty = (uvp[0].abs().max(0)[0] == 0).cpu().numpy()        # 无三角形覆盖
    cover = (deca.uv_face_eye_mask[0, 0] > 0.5).cpu().numpy()  # face+eye 岛
    face = (deca.uv_face_mask[0, 0] > 0.5).cpu().numpy()

    w = F.grid_sample(torch.tensor(m224.astype(np.float32), device='cuda')[None, None],
                      uvp[:, :2].permute(0, 2, 3, 1), mode='nearest')[0, 0]
    warped = w.cpu().numpy() > 0.5

    print('  UV texel 总数            = %d (256x256)' % empty.size)
    print('  空 texel (uv_pverts==0)  = %d  (%.1f%%)  <- 会采到图像正中心，必须剔除'
          % (empty.sum(), 100. * empty.mean()))
    print('  uv_face_mask 覆盖        = %d  (%.1f%%)' % (face.sum(), 100. * face.mean()))
    print('  uv_face_eye_mask 覆盖    = %d  (%.1f%%)' % (cover.sum(), 100. * cover.mean()))
    print('  warp 后 mask texel       = %d' % warped.sum())
    print('    其中落在空 texel      = %d  (%.1f%%)  <- 假 mask'
          % ((warped & empty).sum(), 100. * (warped & empty).sum() / warped.sum()))
    print('    其中落在 face_eye 岛内 = %d  (%.1f%%)  <- 唯一可用的部分'
          % ((warped & cover).sum(), 100. * (warped & cover).sum() / warped.sum()))
    print('    落在岛外(含上面的空 texel) = %d  (%.1f%%)'
          % ((warped & ~cover).sum(), 100. * (warped & ~cover).sum() / warped.sum()))
    print('\n  结论：UV 版 mask 必须写成')
    print('        uv_mask = grid_sample(mask224, uv_pverts) '
          '* (uv_pverts != 0) * uv_face_eye_mask')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='/root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg')
    ap.add_argument('--mask', default='/root/autodl-tmp/mask/f01i/H3K.JPG')
    ap.add_argument('--mat', default='/root/autodl-tmp/3dface/_out/deca_smoke/'
                                    'f01ih3k_33/f01ih3k_33.mat')
    ap.add_argument('--no-net', action='store_true', help='只跑 ①②，不加载网络')
    args = ap.parse_args()

    os.chdir(DECA_DIR)
    part1_mat(args.mat)
    part2_data_files()
    if not args.no_net:
        part3_uv_space(args.img, args.mask)


if __name__ == '__main__':
    main()
