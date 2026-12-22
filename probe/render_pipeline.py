#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
render_pipeline.py  --  33 个肤色渲染点的三条路线对比 + 出图

对一张 {subj}{scene}_33.jpg 做：
  ② 2D 路线      : 原图 Lab + w*(0,da,db) -> sRGB -> 33 张图 -> ave_lab_rendered
  ③ UV 路线      : DECA 展开 -> UV 上同样平移 -> 33 张 UV -> ave_lab_rendered_uv
  ④ 3D->2D 正视  : 33 张 UV 用 DECA 渲染器投影回 224 -> ave_lab_3dto2d
  ⑤ 输出 CSV（33 行 x 9 列）+ 三张拼图（方便肉眼核对）

用法：
  cd /root/autodl-tmp/3dface/DECA
  /root/autodl-tmp/envs/face38/bin/python ../probe/render_pipeline.py \
      --subject f01i --scene h3k --save-images
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import lab2rgb, rgb2lab
from skimage.transform import SimilarityTransform, warp

DECA_DIR = '/root/autodl-tmp/3dface/DECA'
sys.path.insert(0, DECA_DIR)

_T0 = time.time()


def tick(msg):
    print('    [t+%6.1fs] %s' % (time.time() - _T0, msg), flush=True)


def find_mask(mask_root, subj, scene):
    for ext in ('.JPG', '.jpg', '.png'):
        p = os.path.join(mask_root, subj, scene.upper() + ext)
        if os.path.isfile(p):
            return p
    low = [c for c in glob.glob(os.path.join(mask_root, subj, '*'))
           if os.path.basename(c).lower() == (scene + '.jpg').lower()]
    return low[0] if low else None


def wmean(lab, w):
    w = w.astype(np.float64)
    s = w.sum()
    if s <= 0:
        return np.array([np.nan] * 3)
    if lab.ndim == 2:
        return (lab * w[:, None]).sum(0) / s
    return (lab * w[..., None]).sum((0, 1)) / s


def montage(imgs, cols=6, tile=224, labels=None, pad=4, bg=255):
    """把一组 BGR 小图拼成棋盘格；imgs 里每张都会 resize 到 tile×tile"""
    n = len(imgs)
    rows = int(np.ceil(n / cols))
    canvas = np.full((rows * (tile + pad) + pad, cols * (tile + pad) + pad, 3), bg, np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        y = pad + r * (tile + pad)
        x = pad + c * (tile + pad)
        t = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
        canvas[y:y + tile, x:x + tile] = t
        if labels:
            cv2.putText(canvas, labels[k], (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', required=True)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--cond', default='33')
    ap.add_argument('--deltas', default='/root/autodl-tmp/3dface/probe/deltas_33.csv')
    ap.add_argument('--img-root', default='/root/autodl-tmp/rendered_2max')
    ap.add_argument('--mask-root', default='/root/autodl-tmp/mask')
    ap.add_argument('--out', default='/root/autodl-tmp/3dface/_out/render33')
    ap.add_argument('--save-images', action='store_true')
    ap.add_argument('--native-render', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.chdir(DECA_DIR)

    stem = '%s%s_%s' % (args.subject, args.scene, args.cond)
    img_path = os.path.join(args.img_root, args.subject, stem + '.jpg')
    msk_path = find_mask(args.mask_root, args.subject, args.scene)
    assert os.path.isfile(img_path), '找不到图: %s' % img_path
    assert msk_path, '找不到 mask: %s/%s/%s.*' % (args.mask_root, args.subject, args.scene)

    deltas = np.loadtxt(args.deltas, delimiter=',', skiprows=1, usecols=(1, 2))
    print('[in] %s\n     mask=%s\n     deltas=%s' % (img_path, msk_path, deltas.shape))

    # ---------------- 读图 + 软权重 mask ----------------
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255.
    H, W = img.shape[:2]
    msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    assert msk.shape[:2] == (H, W), 'mask 尺寸不符: %s vs %s' % (msk.shape, img.shape)
    w2d = msk / 255.
    w2d = w2d / max(w2d.max(), 1e-6)
    sel = w2d > 0
    tick('read img+mask')
    print('[2D] %dx%d  mask 有效像素=%d (%.2f%%)' % (W, H, sel.sum(), 100. * sel.mean()))

    lab = rgb2lab(img)
    w_sel = w2d[sel].astype(np.float64)
    lab_sel = lab[sel]
    ave0 = wmean(lab_sel, w_sel)
    print('[2D] 原图 ave_lab = %.3f %.3f %.3f' % tuple(ave0))

    out2d = os.path.join(args.out, '2d', stem)
    if args.save_images:
        os.makedirs(out2d, exist_ok=True)
    rows, thumbs2d = [], []

    # ---------------- ② 2D 路线 ----------------
    for i, (da, db) in enumerate(deltas, start=1):
        shift = np.array([0.0, da, db])
        lab_r = lab_sel + w_sel[:, None] * shift
        rgb_r = np.clip(lab2rgb(lab_r.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1)
        ave_r = wmean(rgb2lab(rgb_r.reshape(-1, 1, 3)).reshape(-1, 3), w_sel)
        rows.append({'cond': i, 'delta_a': da, 'delta_b': db,
                     'r_L': ave_r[0], 'r_a': ave_r[1], 'r_b': ave_r[2]})
        if args.save_images:
            full = lab.copy()
            full[sel] = lab_r
            out = (np.clip(lab2rgb(full), 0, 1)[:, :, ::-1] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out2d, '%s_c%02d.jpg' % (stem, i)), out,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            thumbs2d.append(out)
    tick('2D: 33 renders')
    print('[2D] cond33 ave_lab_rendered = %.3f %.3f %.3f'
          % (rows[-1]['r_L'], rows[-1]['r_a'], rows[-1]['r_b']))

    # ---------------- DECA：UV 展开 ----------------
    from decalib.deca import DECA
    from decalib.datasets import datasets
    from decalib.utils.config import cfg

    stage = '/root/autodl-tmp/_stage_%s' % stem
    os.makedirs(stage, exist_ok=True)
    for f in os.listdir(stage):
        os.remove(os.path.join(stage, f))
    os.symlink(os.path.abspath(img_path), os.path.join(stage, stem + '.jpg'))

    td = datasets.TestData(stage, iscrop=True, face_detector='fan')
    item = td[0]
    images = item['image'][None].cuda()
    m224 = np.clip(warp(w2d, SimilarityTransform(matrix=item['tform'].numpy()).inverse,
                        output_shape=(224, 224), order=1), 0, 1)

    cfg.model.use_tex = False
    cfg.rasterizer_type = 'pytorch3d'
    deca = DECA(config=cfg, device='cuda')
    with torch.no_grad():
        codedict = deca.encode(images)
        opdict, _ = deca.decode(codedict)
    tick('DECA init + encode + decode')

    uv_rgb = np.clip(opdict['uv_texture_gt'][0].permute(1, 2, 0).cpu().numpy(), 0, 1)
    uvp = deca.render.world2uv(opdict['trans_verts'])
    grid_uv = uvp[:, :2].permute(0, 2, 3, 1)
    ne = (uvp[0].abs().max(0)[0] > 0).cpu().numpy().astype(np.float32)
    cover = (deca.uv_face_mask[0, 0].cpu().numpy() * deca.uv_face_eye_mask[0, 0].cpu().numpy())
    warped_s = F.grid_sample(torch.tensor(m224, device='cuda')[None, None],
                             grid_uv, mode='bilinear')[0, 0].cpu().numpy()
    w_uv = np.clip(warped_s * ne * cover, 0, 1)
    lab_uv = rgb2lab(uv_rgb)
    sel_uv = w_uv > 1e-6
    w_uv_sel = w_uv[sel_uv].astype(np.float64)
    lab_uv_sel = lab_uv[sel_uv]
    print('[UV] 有效 texel=%d  ave_lab_uv = %.3f %.3f %.3f'
          % (sel_uv.sum(), *wmean(lab_uv_sel, w_uv_sel)))

    # ---------------- ③ UV 路线 ----------------
    outuv = os.path.join(args.out, 'uv', stem)
    if args.save_images:
        os.makedirs(outuv, exist_ok=True)
    thumbsuv = []
    for i, (da, db) in enumerate(deltas, start=1):
        shift = np.array([0.0, da, db])
        lab_r = lab_uv_sel + w_uv_sel[:, None] * shift
        rgb_r = np.clip(lab2rgb(lab_r.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1)
        ave_r = wmean(rgb2lab(rgb_r.reshape(-1, 1, 3)).reshape(-1, 3), w_uv_sel)
        rows[i - 1].update({'u_L': ave_r[0], 'u_a': ave_r[1], 'u_b': ave_r[2]})
        if args.save_images:
            full = lab_uv.copy()
            full[sel_uv] = lab_r
            out = (np.clip(lab2rgb(full), 0, 1)[:, :, ::-1] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(outuv, '%s_c%02d_uv.png' % (stem, i)), out)
            thumbsuv.append(out)
    tick('UV: 33 renders')
    print('[UV] cond33 ave_lab_rendered_uv = %.3f %.3f %.3f'
          % (rows[-1]['u_L'], rows[-1]['u_a'], rows[-1]['u_b']))

    # ---------------- ④ 3D -> 2D 正视图 ----------------
    out3d = os.path.join(args.out, 'front', stem)
    if args.save_images:
        os.makedirs(out3d, exist_ok=True)
    grid = opdict['grid']
    alpha = opdict['alpha_images'][0, 0].cpu().numpy()
    bg224 = images[0].permute(1, 2, 0).cpu().numpy()
    # UV 岛外是 0.7 灰填，合成时要把它排除，否则耳朵/颈部会糊成灰蓝
    cover_img = F.grid_sample(torch.tensor(cover, device='cuda')[None, None], grid,
                              mode='bilinear')[0, 0].cpu().numpy()
    cover_img = np.clip(cover_img, 0, 1)
    mf = F.grid_sample(torch.tensor(w_uv, device='cuda')[None, None], grid,
                       mode='bilinear')[0, 0].cpu().numpy()
    mf = np.clip(mf, 0, 1) * alpha
    sel_f = mf > 1e-6
    w_f = mf[sel_f].astype(np.float64)
    print('[3D] 正视图有效像素=%d  Σw=%.1f' % (sel_f.sum(), w_f.sum()))

    thumbsf = []
    for i, (da, db) in enumerate(deltas, start=1):
        shift = np.array([0.0, da, db])
        lab_r = lab_uv_sel + w_uv_sel[:, None] * shift
        rgb_r = np.clip(lab2rgb(lab_r.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1)
        uv_full = uv_rgb.copy()
        uv_full[sel_uv] = rgb_r
        albedo = torch.tensor(uv_full, device='cuda').permute(2, 0, 1)[None].float()
        if args.native_render:
            with torch.no_grad():
                ops = deca.render(opdict['verts'].clone(), opdict['trans_verts'].clone(),
                                  albedo, h=224, w=224)
            front = ops['images'][0].permute(1, 2, 0).cpu().numpy()
            a_img = ops['alpha_images'][0, 0].cpu().numpy()
        else:
            front = F.grid_sample(albedo, grid, align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
            a_img = alpha
        w_comp = np.clip(a_img * cover_img, 0, 1)
        front = front * w_comp[..., None] + bg224 * (1 - w_comp[..., None])
        ave_f = wmean(rgb2lab(np.clip(front, 0, 1))[sel_f], w_f)
        rows[i - 1].update({'f_L': ave_f[0], 'f_a': ave_f[1], 'f_b': ave_f[2]})
        if args.save_images:
            out = (np.clip(front, 0, 1)[:, :, ::-1] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out3d, '%s_c%02d_front.png' % (stem, i)), out)
            thumbsf.append(out)
    tick('3D->2D: 33 renders')

    # ---------------- ⑤ CSV + 拼图 ----------------
    csv_path = os.path.join(args.out, '%s_render33.csv' % stem)
    cols = ['cond', 'delta_a', 'delta_b', 'r_L', 'r_a', 'r_b',
            'u_L', 'u_a', 'u_b', 'f_L', 'f_a', 'f_b']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)
    print('[out] %s' % csv_path)

    if args.save_images:
        labels = ['c%02d' % (k + 1) for k in range(len(thumbsf))]
        # 第一格放"原始 224 裁剪"，方便一眼对比 33 个条件相对原图的走向
        orig224 = (np.clip(bg224, 0, 1)[:, :, ::-1] * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(args.out, '%s_montage_front.png' % stem),
                    montage([orig224] + thumbsf, 6, 224, ['orig'] + labels))
        cv2.imwrite(os.path.join(args.out, '%s_montage_uv.png' % stem),
                    montage(thumbsuv, 6, 256, labels))
        cv2.imwrite(os.path.join(args.out, '%s_montage_2d.png' % stem),
                    montage(thumbs2d, 6, 224, labels))
        print('[out] montage_front / montage_uv / montage_2d')
        tick('save images + montages')

    r0 = rows[-1]
    print('[check] cond33(零偏移) 2D %.3f %.3f %.3f | UV %.3f %.3f %.3f | 3D->2D %.3f %.3f %.3f'
          % (r0['r_L'], r0['r_a'], r0['r_b'], r0['u_L'], r0['u_a'], r0['u_b'],
             r0['f_L'], r0['f_a'], r0['f_b']))


if __name__ == '__main__':
    main()
