#!/usr/bin/env python3
"""run_vggt_conf.py — 不重新推理，直接从已有 npz 重导出 ply，支持 conf 阈值去拖尾

用法:
  python run_vggt_conf.py --ids 001 --sets 3view --stride 3 --conf 1.0 1.5
输出: <out>/<id>_<set>_conf<val>.ply
RGB 用与推理完全相同的预处理 (load_and_preprocess_images)，保证与 depth 像素对齐。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = '/root/autodl-tmp/3dface/algorithm/vggt'
sys.path.insert(0, REPO)
from vggt.utils.load_fn import load_and_preprocess_images


def camera_points(depth, K, E, stride):
    """depth (H,W), K (3,3), E (3,4) world->cam  ->  (N,3) 世界坐标"""
    H, W = depth.shape
    v, u = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing='ij')
    d = depth[::stride, ::stride]
    ok = np.isfinite(d) & (d > 1e-6)
    u, v, d = u[ok].astype(np.float64), v[ok].astype(np.float64), d[ok].astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    cam = np.stack([x, y, d], axis=1)
    R, t = E[:, :3], E[:, 3]
    return (cam - t) @ R, ok


def write_ply(path, pts, rgb):
    n = pts.shape[0]
    head = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\n'
            'end_header\n' % n).encode('ascii')
    rec = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    rec['x'], rec['y'], rec['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec['red'], rec['green'], rec['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, 'wb') as f:
        f.write(head)
        f.write(rec.tobytes())
    print('  -> %s  %d pts  %.1f MB' % (path, n, path.stat().st_size / 1048576))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='+', default=['001'])
    ap.add_argument('--sets', nargs='+', default=['3view'])
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--conf', nargs='+', type=float, default=[1.0, 1.5])
    ap.add_argument('--npz-dir', default='/root/autodl-tmp/3dface/logs/vggt_london')
    ap.add_argument('--scene-dir', default='/root/autodl-tmp/3dface/data/london/scenes')
    ap.add_argument('--out', default='/root/autodl-tmp/3dface/logs/vggt_conf')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for sid in args.ids:
        for st in args.sets:
            tag = '%s_%s' % (sid.zfill(3), st)
            npz = Path(args.npz_dir) / st / 'npz' / (tag + '.npz')
            imgs = sorted((Path(args.scene_dir) / tag / 'images').glob('*.jpg'))
            if not npz.exists() or not imgs:
                print('[skip] %s npz=%s imgs=%d' % (tag, npz.exists(), len(imgs)))
                continue
            z = np.load(npz)
            extr = z['extrinsics'].astype(np.float32)
            intr = z['intrinsics'].astype(np.float32)
            depth = z['depth'].astype(np.float32)
            conf = z['depth_conf'].astype(np.float32)
            if depth.ndim == 4:
                depth = depth[..., 0]
            if conf.ndim == 4:
                conf = conf[..., 0]

            t = load_and_preprocess_images([str(p) for p in imgs])         # (S,3,H,W)
            rgb_full = (t.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
            if rgb_full.shape[1:3] != depth.shape[1:]:
                print('[warn] RGB %s 与 depth %s 不一致，跳过' % (rgb_full.shape, depth.shape))
                continue

            S = extr.shape[0]
            for thr in args.conf:
                pts_all, rgb_all = [], []
                for i in range(S):
                    w, ok = camera_points(depth[i], intr[i], extr[i], args.stride)
                    c = conf[i][::args.stride, ::args.stride][ok]
                    col = rgb_full[i][::args.stride, ::args.stride][ok]
                    keep = c > thr
                    pts_all.append(w[keep])
                    rgb_all.append(col[keep])
                pts = np.concatenate(pts_all)
                rgb = np.concatenate(rgb_all)
                ext = pts.max(0) - pts.min(0)
                name = '%s_conf%.2f.ply' % (tag, thr)
                print('[%s] thr=%.2f pts=%d extent=%s' % (tag, thr, len(pts), np.round(ext, 2)))
                write_ply(out / name, pts, rgb)


if __name__ == '__main__':
    main()
