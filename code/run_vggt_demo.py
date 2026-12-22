#!/usr/bin/env python3
"""run_vggt_demo.py — VGGT 在官方 demo 输入（examples/）上跑原生推理

输入: <repo>/examples/<scene>/images/*.png|jpg
输出: <out>/<scene>/<scene>.ply       带 RGB 点云（MeshLab 可直接打开）
     <out>/<scene>/<scene>.npz       位姿/内参/深度/置信度
     <out>/summary.csv               每个场景一行

用法:
  python run_vggt_demo.py --scenes kitchen room llff_fern --stride 2 --conf-q 30
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = '/root/autodl-tmp/3dface/algorithm/vggt'
sys.path.insert(0, REPO)

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


def write_ply(path, pts, rgb):
    n = pts.shape[0]
    header = (
        'ply\n'
        'format binary_little_endian 1.0\n'
        'element vertex %d\n'
        'property float x\nproperty float y\nproperty float z\n'
        'property uchar red\nproperty uchar green\nproperty uchar blue\n'
        'end_header\n' % n
    )
    rec = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    rec['x'], rec['y'], rec['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec['red'], rec['green'], rec['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(rec.tobytes())


def to_np(x):
    return x.detach().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=REPO)
    ap.add_argument('--scenes', nargs='+', default=['kitchen', 'room', 'llff_fern'])
    ap.add_argument('--out', default='/root/autodl-tmp/3dface/logs/vggt_demo')
    ap.add_argument('--ckpt', default='/root/autodl-tmp/3dface/checkpoints/vggt/model.pt')
    ap.add_argument('--stride', type=int, default=2, help='像素下采样步长')
    ap.add_argument('--conf-q', type=float, default=30.0,
                    help='置信度分位数阈值（0=不过滤；30=丢掉置信度最低的30%%）')
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    device = 'cuda'
    cap = torch.cuda.get_device_capability()[0]
    dtype = torch.bfloat16 if cap >= 8 else torch.float16
    print('device=%s dtype=%s scenes=%s stride=%d conf_q=%.0f'
          % (device, dtype, args.scenes, args.stride, args.conf_q))

    model = VGGT()
    sd = torch.load(args.ckpt, map_location='cpu')
    info = model.load_state_dict(sd)
    print('权重加载: missing=%d unexpected=%d'
          % (len(info.missing_keys), len(info.unexpected_keys)))
    model = model.to(device).eval()

    rows = []
    t_all = time.time()
    for k, scene in enumerate(args.scenes, 1):
        sdir = Path(args.repo) / 'examples' / scene / 'images'
        imgs_paths = sorted([p for p in sdir.glob('*')
                             if p.suffix.lower() in ('.png', '.jpg', '.jpeg')])
        if not imgs_paths:
            print('[skip] %s 无图片 (%s)' % (scene, sdir))
            continue
        out = out_root / scene
        (out / 'ply').mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        try:
            images = load_and_preprocess_images([str(p) for p in imgs_paths]).to(device)
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=dtype):
                    preds = model(images)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print('[OOM] %s views=%d，跳过（可用 --scenes 单独跑更少帧）'
                  % (scene, len(imgs_paths)))
            continue

        H, W = images.shape[-2:]
        extr, intr = pose_encoding_to_extri_intri(preds['pose_enc'], image_size_hw=(H, W))
        extr_np = to_np(extr)[0]                                     # (S,3,4)
        intr_np = to_np(intr)[0]                                     # (S,3,3)
        depth = to_np(preds['depth'])
        depth = depth[0][..., 0] if depth.ndim == 5 else depth[0]    # (S,H,W)
        conf = to_np(preds['depth_conf'])[0]                         # (S,H,W)
        pts = unproject_depth_map_to_point_map(depth[..., None], extr_np, intr_np)  # (S,H,W,3)

        imgs = to_np(preds['images'])[0]
        if imgs.max() <= 1.5:
            imgs = imgs * 255.0
        rgb = np.transpose(imgs, (0, 2, 3, 1)).clip(0, 255).astype(np.uint8)

        np.savez_compressed(
            out / ('%s.npz' % scene),
            extrinsics=extr_np.astype(np.float32),
            intrinsics=intr_np.astype(np.float32),
            depth=depth.astype(np.float16),
            depth_conf=conf.astype(np.float16),
            image_names=np.array([p.name for p in imgs_paths]),
        )

        q = float(np.percentile(conf, args.conf_q)) if args.conf_q > 0 else -1.0
        ps = pts[:, ::args.stride, ::args.stride].reshape(-1, 3)
        cs = rgb[:, ::args.stride, ::args.stride].reshape(-1, 3)
        cf = conf[:, ::args.stride, ::args.stride].reshape(-1)
        keep = np.isfinite(ps).all(1) & (cf > q)
        ply = out / 'ply' / ('%s.ply' % scene)
        write_ply(ply, ps[keep], cs[keep])

        kept = ps[keep]
        ext = kept.max(0) - kept.min(0) if keep.any() else np.zeros(3)
        rows.append({
            'scene': scene, 'n_views': len(imgs_paths),
            'h': int(H), 'w': int(W),
            'mean_depth_conf': round(float(conf.mean()), 5),
            'conf_q': args.conf_q,
            'n_points': int(keep.sum()),
            'ply_MB': round(ply.stat().st_size / 1048576, 2),
            'extent_x': round(float(ext[0]), 4),
            'extent_y': round(float(ext[1]), 4),
            'extent_z': round(float(ext[2]), 4),
            'elapsed_s': round(time.time() - t0, 2),
        })
        print('[%d/%d] %s views=%d res=%dx%d conf=%.4f thr=%.4f pts=%d ply=%.1fMB %.1fs'
              % (k, len(args.scenes), scene, len(imgs_paths), W, H,
                 rows[-1]['mean_depth_conf'], q, rows[-1]['n_points'],
                 rows[-1]['ply_MB'], rows[-1]['elapsed_s']))
        torch.cuda.empty_cache()

    if rows:
        mf = out_root / 'summary.csv'
        with open(mf, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('-' * 62)
        print('完成 %d 个场景，总耗时 %.1fs' % (len(rows), time.time() - t_all))
        print('summary: %s' % mf)
        print('ply: %s/*/ply/' % out_root)


if __name__ == '__main__':
    main()
