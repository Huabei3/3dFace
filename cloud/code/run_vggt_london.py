#!/usr/bin/env python3
"""run_vggt_london.py — VGGT 在 London Set 多视角场景上跑推理

输入: <root>/<id>_<set>/images/*.jpg
输出: <out>/npz/<id>_<set>.npz     位姿/内参/深度/置信度
     <out>/ply/<id>_<set>.ply     融合点云（stride 下采样、带颜色）
     <out>/summary.csv            每个场景一行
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
    """pts (N,3) float32 / rgb (N,3) uint8 -> 二进制 PLY，无需 trimesh。"""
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
    ap.add_argument('--root', default='/root/autodl-tmp/3dface/data/london/scenes')
    ap.add_argument('--set', default='3view', choices=['3view', '5view'])
    ap.add_argument('--ids', default='', help='逗号分隔，如 001,002；留空=全部')
    ap.add_argument('--out', default='')
    ap.add_argument('--ckpt', default='/root/autodl-tmp/3dface/checkpoints/vggt/model.pt')
    ap.add_argument('--stride', type=int, default=4, help='点云下采样步长')
    args = ap.parse_args()

    out = Path(args.out or ('/root/autodl-tmp/3dface/logs/vggt_london/' + args.set))
    (out / 'npz').mkdir(parents=True, exist_ok=True)
    (out / 'ply').mkdir(parents=True, exist_ok=True)

    scenes = sorted(p for p in Path(args.root).glob('*_' + args.set) if p.is_dir())
    if args.ids:
        want = {'%s_%s' % (s.strip().zfill(3), args.set) for s in args.ids.split(',') if s.strip()}
        scenes = [p for p in scenes if p.name in want]
    if not scenes:
        sys.exit('没有匹配的场景，检查 --root / --set / --ids')

    device = 'cuda'
    cap = torch.cuda.get_device_capability()[0]
    dtype = torch.bfloat16 if cap >= 8 else torch.float16
    print('device=%s dtype=%s scenes=%d set=%s' % (device, dtype, len(scenes), args.set))

    model = VGGT()
    sd = torch.load(args.ckpt, map_location='cpu')
    info = model.load_state_dict(sd)
    print('权重加载: missing=%d unexpected=%d'
          % (len(info.missing_keys), len(info.unexpected_keys)))
    model = model.to(device).eval()

    rows = []
    t_all = time.time()
    for k, sdir in enumerate(scenes, 1):
        sid = sdir.name.split('_')[0]
        img_paths = sorted((sdir / 'images').glob('*.jpg'))
        if not img_paths:
            print('[skip] %s 无图片' % sdir.name)
            continue
        t0 = time.time()
        images = load_and_preprocess_images([str(p) for p in img_paths]).to(device)
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype):
                preds = model(images)
        H, W = images.shape[-2:]
        extr, intr = pose_encoding_to_extri_intri(preds['pose_enc'], image_size_hw=(H, W))

        extr_np = to_np(extr)[0]                       # (S,3,4)
        intr_np = to_np(intr)[0]                       # (S,3,3)
        depth = to_np(preds['depth'])
        depth = depth[0][..., 0] if depth.ndim == 5 else depth[0]   # (S,H,W)
        conf = to_np(preds['depth_conf'])[0]           # (S,H,W)
        pts = unproject_depth_map_to_point_map(depth[..., None], extr_np, intr_np)  # (S,H,W,3)

        imgs = to_np(preds['images'])[0]               # (S,3,H,W)
        if imgs.max() <= 1.5:
            imgs = imgs * 255.0
        rgb = np.transpose(imgs, (0, 2, 3, 1)).clip(0, 255).astype(np.uint8)  # (S,H,W,3)

        np.savez_compressed(
            out / 'npz' / ('%s_%s.npz' % (sid, args.set)),
            extrinsics=extr_np.astype(np.float32),
            intrinsics=intr_np.astype(np.float32),
            depth=depth.astype(np.float16),
            depth_conf=conf.astype(np.float16),
            image_names=np.array([p.name for p in img_paths]),
        )

        ps = pts[:, ::args.stride, ::args.stride].reshape(-1, 3)
        cs = rgb[:, ::args.stride, ::args.stride].reshape(-1, 3)
        cf = conf[:, ::args.stride, ::args.stride].reshape(-1)
        keep = np.isfinite(ps).all(1) & (cf > 0)
        write_ply(out / 'ply' / ('%s_%s.ply' % (sid, args.set)), ps[keep], cs[keep])

        ext = ps[keep].max(0) - ps[keep].min(0) if keep.any() else np.zeros(3)
        rows.append({
            'identity': sid, 'set': args.set, 'n_views': len(img_paths),
            'mean_depth_conf': round(float(conf.mean()), 5),
            'n_points': int(keep.sum()),
            'extent_x': round(float(ext[0]), 4),
            'extent_y': round(float(ext[1]), 4),
            'extent_z': round(float(ext[2]), 4),
            'elapsed_s': round(time.time() - t0, 2),
        })
        print('[%3d/%3d] %s views=%d conf=%.4f pts=%d %.1fs'
              % (k, len(scenes), sid, len(img_paths),
                 rows[-1]['mean_depth_conf'], rows[-1]['n_points'], rows[-1]['elapsed_s']))

    mf = out / 'summary.csv'
    with open(mf, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('-' * 62)
    print('完成 %d 个场景，总耗时 %.1fs，平均 %.2fs/场景'
          % (len(rows), time.time() - t_all,
             (time.time() - t_all) / max(len(rows), 1)))
    print('summary: %s' % mf)
    print('npz/ply: %s' % out)


if __name__ == '__main__':
    main()
