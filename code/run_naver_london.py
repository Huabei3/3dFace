#!/usr/bin/env python3
"""run_naver_london.py — DUSt3R / MASt3R 在 London Set 上批量推理（含全局对齐）

用法:
  python run_naver_london.py --model dust3r --set 3view --ids 001,002,003
  python run_naver_london.py --model mast3r --set 3view

输出:
  <out>/npz/<id>_<set>.npz    pts3d/poses/focals/masks
  <out>/ply/<id>_<set>.ply    融合点云（带 RGB）
  <out>/summary.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = '/root/autodl-tmp/3dface'
CKPT = {
    'dust3r': ROOT + '/checkpoints/dust3r/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth',
    'mast3r': ROOT + '/checkpoints/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth',
}


def write_ply(path, pts, rgb):
    n = pts.shape[0]
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              'end_header\n' % n)
    rec = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    rec['x'], rec['y'], rec['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec['red'], rec['green'], rec['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(rec.tobytes())


def relief_of(pts2d):
    """pts2d: (H,W,3) 相机系点图 -> 前景深度起伏指标"""
    z = pts2d[..., 2].astype('float64')
    fg = np.isfinite(z) & (z < np.percentile(z[np.isfinite(z)], 40))
    if fg.sum() < 100:
        return 0.0, 0.0
    m = float(np.median(z[fg]))
    span = (np.percentile(z[fg], 95) - np.percentile(z[fg], 5)) / max(m, 1e-9)
    return span, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['dust3r', 'mast3r'])
    ap.add_argument('--root', default=ROOT + '/data/london/scenes')
    ap.add_argument('--set', default='3view', choices=['3view', '5view'])
    ap.add_argument('--ids', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--image_size', type=int, default=512)
    ap.add_argument('--niter', type=int, default=300)
    ap.add_argument('--stride', type=int, default=2)
    args = ap.parse_args()

    if args.model == 'mast3r':
        sys.path.insert(0, ROOT + '/algorithm/mast3r')
        import mast3r.utils.path_to_dust3r  # noqa
        from mast3r.model import AsymmetricMASt3R as Model
    else:
        sys.path.insert(0, ROOT + '/algorithm/dust3r')
        from dust3r.model import AsymmetricCroCo3DStereo as Model

    from dust3r.inference import inference
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

    out = Path(args.out or ('%s/logs/%s_london/%s' % (ROOT, args.model, args.set)))
    (out / 'npz').mkdir(parents=True, exist_ok=True)
    (out / 'ply').mkdir(parents=True, exist_ok=True)

    scenes = sorted(p for p in Path(args.root).glob('*_' + args.set) if p.is_dir())
    if args.ids:
        want = {'%s_%s' % (s.strip().zfill(3), args.set) for s in args.ids.split(',') if s.strip()}
        scenes = [p for p in scenes if p.name in want]
    if not scenes:
        sys.exit('没有匹配场景')

    dev = 'cuda'
    print('model=%s set=%s scenes=%d' % (args.model, args.set, len(scenes)), flush=True)
    model = Model.from_pretrained(CKPT[args.model]).to(dev).eval()

    rows = []
    t_all = time.time()
    for k, sdir in enumerate(scenes, 1):
        sid = sdir.name.split('_')[0]
        paths = sorted((sdir / 'images').glob('*.jpg'))
        if len(paths) < 2:
            print('[skip] %s 图片不足' % sdir.name)
            continue
        t0 = time.time()
        images = load_images([str(p) for p in paths], size=args.image_size)
        pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
        output = inference(pairs, model, dev, batch_size=1, verbose=False)
        scene = global_aligner(output, device=dev, mode=GlobalAlignerMode.PointCloudOptimizer)
        scene.compute_global_alignment(init='mst', niter=args.niter, schedule='cosine', lr=0.01)

        pts_list = [p.detach().float().cpu().numpy() for p in scene.get_pts3d()]
        masks = [m.detach().cpu().numpy() for m in scene.get_masks()]
        poses = np.stack([p.detach().float().cpu().numpy() for p in scene.get_im_poses()])
        focals = np.array([float(f) for f in scene.get_focals()])
        imgs = [np.asarray(im) for im in scene.imgs]

        spans = []
        allp, allc = [], []
        for i, P in enumerate(pts_list):
            spans.append(relief_of(P)[0])
            m = masks[i] & np.isfinite(P).all(-1)
            rgb = imgs[i]
            if rgb.max() <= 1.5:
                rgb = rgb * 255.0
            allp.append(P[m])
            allc.append(rgb[m].astype(np.uint8))
        pts = np.concatenate(allp)
        cols = np.concatenate(allc)
        sel = np.arange(0, len(pts), args.stride)
        write_ply(out / 'ply' / ('%s_%s.ply' % (sid, args.set)), pts[sel], cols[sel])

        np.savez_compressed(
            out / 'npz' / ('%s_%s.npz' % (sid, args.set)),
            pts3d=np.stack([p.astype(np.float32) for p in pts_list]),
            poses=poses.astype(np.float32),
            focals=focals.astype(np.float32),
            image_names=np.array([p.name for p in paths]),
        )
        ext = pts.max(0) - pts.min(0)
        rows.append({
            'identity': sid, 'set': args.set, 'n_views': len(paths),
            'mean_relief': round(float(np.mean(spans)), 4),
            'n_points': int(len(pts)),
            'extent_x': round(float(ext[0]), 4),
            'extent_y': round(float(ext[1]), 4),
            'extent_z': round(float(ext[2]), 4),
            'elapsed_s': round(time.time() - t0, 2),
        })
        print('[%3d/%3d] %s views=%d relief=%.4f pts=%d %.1fs'
              % (k, len(scenes), sid, len(paths), rows[-1]['mean_relief'],
                 rows[-1]['n_points'], rows[-1]['elapsed_s']), flush=True)

    mf = out / 'summary.csv'
    with open(mf, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('-' * 62)
    print('完成 %d 场景，总耗时 %.1fs，平均 %.2fs/场景'
          % (len(rows), time.time() - t_all, (time.time() - t_all) / max(len(rows), 1)))
    print('summary: %s' % mf)


if __name__ == '__main__':
    main()
