#!/usr/bin/env python3
"""convert_flare.py — FLARE 的 pred.npz -> PLY + 指标

pred.npz 字段：pts3d (S,H,W,3)、vert_color (S,H,W,3)、poses (S,4,4)、intrinsic (标量)、images、mask
"""
import argparse
import csv
import numpy as np
from pathlib import Path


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/root/autodl-tmp/3dface/logs/flare_london/3view')
    ap.add_argument('--stride', type=int, default=2)
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        npz = d / 'pred.npz'
        if not npz.exists():
            print('[skip] %s 无 pred.npz' % d.name)
            continue
        z = np.load(npz)
        pts = z['pts3d'].astype(np.float32)            # (S,H,W,3)
        cols = z['vert_color']
        mask = z['mask'] if 'mask' in z.files else np.ones(pts.shape[:3], bool)

        # 深度起伏指标（用第一视角 z）
        zz = pts[0][..., 2]
        fg = zz < np.percentile(zz, 40)
        span = float((np.percentile(zz[fg], 95) - np.percentile(zz[fg], 5)) /
                     max(np.median(zz[fg]), 1e-9))

        m = mask.astype(bool) & np.isfinite(pts).all(-1)
        P = pts[m]
        C = cols[m]
        if C.max() <= 1.5:
            C = C * 255.0
        C = C.clip(0, 255).astype(np.uint8)
        sel = np.arange(0, len(P), args.stride)
        write_ply(d / ('%s_3view.ply' % d.name), P[sel], C[sel])

        ext = P.max(0) - P.min(0)
        rows.append(dict(identity=d.name, set='3view', n_views=int(pts.shape[0]),
                         mean_relief=round(span, 4), n_points=int(len(P)),
                         extent_x=round(float(ext[0]), 4),
                         extent_y=round(float(ext[1]), 4),
                         extent_z=round(float(ext[2]), 4)))
        print('%s relief=%.4f pts=%d' % (d.name, span, len(P)))

    if rows:
        with open(root / 'summary.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('summary -> %s' % (root / 'summary.csv'))


if __name__ == '__main__':
    main()
