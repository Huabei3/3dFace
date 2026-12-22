#!/usr/bin/env python3
"""convert_gauss_ply.py — 把 3DGS/2DGS 的 PLY 转成标准 xyz+RGB 点云 PLY

高斯 PLY 的顶点属性为 x,y,z,nx,ny,nz,f_dc_0..2,opacity,scale_0..2,rot_0..3，
颜色需由 SH 的 DC 分量还原：rgb = 0.5 + 0.28209479177387814 * f_dc
"""
import argparse
import numpy as np
from pathlib import Path

SH_C0 = 0.28209479177387814


def read_ply(path):
    with open(path, 'rb') as f:
        props, n, fmt = [], None, None
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            if line.startswith('format'):
                fmt = line.split()[1]
            elif line.startswith('element vertex'):
                n = int(line.split()[-1])
            elif line.startswith('property'):
                parts = line.split()
                if len(parts) == 3:
                    props.append((parts[2], parts[1]))
            elif line == 'end_header':
                break
        dtype = np.dtype([(name, '<f4' if t == 'float' else ('u1' if t == 'uchar' else '<f4'))
                          for name, t in props])
        data = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)
    return data


def write_ply(path, pts, rgb):
    n = len(pts)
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
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--max_points', type=int, default=120000)
    args = ap.parse_args()

    d = read_ply(args.src)
    names = d.dtype.names
    pts = np.stack([d['x'], d['y'], d['z']], 1).astype(np.float32)
    if all(k in names for k in ('f_dc_0', 'f_dc_1', 'f_dc_2')):
        rgb = np.stack([d['f_dc_0'], d['f_dc_1'], d['f_dc_2']], 1)
        rgb = np.clip(0.5 + SH_C0 * rgb, 0, 1) * 255.0
    elif 'red' in names:
        rgb = np.stack([d['red'], d['green'], d['blue']], 1).astype(np.float32)
    else:
        rgb = np.full((len(pts), 3), 160.0, np.float32)

    keep = np.isfinite(pts).all(1)
    if 'opacity' in names:
        keep &= d['opacity'] > -6.0
    pts, rgb = pts[keep], rgb[keep]
    if len(pts) > args.max_points:
        sel = np.random.default_rng(0).choice(len(pts), args.max_points, replace=False)
        pts, rgb = pts[sel], rgb[sel]
    write_ply(args.dst, pts, rgb.astype(np.uint8))
    ext = pts.max(0) - pts.min(0)
    print('%s -> %s  (%d 点, 包围盒 %s)' % (args.src, args.dst, len(pts), np.round(ext, 3)))


if __name__ == '__main__':
    main()
