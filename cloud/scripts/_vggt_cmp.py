"""VGGT 3view 对比图：原图 | 点云按同一相机渲染（背景=原图背景色），三视角一行一组
用法：
  python _vggt_compare.py 001 002 003          # 指定身份
  python _vggt_compare.py all                  # 全部 102 个
"""
import glob
import os
import sys
import numpy as np
from PIL import Image

D = "/root/autodl-tmp/3dface"
ROOT = D + "/logs/vggt_london/3view"
SCENES = D + "/data/london/scenes"
OUT = D + "/_out/vggt_compare/3view"
os.makedirs(OUT, exist_ok=True)
RES = 518


def read_ply(path):
    with open(path, "rb") as f:
        raw = f.read()
    idx = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:idx].decode("ascii", "ignore")
    n = int([l for l in header.splitlines() if l.startswith("element vertex")][0].split()[-1])
    buf = np.frombuffer(raw[idx:], dtype=np.uint8, count=n * 15).reshape(n, 15)
    xyz = buf[:, :12].copy().view(np.float32).reshape(n, 3)
    rgb = buf[:, 12:15].copy()
    return xyz, rgb


def bg_of(path, frame=6):
    im = np.array(Image.open(path).convert("RGB"))
    b = np.concatenate([im[:frame].reshape(-1, 3), im[-frame:].reshape(-1, 3),
                        im[:, :frame].reshape(-1, 3), im[:, -frame:].reshape(-1, 3)])
    return np.median(b, axis=0)


def render_view(xyz, rgb, E, K, bg, radius=1):
    n = xyz.shape[0]
    ph = np.concatenate([xyz, np.ones((n, 1), np.float32)], axis=1)
    pc = ph @ E.T                       # (N,3) world->camera
    z = pc[:, 2]
    ok = z > 1e-6
    pc, z, col = pc[ok], z[ok], rgb[ok]
    uv = pc @ K.T
    u = uv[:, 0] / uv[:, 2]
    v = uv[:, 1] / uv[:, 2]
    keep = (u >= 0) & (u < RES) & (v >= 0) & (v < RES)
    u, v, z, col = u[keep], v[keep], z[keep], col[keep]

    order = np.argsort(-z)              # 远的先画，近的覆盖
    u, v, col = u[order], v[order], col[order]

    img = np.tile(bg.astype(np.float32), (RES, RES, 1))
    ui = u.astype(np.int32)
    vi = v.astype(np.int32)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            uu = np.clip(ui + dx, 0, RES - 1)
            vv = np.clip(vi + dy, 0, RES - 1)
            img[vv, uu] = col
    return img.clip(0, 255).astype(np.uint8)


def one(ident):
    npz_p = "%s/npz/%s_3view.npz" % (ROOT, ident)
    ply_p = "%s/ply/%s_3view.ply" % (ROOT, ident)
    if not (os.path.exists(npz_p) and os.path.exists(ply_p)):
        print("SKIP", ident)
        return False
    d = np.load(npz_p, allow_pickle=True)
    E = d["extrinsics"].astype(np.float32)          # (3,3,4)
    K = d["intrinsics"].astype(np.float32)          # (3,3,3)
    names = [str(x) for x in d["image_names"]]
    xyz, rgb = read_ply(ply_p)

    rows = []
    for i, nm in enumerate(names):
        img_p = "%s/%s_3view/images/%s" % (SCENES, ident, nm)
        if not os.path.exists(img_p):
            print("  缺输入图", img_p)
            return False
        src = Image.open(img_p).convert("RGB")
        src = src.resize((RES, RES), Image.LANCZOS)
        bg = bg_of(img_p)
        r = render_view(xyz, rgb, E[i], K[i], bg, radius=1)
        rows.append(np.concatenate([np.array(src), r], axis=1))

    canvas = np.concatenate(rows, axis=0)
    Image.fromarray(canvas).save("%s/%s_3view_compare.png" % (OUT, ident))
    print("saved", ident, "views:", names)
    return True


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "all":
        ids = sorted(os.path.basename(p)[:3] for p in glob.glob(ROOT + "/npz/*_3view.npz"))
    else:
        ids = args
    ok = 0
    for i in ids:
        ok += 1 if one(i) else 0
    print("完成 %d/%d" % (ok, len(ids)))
