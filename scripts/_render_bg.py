"""DECA 四视角渲染：透明背景 / 与输入图同色背景 / 与原图并排对比
用法：
  python _render_bg.py --name f01ih3k_33
  python _render_bg.py --name f01ih3k_33 --bg auto --size 640
输出（写到 {DECA_OUT}/{name}/ 下）：
  {name}_tex4view_rgba.png   透明背景四视角
  {name}_tex4view_bg.png     背景=输入图背景色 的四视角
  {name}_compare.png         输入原图 + 四视角（同一背景色）并排
"""
import argparse
import os
import numpy as np
import torch
from PIL import Image
from pytorch3d.io import load_objs_as_meshes, load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    FoVPerspectiveCameras, look_at_view_transform,
    RasterizationSettings, MeshRenderer, MeshRasterizer,
    SoftPhongShader, PointLights, AmbientLights,
)
from pytorch3d.renderer.mesh.textures import TexturesUV

device = torch.device("cpu")
D = "/root/autodl-tmp/3dface"
SRC_ROOT = "/root/autodl-tmp/rendered_2max"
TEX_ROOT = "/root/autodl-tmp/tex_fill"


def load_mesh(obj_path):
    try:
        return load_objs_as_meshes([obj_path], device=device, load_textures=True)
    except Exception as e:
        print("mtl 解析失败(%s)，手工加载贴图" % type(e).__name__)
        obj_dir = os.path.dirname(obj_path)
        base = os.path.splitext(os.path.basename(obj_path))[0]
        verts, faces, aux = load_obj(obj_path, load_textures=False, device=device)
        img = torch.from_numpy(np.array(Image.open(os.path.join(obj_dir, base + ".png"))
                                        .convert("RGB"))).float().to(device) / 255.0
        tex = TexturesUV(maps=[img], faces_uvs=faces.textures_idx[None].to(device),
                         verts_uvs=aux.verts_uvs[None].to(device))
        return Meshes(verts=[verts], faces=[faces.verts_idx], textures=tex)


def render_rgba(mesh, azim, size):
    v = mesh.verts_packed()
    c = v.mean(0, keepdim=True)
    s = 1.0 / (v - c).norm(dim=1).max().item()
    mesh = mesh.scale_verts(s)
    mesh = mesh.offset_verts((-c[0] * s).repeat(v.shape[0], 1))

    R, T = look_at_view_transform(dist=8.0, elev=0.0, azim=azim, device=device)
    cams = FoVPerspectiveCameras(device=device, R=R, T=T, fov=15.0)
    loc = cams.get_camera_center() + torch.tensor([[0.5, 0.8, 0.0]], device=device)
    # PointLights 自带 ambient_color，用它同时提供偏平的整体亮度和少量方向性阴影
    pts = PointLights(device=device, location=loc, ambient_color=((0.90, 0.90, 0.90),),
                      diffuse_color=((0.18, 0.18, 0.18),), specular_color=((0.03, 0.03, 0.03),))
    rasterizer = MeshRasterizer(
        cameras=cams,
        raster_settings=RasterizationSettings(image_size=size, blur_radius=0.0, faces_per_pixel=1))
    frag = rasterizer(mesh)
    shader = SoftPhongShader(device=device, cameras=cams, lights=pts)
    img = shader(frag, mesh)[0].cpu().numpy()[..., :3]   # (H, W, 3)
    mask = (frag.pix_to_face[0, ..., 0] >= 0).cpu().numpy().astype(np.float32)  # (H, W) 前景=1
    return img, mask


def crop_box(alphas, pad=12):
    """按 alpha 联合包围盒求裁剪框，四视角共用"""
    ms = np.stack([a > 0.05 for a in alphas], axis=0)   # (N, H, W)
    ys = np.where(np.any(ms, axis=(0, 2)))[0]
    xs = np.where(np.any(ms, axis=(0, 1)))[0]
    if len(ys) == 0:
        h, w = alphas[0].shape
        return 0, h, 0, w
    h, w = alphas[0].shape
    y0, y1 = max(ys[0] - pad, 0), min(ys[-1] + pad + 1, h)
    x0, x1 = max(xs[0] - pad, 0), min(xs[-1] + pad + 1, w)
    return y0, y1, x0, x1


def bg_color_of(path, frame=8):
    im = np.array(Image.open(path).convert("RGB"))
    border = np.concatenate([im[:frame].reshape(-1, 3), im[-frame:].reshape(-1, 3),
                             im[:, :frame].reshape(-1, 3), im[:, -frame:].reshape(-1, 3)])
    return tuple(int(x) for x in np.median(border, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="如 f01ih3k_33")
    ap.add_argument("--src", default=None, help="输入图路径，缺省自动推断")
    ap.add_argument("--obj", default=None, help="缺省用 tex_fill 里的填底版 obj")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--azims", default="0,90,180,270")
    a = ap.parse_args()

    name = a.name
    subj = name.split("h")[0]                 # f01i / f10i
    src = a.src or os.path.join(SRC_ROOT, subj, name + ".jpg")
    obj = a.obj or os.path.join(TEX_ROOT, name, name + ".obj")
    if not os.path.exists(obj):
        obj = os.path.join(D, "_out", "deca_2max_test", name, name + ".obj")
    outdir = a.outdir or os.path.join(D, "_out", "deca_2max_test", name)
    os.makedirs(outdir, exist_ok=True)

    bg = bg_color_of(src)
    print("输入图:", src)
    print("obj   :", obj)
    print("背景色:", bg)

    mesh = load_mesh(obj)
    azims = [float(z) for z in a.azims.split(",")]
    rgbs, alphas = [], []
    for z in azims:
        c, al = render_rgba(mesh, z, a.size)
        rgbs.append(c)
        alphas.append(al)
    y0, y1, x0, x1 = crop_box(alphas)
    rgbs = [r[y0:y1, x0:x1] for r in rgbs]
    alphas = [a[y0:y1, x0:x1] for a in alphas]

    # 1) 透明背景
    rgba = np.concatenate([np.concatenate([np.dstack([rgbs[i], alphas[i]]) for i in range(len(azims))], axis=1)], axis=0)
    Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), mode="RGBA").save(
        os.path.join(outdir, name + "_tex4view_rgba.png"))

    # 2) 背景 = 输入图背景色
    bgv = np.array(bg, dtype=np.float32) / 255.0
    panels = []
    for i in range(len(azims)):
        comp = rgbs[i] * alphas[i][..., None] + bgv[None, None, :] * (1 - alphas[i][..., None])
        panels.append(comp)
    canvas = np.concatenate(panels, axis=1)
    Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(outdir, name + "_tex4view_bg.png"))

    # 3) 原图 + 四视角 并排（同一背景色）
    inp = Image.open(src).convert("RGB")
    hh = canvas.shape[0]
    ww = int(inp.width * hh / inp.height)
    inp_r = np.array(inp.resize((ww, hh), Image.LANCZOS)).astype(np.float32) / 255.0
    cmp_img = np.concatenate([inp_r, canvas], axis=1)
    Image.fromarray((np.clip(cmp_img, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(outdir, name + "_compare.png"))

    print("saved:", outdir, "-> _tex4view_rgba.png / _tex4view_bg.png / _compare.png")


if __name__ == "__main__":
    main()
