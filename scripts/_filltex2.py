"""把 DECA UV 贴图的 178 灰底用「最近邻扩散」填补（比填单个平均色更自然，能消掉 UV 岛边缘的横向拉花）
用法：python _filltex2.py f01ih3k_33
"""
import os
import sys
import numpy as np
from PIL import Image
from scipy import ndimage

name = sys.argv[1]
src_dir = "/root/autodl-tmp/3dface/_out/deca_2max_test/" + name
out_dir = "/root/autodl-tmp/tex_fill/" + name
os.makedirs(out_dir, exist_ok=True)

img = np.array(Image.open(os.path.join(src_dir, name + ".png")).convert("RGB")).astype(np.float32)
bg = (np.abs(img - 178.0).max(axis=2) < 10)

# 最近邻填充：每个背景像素取离它最近的有效像素颜色
idx = ndimage.distance_transform_edt(bg, return_distances=False, return_indices=True)
out = img[tuple(idx)]
# 轻度模糊，抹平扩散产生的硬边界
out = ndimage.gaussian_filter(out, sigma=(0.8, 0.8, 0))
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, name + "_fill.png"))

with open(os.path.join(out_dir, name + ".mtl"), "w") as f:
    f.write("newmtl FaceTexture\nmap_Kd %s_fill.png\n" % name)

obj_link = os.path.join(out_dir, name + ".obj")
if os.path.lexists(obj_link):
    os.remove(obj_link)
os.symlink(os.path.join(src_dir, name + ".obj"), obj_link)
print("bg %.1f%% nearest-neighbour filled -> %s" % (100 * bg.mean(), out_dir))
