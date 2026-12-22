"""UV 贴图空白（178 灰 + 照片白底）用「肤色中位数」填充
——最近邻扩散会把照片白底一起扩散成白脑壳，所以这里改回中位数填色 + 轻微羽化
用法：python _filltex3.py f01ih3k_33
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

# 空白 = 178 灰底 或 照片白底(>230)
blank = ((np.abs(img - 178.0).max(axis=2) < 12)) | (img.min(axis=2) > 225)
skin = img[~blank].reshape(-1, 3)
med = np.median(skin, axis=0)

out = img.copy()
out[blank] = med
# 让边界不那么硬：只在空白区做轻微模糊
blur = ndimage.gaussian_filter(out, sigma=(2.0, 2.0, 0))
out[blank] = blur[blank]

Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, name + "_fill.png"))
with open(os.path.join(out_dir, name + ".mtl"), "w") as f:
    f.write("newmtl FaceTexture\nmap_Kd %s_fill.png\n" % name)
obj_link = os.path.join(out_dir, name + ".obj")
if os.path.lexists(obj_link):
    os.remove(obj_link)
os.symlink(os.path.join(src_dir, name + ".obj"), obj_link)
print("blank %.1f%% median %s" % (100 * blank.mean(), np.round(med, 1)))
