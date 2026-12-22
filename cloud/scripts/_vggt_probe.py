import glob
import numpy as np
import os

root = "/root/autodl-tmp/3dface/logs/vggt_london/3view"
npzs = sorted(glob.glob(root + "/npz/*.npz"))
print("npz 数量:", len(npzs))
print("前几个:", [os.path.basename(p) for p in npzs[:5]])
d = np.load(npzs[0], allow_pickle=True)
print("keys:", list(d.keys()))
for k in d.keys():
    v = d[k]
    try:
        print(" ", k, v.shape, v.dtype)
    except Exception:
        print(" ", k, type(v))
print("=== 输入图 ===")
dirs = sorted(glob.glob(root + "/inputs/*"))
print("inputs 目录数:", len(dirs), os.path.basename(dirs[0]) if dirs else None)
imgs = sorted(glob.glob(dirs[0] + "/images/*")) if dirs else []
print([os.path.basename(i) for i in imgs])
from PIL import Image
for i in imgs[:4]:
    print(os.path.basename(i), Image.open(i).size)
print("=== summary.csv 前 3 行 ===")
with open(root + "/summary.csv") as f:
    for i, line in zip(range(3), f):
        print(line.strip())
