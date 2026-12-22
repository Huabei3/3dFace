import os, sys, time
import numpy as np, cv2, torch
sys.path.insert(0, '/root/autodl-tmp/3dface/DECA')
os.chdir('/root/autodl-tmp/3dface/DECA')
from skimage.transform import SimilarityTransform, warp
from skimage.color import lab2rgb, rgb2lab

T = time.time
t0 = T()
msk = cv2.imread('/root/autodl-tmp/mask/f01i/H3K.JPG', 0).astype(np.float32) / 255.
w64, w32 = msk.astype(np.float64), msk
print('read mask %.2fs  shape=%s' % (T() - t0, msk.shape))

tf = SimilarityTransform(scale=0.4765, translation=(-272.56, -288.99))

t = T(); m1 = warp(w64, tf.inverse, output_shape=(224, 224), order=1); print('skimage warp float64 %.2fs' % (T() - t))
t = T(); m2 = warp(w32, tf.inverse, output_shape=(224, 224), order=1); print('skimage warp float32 %.2fs' % (T() - t))
t = T(); m3 = cv2.warpAffine(w32, tf.params[:2], (224, 224), flags=cv2.INTER_LINEAR); print('cv2 warpAffine float32 %.2fs' % (T() - t))
print('  skimage(f32) vs cv2 : max|diff|=%.4f' % np.abs(m2 - m3).max())

from decalib.deca import DECA
from decalib.datasets import datasets
from decalib.utils.config import cfg

stage = '/root/autodl-tmp/_stage_%s' % 'f01ih3k_33'
td_path = '/root/autodl-tmp/rendered_2max/f01i/f01ih3k_33.jpg'
os.makedirs(stage, exist_ok=True)
for f in os.listdir(stage):
    os.remove(os.path.join(stage, f))
os.symlink(td_path, os.path.join(stage, 'f01ih3k_33.jpg'))

t = T(); td = datasets.TestData(stage, iscrop=True, face_detector='fan'); print('TestData 构造(含FAN加载) %.2fs' % (T() - t))
t = T(); item = td[0]; print('第一次 __getitem__ %.2fs' % (T() - t))
t = T(); item = td[0]; print('第二次 __getitem__ %.2fs' % (T() - t))
images = item['image'][None].cuda()

cfg.model.use_tex = False
cfg.rasterizer_type = 'pytorch3d'
t = T(); deca = DECA(config=cfg, device='cuda'); print('DECA 构造(含434MB权重) %.2fs' % (T() - t))
t = T()
with torch.no_grad():
    cd = deca.encode(images); od, _ = deca.decode(cd)
print('第一次 encode+decode %.2fs' % (T() - t))
t = T()
with torch.no_grad():
    cd = deca.encode(images); od, _ = deca.decode(cd)
print('第二次 encode+decode %.2fs' % (T() - t))

img = np.random.rand(2186, 1640, 3).astype(np.float32)
t = T(); lab = rgb2lab(img); print('rgb2lab 全图 %.2fs' % (T() - t))
n = 200000
t = T()
for _ in range(5):
    r = lab2rgb(lab[:n].reshape(-1, 1, 3)).reshape(-1, 3)
print('lab2rgb 20万像素 x5 -> 单次 %.3fs' % ((T() - t) / 5))
t = T()
for _ in range(5):
    r2 = rgb2lab(r.reshape(-1, 1, 3)).reshape(-1, 3)
print('rgb2lab 20万像素 x5 -> 单次 %.3fs' % ((T() - t) / 5))
