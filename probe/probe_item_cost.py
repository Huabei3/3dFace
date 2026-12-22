import sys, time, os
sys.path.insert(0, '/root/autodl-tmp/3dface/DECA')
os.chdir('/root/autodl-tmp/3dface/DECA')
import torch
from decalib.datasets import datasets

STAGE = '/root/autodl-tmp/3dface/deca_stage/f01i'
td = datasets.TestData(STAGE, iscrop=True, face_detector='fan')
print('样本数 =', len(td))

for k in range(3):
    t0 = time.time()
    it = td[0]
    dt = time.time() - t0
    print('第 %d 次取 testdata[0]: %.3f s' % (k + 1, dt))

it = td[0]
print('image        ', tuple(it['image'].shape), it['image'].dtype,
      'min=%.3f max=%.3f' % (it['image'].min(), it['image'].max()))
print('original_image', tuple(it['original_image'].shape), it['original_image'].dtype)
print('tform        ', tuple(it['tform'].shape))
print(it['tform'])
print('imagename    ', it['imagename'])
