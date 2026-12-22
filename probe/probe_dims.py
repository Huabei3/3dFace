import sys, os
sys.path.insert(0, '/root/autodl-tmp/3dface/DECA')
os.chdir('/root/autodl-tmp/3dface/DECA')
from decalib.utils.config import cfg
from decalib.deca import DECA

c = cfg.model
print('n_shape=%d n_tex=%d n_exp=%d n_pose=%d n_cam=%d n_light=%d'
      % (c.n_shape, c.n_tex, c.n_exp, c.n_pose, c.n_cam, c.n_light))
print('sum = %d' % (c.n_shape + c.n_tex + c.n_exp + c.n_pose + c.n_cam + c.n_light))

cfg.model.use_tex = False   # 本实例缺 FLAME_albedo_from_BFM.npz
d = DECA(config=cfg, device='cuda')
print('E_flame  out_features =', d.E_flame.layers[-1].out_features)
print('E_detail out_features =', d.E_detail.layers[-1].out_features)
print('D_detail in_features  =', d.D_detail.l1[0].in_features)
print('n_param =', d.n_param, ' n_cond =', d.n_cond)
print('num_list =', d.num_list)
print('param_dict =', d.param_dict)
print('uv_size =', d.uv_size, ' image_size =', d.image_size)

import torch
x = torch.zeros(1, d.n_param)
cd = d.decompose_code(x, d.param_dict)
for k, v in cd.items():
    print('  %-6s %s' % (k, tuple(v.shape)))
