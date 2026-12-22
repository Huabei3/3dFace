#!/bin/bash
export CUDA_HOME=/root/autodl-tmp/3dface/envs/flare
export PATH=/root/autodl-tmp/3dface/envs/flare/bin:$PATH
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29517
export TMPDIR=/root/autodl-tmp/tmp
export PYTHONUNBUFFERED=1
cd /root/autodl-tmp/3dface/algorithm/FLARE
/root/autodl-tmp/3dface/envs/flare/bin/python -u run_pose_pointcloud.py \
  --test_dataset "1 @ CustomDataset(split='train', ROOT='/root/autodl-tmp/3dface/data/test3', resolution=(512,384), seed=1, num_views=3, gt_num_image=0, aug_portrait_or_landscape=False, sequential_input=False)" \
  --model "AsymmetricMASt3R(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', img_size=(512, 512), head_type='catmlp+dpt', output_mode='pts3d+desc24', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, two_confs=True, desc_conf_mode=('exp', 0, inf))" \
  --pretrained "/root/autodl-tmp/3dface/algorithm/FLARE/checkpoints/geometry_pose.pth" \
  --test_criterion "MeshOutput(sam=False)" \
  --output_dir "/root/autodl-tmp/3dface/logs/flare_out/" --amp 1 --seed 1 --num_workers 0
echo "EXIT=$?"
