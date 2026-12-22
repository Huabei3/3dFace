#!/bin/bash
R=/root/autodl-tmp/3dface
A=$R/algorithm
L=$R/logs
E=$R/envs/flare
out=$L/flare_london/3view/001
mkdir -p $out
cd $A/FLARE
export CUDA_HOME=$E PATH=$E/bin:$PATH
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29517
export TMPDIR=/root/autodl-tmp/tmp PYTHONUNBUFFERED=1
timeout 600 $E/bin/python -u run_pose_pointcloud.py \
  --test_dataset "1 @ CustomDataset(split='train', ROOT='$R/data/london/scenes/001_3view/images', resolution=(512,384), seed=1, num_views=3, gt_num_image=0, aug_portrait_or_landscape=False, sequential_input=False)" \
  --model "AsymmetricMASt3R(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', img_size=(512, 512), head_type='catmlp+dpt', output_mode='pts3d+desc24', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, two_confs=True, desc_conf_mode=('exp', 0, inf))" \
  --pretrained "$A/FLARE/checkpoints/geometry_pose.pth" \
  --test_criterion "MeshOutput(sam=False)" \
  --output_dir "$out/" --amp 1 --seed 1 --num_workers 0 >> $L/flare_3view.log 2>&1
echo "flare001 rc=$?"
if [ -d output/mesh/front.jpg ]; then cp -f output/mesh/front.jpg/* $out/ 2>/dev/null; rm -rf output/mesh/front.jpg; fi
echo "files: $(ls $out)"
echo DONE001
