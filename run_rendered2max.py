#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量对 rendered_2max 里指定「肤色渲染条件序号」的图跑 DECA
（不修改 DECA 源码，按 subject 调用官方 demos/demo_reconstruct.py）。

注意命名：`_33` 里的 33 是「肤色渲染序号 / skin-tone 条件序号」，不是光照方向。
参数用 --cond 传；--light 作为历史别名保留，等价。

用法（本脚本必须放在 DECA/ 目录内，路径全部由 __file__ 推导）：
  cd /root/autodl-tmp/3dface/DECA

  # 小样验证（2 个 subject）
  /root/autodl-tmp/envs/face38/bin/python run_rendered2max.py --cond 33 --subjects f01i f01r

  # 全量（40 个 subject / 700 张）
  /root/autodl-tmp/envs/face38/bin/python run_rendered2max.py --cond 33

  # 强制重跑
  /root/autodl-tmp/envs/face38/bin/python run_rendered2max.py --cond 33 --overwrite

  # 后台跑
  nohup /root/autodl-tmp/envs/face38/bin/python run_rendered2max.py --cond 33 \
      > /root/autodl-tmp/3dface/_out/deca_2max_stdout.log 2>&1 < /dev/null &
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

# ---- 路径全部由本文件位置推导：本文件放在 {BASE}/DECA/ 下 -------------------
DECA_DIR = os.path.dirname(os.path.abspath(__file__))      # {BASE}/DECA
BASE = os.path.dirname(DECA_DIR)                          # {BASE}
PYTHON = sys.executable                                   # 必须是 face38 环境的 python
SRC = "/root/autodl-tmp/rendered_2max"                    # 输入：40 个 subject 子文件夹
STAGE = os.path.join(BASE, "deca_stage")                  # 软链接暂存区
OUT = os.path.join(BASE, "_out", "deca_2max")             # 批量输出
LOG = os.path.join(BASE, "_out", "deca_2max_run.log")     # 批量日志


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", "--light", dest="cond", default="33",
                    help="肤色渲染条件序号（文件名 _XX 里的 XX，如 33）。"
                         "--light 是历史别名，等价。注意：这不是光照方向。")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="只跑指定子文件夹，缺省=全部 40 个")
    ap.add_argument("--iscrop", default="True", help="True=用 FAN 自动裁脸")
    ap.add_argument("--detector", default="fan")
    ap.add_argument("--rasterizer", default="pytorch3d")
    ap.add_argument("--overwrite", action="store_true", help="强制重跑已完成的 subject")
    args = ap.parse_args()

    if not os.path.isdir(DECA_DIR) or not os.path.isfile(
            os.path.join(DECA_DIR, "demos", "demo_reconstruct.py")):
        log("ERROR: DECA_DIR 不对：%s（请把本脚本放在 DECA/ 目录下运行）" % DECA_DIR)
        return 1
    if not os.path.isdir(SRC):
        log("ERROR: 输入目录不存在：%s" % SRC)
        return 1

    log("DECA_DIR = %s" % DECA_DIR)
    log("PYTHON   = %s" % PYTHON)
    log("cond     = %s   （肤色渲染条件序号）" % args.cond)
    log("OUT      = %s" % OUT)

    subjects = args.subjects or sorted(
        d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d))
    )

    total_ok = total_fail = 0
    for subj in subjects:
        # 只取真实存在的文件，避免悬空软链接把 DECA 弄崩
        files = [f for f in sorted(glob.glob(os.path.join(SRC, subj, "*_%s.jpg" % args.cond)))
                 if os.path.isfile(f)]
        if not files:
            log("SKIP %s：没有 *_%s.jpg" % (subj, args.cond))
            continue

        out_dir = os.path.join(OUT, subj)
        # demo 的输出在二级子目录：{out_dir}/{imagename}/{imagename}_detail.obj
        done = len(glob.glob(os.path.join(out_dir, "*", "*_detail.obj")))
        if os.path.isdir(out_dir) and not args.overwrite and done >= len(files):
            log("SKIP %s：已完成 %d/%d" % (subj, done, len(files)))
            total_ok += 1
            continue

        stage = os.path.join(STAGE, subj)
        if os.path.isdir(stage):
            shutil.rmtree(stage)
        os.makedirs(stage, exist_ok=True)
        for f in files:
            dst = os.path.join(stage, os.path.basename(f))
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(f, dst)

        os.makedirs(out_dir, exist_ok=True)
        cmd = [
            PYTHON, "demos/demo_reconstruct.py",
            "-i", stage,
            "-s", out_dir,
            "--device", "cuda",
            "--iscrop", args.iscrop,
            "--detector", args.detector,
            "--rasterizer_type", args.rasterizer,
            "--render_orig", "False",      # 关键：修掉 vis 右侧黑块
            "--saveObj", "True",
            "--saveVis", "True",
            "--saveMat", "True",
            "--saveKpt", "True",
        ]
        log("RUN %s：%d 张 -> %s" % (subj, len(files), out_dir))
        t0 = time.time()
        r = subprocess.run(cmd, cwd=DECA_DIR)
        n = len(glob.glob(os.path.join(out_dir, "*", "*_detail.obj")))
        log("END %s：rc=%d，用时 %.0fs，累计 mesh %d/%d"
            % (subj, r.returncode, time.time() - t0, n, len(files)))
        if r.returncode == 0 and n >= len(files):
            total_ok += 1
        else:
            total_fail += 1

    log("ALL DONE：成功 %d 个 subject，异常 %d 个" % (total_ok, total_fail))
    return 0


if __name__ == "__main__":
    sys.exit(main())
