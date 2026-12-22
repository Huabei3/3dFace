"""并发占显存测试：每个进程占 2GB 显存并 sleep，用来验证实例能同时跑几个 GPU 脚本"""
import sys
import time

import torch

gb = int(sys.argv[1]) if len(sys.argv) > 1 else 2
secs = int(sys.argv[2]) if len(sys.argv) > 2 else 60
x = torch.zeros(gb * 128 * 1024 * 1024, device='cuda')
print('pid=%d allocated %dGB vram ok, sleeping %ds' % (__import__('os').getpid(), gb, secs), flush=True)
time.sleep(secs)
print('pid=%d done' % __import__('os').getpid(), flush=True)
