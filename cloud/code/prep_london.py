#!/usr/bin/env python3
"""prep_london.py — London Set 平铺目录 -> 五个模型通用的场景目录

输入: /root/autodl-tmp/3dface/data/london/neutral_*/{sid}_{suffix}.jpg
输出: /root/autodl-tmp/3dface/data/london/scenes/{sid}_{set}/images/{view}.jpg
     /root/autodl-tmp/3dface/data/london/scenes/manifest.csv

只用标准库，任何 python3 都能跑；建议用 vggt 环境解释器。
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path('/root/autodl-tmp/3dface/data/london')
OUT = ROOT / 'scenes'

# 后缀 -> 语义视角名（顺序即左侧 profile -> 正面 -> 右侧 profile）
SUFFIX_TO_VIEW = {
    '01': 'left_profile',
    '02': 'left_3quarter',
    '03': 'front',
    '04': 'right_3quarter',
    '05': 'right_profile',
}
VIEW_DIR = {v: 'neutral_' + v for v in SUFFIX_TO_VIEW.values()}

# 输入子集定义
SETS = {
    '3view': ['02', '03', '04'],              # 主实验
    '5view': ['01', '02', '03', '04', '05'],  # 压力测试（含 +-90 度 profile）
}


def jpeg_size(path):
    """不依赖 Pillow 读取 JPEG 宽高，返回 (w, h) 或 None。"""
    data = Path(path).read_bytes()
    if data[:2] != b'\xff\xd8':
        return None
    i, n = 2, len(data)
    sof = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
           0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = int.from_bytes(data[i + 2:i + 4], 'big')
        if marker in sof:
            h = int.from_bytes(data[i + 5:i + 7], 'big')
            w = int.from_bytes(data[i + 7:i + 9], 'big')
            return w, h
        i += 2 + seg_len
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', default='', help='逗号分隔身份号，如 001,002；留空=全部 102 个')
    ap.add_argument('--sets', default='3view,5view', help='要生成哪些子集')
    args = ap.parse_args()

    wanted_sets = [s.strip() for s in args.sets.split(',') if s.strip()]
    for s in wanted_sets:
        if s not in SETS:
            sys.exit('未知子集 %s，可选：%s' % (s, list(SETS)))

    # 身份列表来自正面目录，作为基准
    front = ROOT / VIEW_DIR['front']
    all_ids = sorted(p.name[:3] for p in front.glob('*.jpg'))
    ids = all_ids
    if args.ids:
        ids = [s.strip().zfill(3) for s in args.ids.split(',') if s.strip()]
        unknown = [i for i in ids if i not in all_ids]
        if unknown:
            sys.exit('这些身份在正面目录里不存在：%s' % unknown)

    OUT.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []

    for sid in ids:
        for setname in wanted_sets:
            dst = OUT / ('%s_%s' % (sid, setname)) / 'images'
            dst.mkdir(parents=True, exist_ok=True)
            for suf in SETS[setname]:
                view = SUFFIX_TO_VIEW[suf]
                src = ROOT / VIEW_DIR[view] / ('%s_%s.jpg' % (sid, suf))
                if not src.exists():
                    missing.append(str(src))
                    continue
                out = dst / (view + '.jpg')
                shutil.copy2(src, out)
                wh = jpeg_size(out)
                rows.append({
                    'identity': sid, 'set': setname, 'view': view,
                    'suffix': suf, 'width': wh[0] if wh else '',
                    'height': wh[1] if wh else '', 'path': str(out),
                })

    if not rows:
        sys.exit('没有任何图片被复制，检查路径')

    mf = OUT / 'manifest.csv'
    with open(mf, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 报告 ----
    print('身份数: %d   子集: %s' % (len(ids), wanted_sets))
    print('-' * 62)
    for setname in wanted_sets:
        sub = [r for r in rows if r['set'] == setname]
        dirs = len({r['identity'] for r in sub})
        whs = {(r['width'], r['height']) for r in sub}
        print('%-6s 场景目录 %3d 个  图片 %4d 张  尺寸集合 %s'
              % (setname, dirs, len(sub), sorted(whs)))
    print('-' * 62)
    print('manifest: %s  (%d 行)' % (mf, len(rows)))
    for r in rows[:3]:
        print('  样例: %s  %sx%s' % (r['path'], r['width'], r['height']))
    if missing:
        print('缺失 %d 个文件:' % len(missing))
        for m in missing[:10]:
            print('  ' + m)
        sys.exit(1)
    print('校验通过：无缺失文件')


if __name__ == '__main__':
    main()
