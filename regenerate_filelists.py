import json
import os
import random
from pathlib import Path

random.seed(0)

base_dir = Path('filelists/cifar/cifar/data')
label_names = ['BPH2', 'MS2', 'ZC2']
max_per_class = 80

novel_path = Path('filelists/cifar/novel.json')
backup_path = novel_path.with_suffix('.json.bak')

# backup
if novel_path.exists():
    novel_path.replace(backup_path)
    print(f'Backed up existing novel.json to {backup_path}')

image_names = []
image_labels = []

for idx, lbl in enumerate(label_names):
    cls_dir = base_dir / lbl
    if not cls_dir.exists():
        print(f'Warning: class dir not found: {cls_dir}')
        continue
    imgs = sorted([str(p).replace('\\','/') for p in cls_dir.glob('*.jpg')])
    n = len(imgs)
    if n == 0:
        print(f'Warning: no images for class {lbl}')
        continue
    if n > max_per_class:
        sampled = random.sample(imgs, max_per_class)
    else:
        sampled = imgs
    print(f'Class {lbl}: available={n}, selected={len(sampled)}')
    image_names.extend(sampled)
    image_labels.extend([idx] * len(sampled))

out = {
    'label_names': label_names,
    'image_names': image_names,
    'image_labels': image_labels
}

with open(novel_path, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)

print('Wrote new', novel_path)
