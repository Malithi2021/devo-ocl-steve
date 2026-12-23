"""Build a small 64x64 CO3D v2 subset in the MOVi folder layout, without keeping the full dataset.

For each of 10 categories: pick 100 random sequences, the first 80 for training/validation and the
last 20 for testing. Frames and foreground masks are read straight out of the remote zip archives
(HTTP range requests via `remotezip`). Rerunning skips sequences that are already saved.

Output:
  <out_dir>/seq/<category>/<sequence>/   cache of prepared sequences
  <out_dir>/trainval/<nnnnnnnn>/         training sequences first, validation sequences last
  <out_dir>/test/<nnnnnnnn>/
  <out_dir>/split.json
"""
import argparse
import io
import json
import os
import random
import re
import shutil
import tarfile
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

LINKS = 'https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json'
CATEGORIES = {
    'odd': ['apple', 'backpack', 'ball', 'banana', 'baseballbat', 'baseballglove', 'bench',
            'bicycle', 'book', 'bottle'],
    'even': ['bowl', 'broccoli', 'cake', 'car', 'carrot', 'cellphone', 'chair', 'couch', 'cup', 'donut'],
}

p = argparse.ArgumentParser()
p.add_argument('--index_parity', choices=['odd', 'even'], required=True)
p.add_argument('--out_dir', required=True)
p.add_argument('--backup_dir', help='keep one tar per finished category here (e.g. on Google Drive)')
p.add_argument('--categories', nargs='+', help='override the category list (for testing)')
p.add_argument('--links', default=LINKS, help='path or URL of links.json')
p.add_argument('--per_category', type=int, default=100)
p.add_argument('--train_per_category', type=int, default=80)
p.add_argument('--val_per_category', type=int, default=8, help='taken out of the training sequences')
p.add_argument('--num_frames', type=int, default=24)
p.add_argument('--stride', type=int, default=4)
p.add_argument('--size', type=int, default=64)
p.add_argument('--workers', type=int, default=16)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()

from remotezip import RemoteZip

if a.links.startswith('http'):
    links = json.load(urllib.request.urlopen(a.links))['full']
else:
    links = json.load(open(a.links))['full']

local = threading.local()


def read(url, name):
    """One RemoteZip handle per thread and archive (handles are not thread-safe)."""
    if not hasattr(local, 'zips'):
        local.zips = {}
    for attempt in range(4):
        try:
            if url not in local.zips:
                local.zips[url] = RemoteZip(url)
            return local.zips[url].read(name)
        except Exception:
            local.zips.pop(url, None)
            if attempt == 3:
                raise


def index_category(cat):
    """{sequence: [(url, image_name, mask_name), ...]} across all archives of one category."""
    pattern = re.compile(r'(?:^|/)%s/([^/]+)/(images|masks)/([^/]+?)\.(?:jpg|png)$' % re.escape(cat))
    images, masks = {}, {}
    for url in links[cat]:
        print('  reading file list of', url.rsplit('/', 1)[-1], flush=True)
        with RemoteZip(url) as z:
            names = z.namelist()
        for name in names:
            m = pattern.search(name)
            if m:
                seq, kind, stem = m.groups()
                (images if kind == 'images' else masks)[(seq, stem)] = (url, name)
    frames = {}
    for key in sorted(images):
        if key in masks:
            frames.setdefault(key[0], []).append((images[key], masks[key]))
    return frames


def save_sequence(frames, out):
    tmp = out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    step = max(1, min(a.stride, len(frames) // a.num_frames))
    for t, ((iu, iname), (mu, mname)) in enumerate(frames[::step][:a.num_frames]):
        S = (a.size, a.size)
        Image.open(io.BytesIO(read(iu, iname))).convert('RGB').resize(S).save(f'{tmp}/{t:08}_image.png')
        fg = Image.open(io.BytesIO(read(mu, mname))).convert('L').resize(S, Image.BILINEAR)
        fg = fg.point(lambda v: 255 if v > 127 else 0)
        fg.save(f'{tmp}/{t:08}_mask_01.png')
        fg.point(lambda v: 255 - v).save(f'{tmp}/{t:08}_mask_00.png')
    os.replace(tmp, out)


cats = a.categories or CATEGORIES[a.index_parity]
selected = {}
for cat in cats:
    root = os.path.join(a.out_dir, 'seq', cat)
    os.makedirs(root, exist_ok=True)
    chosen_file = os.path.join(root, 'chosen.json')
    backup = os.path.join(a.backup_dir, cat + '.tar') if a.backup_dir else None
    if backup and os.path.exists(backup) and not os.path.exists(chosen_file):
        with tarfile.open(backup) as tar:
            tar.extractall(os.path.join(a.out_dir, 'seq'), filter='data')
    if os.path.exists(chosen_file):
        chosen = json.load(open(chosen_file))
        if all(os.path.isdir(os.path.join(root, s)) for s in chosen):
            selected[cat] = chosen
            print(cat, 'already done')
            continue
    print(cat, flush=True)
    frames = index_category(cat)
    eligible = sorted(s for s, f in frames.items() if len(f) >= a.num_frames)
    assert len(eligible) >= a.per_category, f'{cat}: only {len(eligible)} usable sequences'
    chosen = random.Random(f'{a.seed}-{cat}').sample(eligible, a.per_category)
    json.dump(chosen, open(chosen_file, 'w'))
    todo = [s for s in chosen if not os.path.isdir(os.path.join(root, s))]
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = pool.map(lambda s: save_sequence(frames[s], os.path.join(root, s)), todo)
        for i, _ in enumerate(jobs, 1):
            if i % 10 == 0 or i == len(todo):
                print(f'  {cat}: {i}/{len(todo)}', flush=True)
    selected[cat] = chosen
    if backup:
        os.makedirs(a.backup_dir, exist_ok=True)
        with tarfile.open(backup + '.tmp', 'w') as tar:
            tar.add(root, arcname=cat)
        os.replace(backup + '.tmp', backup)

n_fit = a.train_per_category - a.val_per_category
parts = {'train': [], 'val': [], 'test': []}
for cat in cats:
    chosen = selected[cat]
    parts['train'] += [(cat, s) for s in chosen[:n_fit]]
    parts['val'] += [(cat, s) for s in chosen[n_fit:a.train_per_category]]
    parts['test'] += [(cat, s) for s in chosen[a.train_per_category:]]
random.Random(a.seed).shuffle(parts['train'])

for folder, items in (('trainval', parts['train'] + parts['val']), ('test', parts['test'])):
    dest = os.path.join(a.out_dir, folder)
    shutil.rmtree(dest, ignore_errors=True)
    for i, (cat, seq) in enumerate(items):
        shutil.copytree(os.path.join(a.out_dir, 'seq', cat, seq), os.path.join(dest, f'{i:08}'))
json.dump(parts, open(os.path.join(a.out_dir, 'split.json'), 'w'), indent=1)
train_frac = len(parts['train']) / (len(parts['train']) + len(parts['val']))
print({k: len(v) for k, v in parts.items()}, f'-> train.py --train_frac {train_frac} --val_end 1.0')
