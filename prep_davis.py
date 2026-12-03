import argparse, json, os, random
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--davis_root', required=True)
p.add_argument('--out_dir', required=True)
p.add_argument('--size', type=int, default=64)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--test_frac', type=float, default=0.2)
p.add_argument('--max_num_objs', type=int, default=12)  # mask_00 = background
a = p.parse_args()

img_root = os.path.join(a.davis_root, 'JPEGImages', '480p')
ann_root = os.path.join(a.davis_root, 'Annotations_unsupervised', '480p')
videos = sorted(os.listdir(img_root))
random.Random(a.seed).shuffle(videos)
n_test = round(len(videos) * a.test_frac)
split = {'test': sorted(videos[:n_test]), 'trainval': sorted(videos[n_test:])}
os.makedirs(a.out_dir, exist_ok=True)
json.dump(split, open(os.path.join(a.out_dir, 'split.json'), 'w'), indent=1)

S, top = (a.size, a.size), 0
for name, vids in split.items():
    for i, v in enumerate(vids):
        out = os.path.join(a.out_dir, name, f'{i:08}')
        os.makedirs(out, exist_ok=True)
        frames = sorted(f for f in os.listdir(os.path.join(img_root, v)) if f.endswith('.jpg'))
        for t, f in enumerate(frames):
            Image.open(os.path.join(img_root, v, f)).convert('RGB').resize(S).save(f'{out}/{t:08}_image.png')
            ann = np.array(Image.open(os.path.join(ann_root, v, f[:-4] + '.png')).resize(S, Image.NEAREST))
            ann[ann == 255] = 0  # DAVIS void pixels (255) are treated as background
            top = max(top, int(ann.max()))
            for n in range(a.max_num_objs):
                Image.fromarray(((ann == n) * 255).astype(np.uint8)).save(f'{out}/{t:08}_mask_{n:02}.png')
print({k: len(v) for k, v in split.items()}, 'highest object id:', top)
if top >= a.max_num_objs: print('WARNING: raise --max_num_objs, objects were dropped')
