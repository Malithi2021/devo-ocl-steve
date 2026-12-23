"""Test-set evaluation of a trained STEVE model: FG-ARI, all-pixel ARI, mBO and sample images.

FG-ARI: ARI over ground-truth foreground pixels of each 6-frame clip (ari.py), averaged over
        clips. Clips with no foreground pixel are left out.
ARI:    the same over all pixels, with the background as one more ground-truth segment.
mBO:    per frame, each non-empty ground-truth object mask is matched to the predicted slot
        mask with the highest IoU; the best IoUs are averaged over all masks.
--grid_baseline replaces the model's prediction with a fixed 3x5 grid (no model needed).
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from steve import STEVE
from data import GlobVideoDatasetWithMasks
from ari import evaluate_ari

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=6)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--ep_len', type=int, default=6)
parser.add_argument('--model_path')
parser.add_argument('--data_path', required=True)
parser.add_argument('--data_num_segs_per_frame', type=int, required=True)
parser.add_argument('--sigma', type=float, default=0.0)
parser.add_argument('--saturation', type=float, default=1.0)
parser.add_argument('--grid_baseline', action='store_true')
parser.add_argument('--num_samples', type=int, default=8)
parser.add_argument('--out_dir', default='results')
parser.add_argument('--name', required=True, help='label for this run, e.g. davis_blur')

parser.add_argument('--num_iterations', type=int, default=2)
parser.add_argument('--num_slots', type=int, default=15)
parser.add_argument('--cnn_hidden_size', type=int, default=64)
parser.add_argument('--slot_size', type=int, default=192)
parser.add_argument('--mlp_hidden_size', type=int, default=192)
parser.add_argument('--num_predictor_blocks', type=int, default=1)
parser.add_argument('--num_predictor_heads', type=int, default=4)
parser.add_argument('--predictor_dropout', type=int, default=0.0)
parser.add_argument('--vocab_size', type=int, default=4096)
parser.add_argument('--num_decoder_blocks', type=int, default=8)
parser.add_argument('--num_decoder_heads', type=int, default=4)
parser.add_argument('--d_model', type=int, default=192)
parser.add_argument('--dropout', type=int, default=0.1)
args = parser.parse_args()
if not args.grid_baseline and not args.model_path:
    parser.error('--model_path is required unless --grid_baseline is given')

torch.manual_seed(args.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = GlobVideoDatasetWithMasks(root=args.data_path, img_size=args.image_size,
                                    num_segs=args.data_num_segs_per_frame, ep_len=args.ep_len,
                                    img_glob='????????_image.png',
                                    sigma=args.sigma, saturation=args.saturation)
assert len(dataset) > 0, f'no clips found at {args.data_path}'
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

if not args.grid_baseline:
    model = STEVE(args)
    model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
    model = model.to(dev).eval()

rng = np.random.RandomState(args.seed)
keep = set(rng.choice(len(dataset), min(args.num_samples, len(dataset)), replace=False).tolist())
fgaris, aris, best_ious, kept, seen, empty = [], [], [], [], 0, 0

with torch.no_grad():
    for video, true_masks in loader:
        B, T, _, H, W = video.shape
        if args.grid_baseline:
            rows = torch.arange(H) * 3 // H
            cols = torch.arange(W) * 5 // W
            pred_idx = (rows[:, None] * 5 + cols[None, :]).expand(B, T, H, W)
            K = 15
        else:
            _, _, attns = model.encode(video.to(dev))              # B, T, K, 1, H, W
            pred_idx = attns.squeeze(3).argmax(dim=2).cpu()        # B, T, H, W
            K = attns.shape[2]
        pred = torch.nn.functional.one_hot(pred_idx, K).permute(0, 1, 4, 2, 3)  # B, T, K, H, W
        gt_all = true_masks.squeeze(3) > 0.5                       # B, T, N, H, W (0 = background)
        gt = gt_all[:, :, 1:]

        inter = (gt[:, :, :, None] & pred[:, :, None].bool()).sum(dim=(-1, -2)).float()
        union = (gt[:, :, :, None] | pred[:, :, None].bool()).sum(dim=(-1, -2)).float()
        present = gt.sum(dim=(-1, -2)) > 0
        best_ious += (inter / union.clamp(min=1)).max(dim=-1).values[present].tolist()

        for b in range(B):
            p = pred[b:b + 1].permute(0, 2, 1, 3, 4).flatten(start_dim=2).float()
            fg = gt[b:b + 1].permute(0, 2, 1, 3, 4).flatten(start_dim=2)
            full = gt_all[b:b + 1].permute(0, 2, 1, 3, 4).flatten(start_dim=2)
            if fg.any():
                fgaris.append(evaluate_ari(fg, p))
            else:
                empty += 1
            aris.append(evaluate_ari(full, p))
            if seen + b in keep:
                label = (gt[b].long() * torch.arange(1, gt.shape[2] + 1).view(1, -1, 1, 1)).max(dim=1).values
                kept.append((video[b], label, pred_idx[b]))
        seen += B

result = {
    'name': args.name, 'model': 'grid' if args.grid_baseline else args.model_path,
    'sigma': args.sigma, 'saturation': args.saturation,
    'FG-ARI': round(100 * float(np.mean(fgaris)), 2),
    'ARI_all_pixels': round(100 * float(np.mean(aris)), 2),
    'mBO': round(100 * float(np.mean(best_ious)), 2),
    'clips': seen, 'clips_without_foreground': empty, 'object_masks': len(best_ious),
}
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, args.name + '.json'), 'w') as fh:
    json.dump(result, fh, indent=1)
print(json.dumps(result, indent=1))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cmap = plt.get_cmap('tab20')


def colour(lbl, background=None):
    rgb = np.zeros(lbl.shape + (3,))
    for v in np.unique(lbl):
        rgb[lbl == v] = (0.1, 0.1, 0.1) if v == background else cmap(int(v) % 20)[:3]
    return rgb


n = len(kept)
if n:
    fig, axes = plt.subplots(3, 2 * n, figsize=(4 * n, 6), squeeze=False)
    for i, (vid, g, p) in enumerate(kept):
        for j, t in enumerate((0, vid.shape[0] - 1)):
            c = 2 * i + j
            axes[0, c].imshow(vid[t].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[1, c].imshow(colour(g[t].numpy(), background=0))
            axes[2, c].imshow(colour(p[t].numpy()))
            axes[0, c].set_title(f'clip {i} t={t}', fontsize=8)
    for r, label in enumerate(('input', 'ground truth', 'prediction')):
        axes[r, 0].set_ylabel(label, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, args.name + '_samples.png'), dpi=120)
