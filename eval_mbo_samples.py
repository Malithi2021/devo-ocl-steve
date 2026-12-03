"""mBO and sample segmentation images for a trained STEVE model.

mBO is computed per frame: every ground-truth object mask (background excluded,
empty masks skipped) is matched to the predicted slot mask with the highest IoU, and
all of these best IoUs are averaged. Predicted slot masks are the argmax over slots
of the attention maps, as in the FG-ARI evaluation.
"""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from steve import STEVE
from data import GlobVideoDatasetWithMasks

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=6)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--ep_len', type=int, default=6)
parser.add_argument('--model_path', required=True)
parser.add_argument('--data_path', default='/content/davis64/test/*')
parser.add_argument('--data_num_segs_per_frame', type=int, default=12)
parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--num_samples', type=int, default=8)
parser.add_argument('--sample_path', default='samples.png')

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

torch.manual_seed(args.seed)
dev = torch.device(args.device)

dataset = GlobVideoDatasetWithMasks(root=args.data_path, img_size=args.image_size,
                                    num_segs=args.data_num_segs_per_frame,
                                    ep_len=args.ep_len, img_glob='????????_image.png')
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, drop_last=False)

model = STEVE(args)
model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
model = model.to(dev).eval()

best_ious = []
kept = []  # (video, true_labels, pred_labels) of clips kept for the sample figure
rng = np.random.RandomState(args.seed)
keep_idx = set(rng.choice(len(dataset), min(args.num_samples, len(dataset)), replace=False).tolist())
seen = 0

with torch.no_grad():
    for video, true_masks in loader:
        _, _, attns = model.encode(video.to(dev))                   # B, T, K, 1, H, W
        pred_idx = attns.squeeze(3).argmax(dim=2).cpu()             # B, T, H, W
        K = attns.shape[2]
        pred_masks = torch.nn.functional.one_hot(pred_idx, K).permute(0, 1, 4, 2, 3).bool()  # B,T,K,H,W
        gt = true_masks.squeeze(3)[:, :, 1:] > 0.5                  # B, T, N-1, H, W (no background)

        inter = (gt[:, :, :, None] & pred_masks[:, :, None]).sum(dim=(-1, -2)).float()  # B,T,N-1,K
        union = (gt[:, :, :, None] | pred_masks[:, :, None]).sum(dim=(-1, -2)).float()
        iou = inter / union.clamp(min=1)
        present = gt.sum(dim=(-1, -2)) > 0                           # B, T, N-1
        best_ious += iou.max(dim=-1).values[present].tolist()

        gt_label = (gt.long() * torch.arange(1, gt.shape[2] + 1).view(1, 1, -1, 1, 1)).max(dim=2).values
        for b in range(video.shape[0]):
            if seen + b in keep_idx:
                kept.append((video[b], gt_label[b], pred_idx[b]))
        seen += video.shape[0]

best_ious = np.array(best_ious)
print(f'Test clips: {seen} | ground-truth object masks scored: {len(best_ious)}')
print(f'mBO = {100 * best_ious.mean():.3f}')

# sample figure: for each kept clip, frames t=0 and t=last: image / ground truth / prediction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cmap = plt.get_cmap('tab20')
def colour(lbl):
    rgb = np.zeros(lbl.shape + (3,))
    for v in np.unique(lbl):
        rgb[lbl == v] = (0.1, 0.1, 0.1) if v == 0 else cmap(int(v) % 20)[:3]
    return rgb

n = len(kept)
fig, axes = plt.subplots(3, 2 * n, figsize=(2 * 2 * n, 6))
axes = np.atleast_2d(axes).reshape(3, 2 * n)
for i, (vid, g, p) in enumerate(kept):
    for j, t in enumerate((0, vid.shape[0] - 1)):
        c = 2 * i + j
        axes[0, c].imshow(vid[t].permute(1, 2, 0).numpy())
        axes[1, c].imshow(colour(g[t].numpy()))
        axes[2, c].imshow(colour(p[t].numpy()))
        axes[0, c].set_title(f'clip {i} t={t}', fontsize=8)
for r, name in enumerate(('frame', 'ground truth', 'prediction')):
    axes[r, 0].set_ylabel(name, fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(args.sample_path, dpi=120)
print('saved', args.sample_path)
