# Object-centric learning with developmental constraints: Phase 1

STEVE (Singh et al., NeurIPS 2022) trained on MOVi-A with 64x64 input: unsupervised,
unconditional (randomly initialised slots), RGB frames only, no optical flow.

Based on the authors' code, `evaluate` branch of
https://github.com/singhgautam/steve (see `LICENSE`).

## Results

| Model | Dataset | Evaluation clips | Training steps | FG-ARI (%) |
|---|---|---|---|---|
| STEVE | MOVi-A | 250 videos from the validation split, 6-frame clips | 13,514 | **51.69** |

One training seed was used, so no standard deviation across seeds is reported.

## Setup

Python 3 and an NVIDIA GPU are required. Trained on Google Colab (Tesla T4) and evaluated on a Colab CPU runtime.

```bash
git clone -b evaluate https://github.com/Malithi2021/devo-ocl-steve
cd devo-ocl-steve
pip install -r requirements.txt
```

## Data

Frames are downloaded at 128x128 and resized to 64x64 by the data loader.

```bash
python download_movi.py --level a --image_size 128 \
    --out_path data/movi_a --max_videos 1000

python download_movi_with_masks.py --level a --image_size 128 --split validation \
    --max_num_objs 11 --out_path eval_data/movi_a --max_videos 250
```

`train.py` splits the 1000 downloaded videos by folder: 70% for training and 15% for
validation (model selection). The remaining 15% is not used. FG-ARI is computed on
the separately downloaded evaluation videos.

## Training

```bash
python train.py --image_size 64 --data_path "data/movi_a/*" --log_path logs \
    --num_workers 2 --epochs 58 --steps 30000 --lr_warmup_steps 4500 \
    --tau_steps 4500 --lr_half_life 37500
```

The schedule was set for 30,000 steps (129 epochs). The Colab GPU usage limit ended
training after 58 completed epochs (13,514 steps). `--epochs 58` reproduces that
stopping point; `--steps 30000` only affects the name of an extra saved model file.

To resume, add `--checkpoint_path logs/<run>/checkpoint.pt.tar`. Each resumed run
writes to a new log folder.

## Evaluation

Use `best_model.pt` (lowest validation loss) from the latest run folder that has one.

```bash
python eval_fgari_video.py --image_size 64 --data_path "eval_data/movi_a/*" \
    --trained_model_paths logs/<run>/best_model.pt \
    --data_num_segs_per_frame 11 --batch_size 10 --num_workers 2
```

The reported score was computed on a CPU. To run without a GPU, disable the two
`.cuda()` calls first, then run `eval_cpu.py` with the same arguments:

```bash
sed 's/model = model\.cuda()/pass/; s/video = video\.cuda()/pass/' \
    eval_fgari_video.py > eval_cpu.py
```

The model evaluated is the one with the lowest validation loss (epoch 58).

## Training configuration

| Setting | Value |
|---|---|
| Image size | 64x64 |
| Training clip length | 3 frames |
| Batch size | 24 |
| Epochs completed / steps per epoch | 58 / 233 |
| Slots / slot size | 15 / 192 |
| Slot attention iterations | 2 |
| Vocabulary size (dVAE) | 4096 |
| Transformer decoder blocks / heads | 8 / 4 |
| Model dimension | 192 |
| Learning rates (dVAE / encoder / decoder) | 3e-4 / 1e-4 / 3e-4 |
| LR warm-up steps | 4500 |
| LR half-life (steps) | 37500 |
| Gumbel temperature | 1.0 to 0.1 over 4500 steps |
| Gradient clipping (max norm, inf) | 0.05 |
| CNN hidden size / MLP hidden size | 64 / 192 |
| Predictor blocks / heads | 1 / 4 |
| Dropout (predictor / decoder) | 0.0 / 0.1 |
| Gumbel-softmax | soft (`--hard` not set) |
| Seed | 0 |

## Changes from the original

Compute time was limited, so:

- Training stopped at 13,514 steps (default: 200,000) because of the GPU usage limit.
- Warm-up and temperature steps (default 30,000) and LR half-life (default 250,000)
  set to 15% of their defaults, matching the planned 30,000 steps.
- Training data limited to the first 1000 videos of the MOVi-A training split.
- Added a `--max_videos` option to both download scripts.
- `--num_workers` set to 2.
- Evaluated one trained model (one seed); the evaluation script's default expects
  three.
- Evaluated on a CPU using a copy of the evaluation script with its two `.cuda()`
  calls disabled.

The model architecture and loss are unchanged. With much shorter training, the score
should not be compared directly with the paper's results.

## Citation

```
@inproceedings{singh2022simple,
  title={Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos},
  author={Gautam Singh and Yi-Fu Wu and Sungjin Ahn},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
