# Object-centric learning with developmental constraints: Phases 1 and 2

STEVE (Singh et al., NeurIPS 2022) with 64x64 input: unsupervised, unconditional
(randomly initialised slots), RGB frames only, no optical flow.

- Phase 1: trained and tested on MOVi-A (this section and the sections below).
- Phase 2: trained and tested on DAVIS 2017 (see "Phase 2: DAVIS 2017" near the end).

Based on the authors' code, `evaluate` branch of
https://github.com/singhgautam/steve (see `LICENSE`).

## Results

| Model | Dataset | Evaluation clips | Training steps | FG-ARI (%) | mBO (%) |
|---|---|---|---|---|---|
| STEVE | MOVi-A | 250 videos from the validation split, 6-frame clips | 13,514 | **51.69** | not computed |
| STEVE | DAVIS 2017 | 18 held-out videos, 6-frame clips | 3,828 (best epoch) | **7.19** | **23.69** |

One training seed was used per dataset, so no standard deviation across seeds is reported.
The two datasets are very different, so the scores are not directly comparable.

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

## Phase 2: DAVIS 2017

STEVE trained from scratch on DAVIS 2017 (unsupervised, 480p) at 64x64.

### Data and split

Frames and object masks come from the DAVIS 2017 unsupervised trainval 480p package
(`Annotations_unsupervised`, `JPEGImages`). `prep_davis.py` splits the videos at random
with seed 0: 80% for training and validation (72 videos) and 20% for testing (18
videos). The video names are written to `split.json`. It then resizes frames and masks
to 64x64 and writes them in the same layout as the MOVi data, so the existing training
and evaluation code is reused. Mask 00 of each frame is the background and masks
01 to 11 are the annotated objects (at most 8 objects occur). The void label 255,
which occurs only in 13 frames of the `tennis` video (about 3,700 pixels), is treated
as background.

```bash
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip
unzip DAVIS-2017-Unsupervised-trainval-480p.zip      # creates DAVIS/
python prep_davis.py --davis_root DAVIS --out_dir davis64
```

`train.py` now takes `--train_frac` and `--val_end` (defaults 0.7 and 0.85, which keep
the earlier behaviour). For DAVIS, `--train_frac 0.85 --val_end 1.0` uses the 72
trainval videos as 61 for training and 11 for validation, so the test videos are
never used for training or model selection.

### Training

```bash
python train.py --image_size 64 --data_path "davis64/trainval/*" \
    --train_frac 0.85 --val_end 1.0 --log_path davis_logs --num_workers 2 \
    --epochs 345 --steps 20000 --lr_warmup_steps 3000 \
    --tau_steps 3000 --lr_half_life 25000
```

There are 58 steps per epoch. The schedule was planned for 20,000 steps (345 epochs).
Validation loss was lowest at epoch 66 (3,828 steps) and then rose while the training
loss kept falling, so the model overfits the small training set. Training was stopped
at about epoch 200, and `best_model.pt` (epoch 66, lowest validation loss) was used for
all test results. All other settings are the same as in the training configuration
table above.

### Evaluation

```bash
python eval_fgari_video.py --image_size 64 --data_path "davis64/test/*" \
    --trained_model_paths davis_logs/<run>/best_model.pt \
    --data_num_segs_per_frame 12 --batch_size 6

python eval_mbo_samples.py --model_path davis_logs/<run>/best_model.pt \
    --data_path "davis64/test/*" --num_samples 8 --sample_path results/davis_samples.png
```

Both ran on a CPU (see the `sed` workaround in the Phase 1 evaluation section; the
second script has a `--device` option).

- **FG-ARI = 7.19.** Computed over 32 full batches of 6 clips (192 of the 194 test
  clips; the last incomplete batch is dropped by the existing script).
- **mBO = 23.69.** `eval_mbo_samples.py` matches each ground-truth object mask (background
  excluded) in each frame to the predicted slot mask with the highest IoU and averages
  these values over all 2,189 object masks in the 194 test clips. Predicted masks are the
  argmax of the slot attention maps, as for FG-ARI.

### Sample segmentations

`results/davis_samples.png` shows 8 test clips, at the first and last frame of each
clip: the frame, the ground-truth objects and the predicted slots.

![DAVIS samples](results/davis_samples.png)

### Discussion

The scores are low and the samples show why. The model splits each frame into roughly
ten regions by colour and position (sky, ground, crowd) and mostly does not isolate
the annotated objects. A few slots overlap an object, for example the person on the
beach, which accounts for the non-zero mBO. The regions are fairly stable between the
first and last frame of a clip. This is expected for a model trained from scratch
on 61 real videos at 64x64, and it overfits quickly. FG-ARI is also near zero for any
frame with a single ground-truth object, however good the segmentation, and many DAVIS
videos have only one object, so mBO is the more informative number here.

### Changes from the original for Phase 2

- Training data: 61 DAVIS videos (11 for validation); the original STEVE uses much
  larger datasets.
- Learning-rate warm-up and temperature schedules were set to 3,000 steps and the
  half-life to 25,000 for the planned 20,000 steps; training stopped early as described.
- Evaluation on a CPU, one seed, one trained model.

## Citation

```
@inproceedings{singh2022simple,
  title={Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos},
  author={Gautam Singh and Yi-Fu Wu and Sungjin Ahn},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
