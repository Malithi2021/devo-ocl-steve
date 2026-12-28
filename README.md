# Object-centric learning with developmental constraints: Phases 1, 2 and 3

STEVE (Singh et al., NeurIPS 2022) at 64x64, trained without supervision on MOVi-A
(Phase 1), DAVIS 2017 (Phase 2), and DAVIS 2017 and CO3D with developmental visual
diets of blur and reduced colour (Phase 3). It uses randomly initialised slots, RGB
frames only and no optical flow. The code is based on the authors' `evaluate` branch of
https://github.com/singhgautam/steve (see `LICENSE`).

## Results

| Model | Dataset | Evaluation clips | Training steps | FG-ARI (%) | mBO (%) |
|---|---|---|---|---|---|
| STEVE | MOVi-A | 250 videos from the validation split, 6-frame clips | 13,514 | **51.69** | not computed |
| STEVE | DAVIS 2017 | 18 held-out videos, 6-frame clips | 3,828 (best epoch) | **7.19** | **23.69** |

One training seed was used per dataset, so no standard deviation across seeds is reported.
The two datasets are very different, so the scores are not directly comparable.
Phase 3 results use a different evaluation script and are listed in the Phase 3 section.

## Setup

Python 3 and an NVIDIA GPU are required. All phases were trained on
Google Colab (Tesla T4). Phases 1 and 2 were evaluated on a Colab CPU runtime and Phase 3 on the T4.

```bash
git clone -b phase3 https://github.com/Malithi2021/devo-ocl-steve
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

Download the DAVIS 2017 unsupervised trainval 480p package
(`Annotations_unsupervised`, `JPEGImages`) and run `prep_davis.py`. It splits the
videos at random with seed 0: 80% for training and validation (72 videos) and 20% for
testing (18 videos), and writes the names to `split.json`. It saves frames and masks
at 64x64 in the MOVi layout. Mask 00 is the background and masks 01 to 11 are the
objects. The void label 255 is treated as background.

```bash
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip
unzip DAVIS-2017-Unsupervised-trainval-480p.zip      # creates DAVIS/
python prep_davis.py --davis_root DAVIS --out_dir davis64
```

`train.py` has `--train_frac` and `--val_end` (defaults 0.7 and 0.85, the original
split). For DAVIS, `--train_frac 0.85 --val_end 1.0` splits the 72 trainval videos
into 61 for training and 11 for validation. The test videos are not used for training
or model selection.

### Training

```bash
python train.py --image_size 64 --data_path "davis64/trainval/*" \
    --train_frac 0.85 --val_end 1.0 --log_path davis_logs --num_workers 2 \
    --epochs 345 --steps 20000 --lr_warmup_steps 3000 \
    --tau_steps 3000 --lr_half_life 25000
```

There are 58 steps per epoch. The schedule was planned for 20,000 steps (345 epochs).
Validation loss was lowest at epoch 66 (3,828 steps) and then rose while training loss
kept falling. Training was stopped at about epoch 200. All test results use
`best_model.pt` (epoch 66, lowest validation loss). Other settings match the training
configuration table above.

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
- **mBO = 23.69.** Each ground-truth object mask (background excluded) is matched to
  the predicted slot mask with the highest IoU. The IoUs are averaged over all 2,189
  object masks in the 194 test clips. Predicted masks are the argmax of the slot
  attention maps, as for FG-ARI.

### Sample segmentations

`results/davis_samples.png` shows 8 test clips, at the first and last frame of each
clip: the frame, the ground-truth objects and the predicted slots.

![DAVIS samples](results/davis_samples.png)

### Discussion

The model mostly splits frames into regions by colour and position (sky, ground,
crowd) instead of isolating the annotated objects. It overfits the small training set.
FG-ARI is near zero for frames with a single ground-truth object, and many DAVIS videos
have only one, so mBO is the more informative score here.

### Changes from the original for Phase 2

Training used 61 DAVIS videos (11 more for validation), far fewer than the original
STEVE datasets. Warm-up and temperature schedules were set to 3,000 steps and the
half-life to 25,000 for the planned 20,000 steps, and training stopped early as
described. Evaluation used a CPU, one seed and one trained model.

## Phase 3: CO3D and developmental visual diets

STEVE is trained on DAVIS 2017 and on a CO3D subset with blurred and desaturated input,
then finetuned back to sharp colour. All runs use the Colab notebook
`notebooks/phase3_colab.ipynb`. The commands below show what it runs.

| Task | Runs |
|---|---|
| 2.b CO3D baseline | `co3d_base` |
| 3.a Blur | `davis_blur`, `co3d_blur` |
| 3.b Blur and greyscale | `davis_blur_grey`, `co3d_blur_grey` |
| 3.c Finetuning from 3.a | `davis_finetune_blur`, `co3d_finetune_blur` |
| 3.c Finetuning from 3.b (extra) | `davis_finetune_blur_grey`, `co3d_finetune_blur_grey` |

### CO3D subset

`prep_co3d.py` builds a 64x64 CO3D v2 subset in the MOVi layout. It reads frames and
foreground masks straight out of the remote zip archives (`remotezip`), so the full
dataset is never downloaded. The 10 categories depend on the parity of the index
number. The results below use `even`:

| `--index_parity` | Categories |
|---|---|
| `odd` | apple, backpack, ball, banana, baseballbat, baseballglove, bench, bicycle, book, bottle |
| `even` | bowl, broccoli, cake, car, carrot, cellphone, chair, couch, cup, donut |

For each category it picks 100 random sequences with seed 0 (only sequences with at
least 24 frames). The first 80 go to `trainval` (72 for training, 8 for validation) and
the last 20 to `test`, which gives 800 trainval and 200 test sequences. Each sequence
keeps 24 frames, taken every 4th frame (closer together if the sequence is short).
Each frame has two masks: mask 00 is the background and mask 01 the foreground object.
Rerunning skips sequences that are already saved, and `--backup_dir` keeps one tar per
finished category.

```bash
python prep_co3d.py --index_parity even --out_dir co3d64
```

The training sequences come first in `trainval`, so `--train_frac 0.9 --val_end 1.0`
uses 720 for training and 80 for validation. The sequences used are listed in
`results/co3d_split.json`.

### Visual diets

`diet.py` applies the diet to each frame after it is resized to 64x64: a Gaussian blur
(kernel size 2 x ceil(3 sigma) + 1) and then a saturation change (1 = full colour,
0 = greyscale). The training and validation clips get the same diet.

| Diet | `--sigma` | `--saturation` |
|---|---|---|
| `base` | 0.0 | 1.0 |
| `blur` | 1.14 | 1.0 |
| `blur_grey` | 1.14 | 0.0 |

All runs use the Phase 2 settings: `--image_size 64 --num_workers 2 --val_end 1.0
--steps 20000 --lr_warmup_steps 3000 --tau_steps 3000 --lr_half_life 25000`.

| Dataset | Data | `--train_frac` | Epochs | Masks per frame |
|---|---|---|---|---|
| DAVIS | `davis64` from `prep_davis.py` | 0.85 | 120 | 12 |
| CO3D | `co3d64` from `prep_co3d.py` | 0.9 | 30 | 2 |

That is 6,960 steps on DAVIS (58 per epoch) and 7,200 on CO3D (240 per epoch). The
number of epochs was limited by the free Colab GPU quota.

```bash
python train.py --image_size 64 --num_workers 2 --data_path "co3d64/trainval/*" \
    --train_frac 0.9 --val_end 1.0 --epochs 30 --steps 20000 --lr_warmup_steps 3000 \
    --tau_steps 3000 --lr_half_life 25000 --sigma 1.14 --saturation 0.0 \
    --run_dir runs/co3d_blur_grey
```

With `--run_dir`, rerunning the same command resumes from `checkpoint.pt.tar` in that
folder. At the end, `train.py` also saves `final_model.pt`. The DAVIS
baseline (`davis_base`) was trained again for Phase 3 with these settings, so that all
Phase 3 runs have the same training length and evaluation script.

### Finetuning (Task 3.c)

The brief asks to finetune the model from 3.a by gradually reducing the blur and
restoring colour. The 3.a model was trained on colour videos, so it has no colour to
restore. Both readings were therefore run on each dataset:

- **From 3.a (as written):** the blurred model is finetuned while the blur is gradually
  reduced. Colour stays full throughout.
- **From 3.b (our assumption of what "restoring colour" may mean):** the blurred
  greyscale model is finetuned while the blur is reduced and the colour is restored.
  This follows the staged curriculum of Cai et al. (2026), which moves from blurred,
  low-saturation input to sharp colour.

The source model's `best_model.pt` is loaded with `--init_weights` and trained for 30
epochs with `--schedule`, which changes the diet over 8 stages. The stage lengths are
those of Cai et al. Their blur (4 to 0 pixels at 224x224) is scaled to 64x64. For the
run from 3.b, each saturation is the middle of their range for that stage, except the
last two, which are set to 0.90 and 1.0 so that training ends on full colour.
Validation stays at sharp colour.

| Stage | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Epochs | 10 | 6 | 1 | 5 | 1 | 2 | 3 | 2 |
| `sigma` | 1.14 | 0.86 | 0.57 | 0.57 | 0.29 | 0.29 | 0.0 | 0.0 |
| `saturation` from 3.a | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `saturation` from 3.b | 0.28 | 0.44 | 0.44 | 0.60 | 0.60 | 0.76 | 0.90 | 1.0 |

Each `--schedule` stage is written as `epochs:sigma:saturation`:

```bash
python train.py --image_size 64 --num_workers 2 --data_path "co3d64/trainval/*" \
    --train_frac 0.9 --val_end 1.0 --steps 20000 --lr_warmup_steps 300 \
    --tau_steps 3000 --tau_start 0.1 --tau_final 0.1 --lr_half_life 25000 \
    --init_weights runs/co3d_blur/best_model.pt \
    --schedule "10:1.14:1.0,6:0.86:1.0,1:0.57:1.0,5:0.57:1.0,1:0.29:1.0,2:0.29:1.0,3:0.0:1.0,2:0.0:1.0" \
    --run_dir runs/co3d_finetune_blur
```

For the run from 3.b, use `--init_weights runs/co3d_blur_grey/best_model.pt`,
`--run_dir runs/co3d_finetune_blur_grey` and
`--schedule "10:1.14:0.28,6:0.86:0.44,1:0.57:0.44,5:0.57:0.6,1:0.29:0.6,2:0.29:0.76,3:0.0:0.9,2:0.0:1.0"`.

### Evaluation

`eval.py` evaluates on the test videos in 6-frame clips. It writes `<name>.json` and
`<name>_samples.png` (8 test clips) to `--out_dir`. It reports:

- **FG-ARI:** ARI over the ground-truth foreground pixels of each clip, averaged over
  clips. Clips with no foreground pixel are left out and counted in
  `clips_without_foreground`.
- **ARI (all pixels):** the same over all pixels, with the background as one more
  segment.
- **mBO:** as in Phase 2.

`--grid_baseline` replaces the model with a fixed 3x5 grid of 15 regions, so no model
is needed. Each diet model is tested with its own diet (`--sigma`, `--saturation`). The
base, grid and finetuned models are tested on sharp colour. The base and diet runs use
`best_model.pt`. The finetuned runs use `final_model.pt`, the model at the end of the
schedule.

```bash
python eval.py --name co3d_blur_grey --model_path runs/co3d_blur_grey/best_model.pt \
    --data_path "co3d64/test/*" --data_num_segs_per_frame 2 --sigma 1.14 --saturation 0.0

python eval.py --name co3d_grid --grid_baseline --data_path "co3d64/test/*" \
    --data_num_segs_per_frame 2
```

`eval.py` scores are not directly comparable with the Phase 2 table.
`eval_fgari_video.py` averages per batch and drops the last incomplete batch. It also
scores a clip with no foreground pixels as a perfect ARI. `eval.py` averages FG-ARI per
clip and keeps all clips, leaving only clips without foreground out of FG-ARI.

### Running the Colab notebook

1. Open `notebooks/phase3_colab.ipynb` in Google Colab and select **Runtime > Change
   runtime type > T4 GPU**. The notebook clones the `phase3` branch.
2. In section 0, set `INDEX_PARITY` (`'odd'` or `'even'`), `FINETUNE_FROM` (`'blur'`
   for 3.a or `'blur_grey'` for 3.b) and `RUN` (`['davis']`, `['co3d']` or both). For all
   results below, run the notebook once with each `FINETUNE_FROM` value.
   `QUICK_CHECK = True` only tests the setup and times one epoch.
3. Use **Runtime > Run all** and allow access to Google Drive.
4. If Colab disconnects, run all again. Checkpoints are kept in `MyDrive/devo_ocl`.
   Finished runs are skipped, unfinished runs resume from the last completed epoch and
   the CO3D subset is restored from its tar files.

The results are written to `MyDrive/devo_ocl/results` and copied to `results/` here.

### Phase 3 results

Taken from the `eval.py` JSON files in `results/`. One seed was used for each run.

**DAVIS 2017** (18 test videos, 194 clips, 2,189 object masks)

| Run | Setup | Test input | FG-ARI (%) | mBO (%) | ARI, all pixels (%) |
|---|---|---|---|---|---|
| `davis_grid` | Fixed 3x5 grid (no model) | sharp colour | 10.41 | 22.15 | 1.48 |
| `davis_base` | Baseline | sharp colour | 7.60 | 24.30 | 1.90 |
| `davis_blur` | 3.a Blur | blurred colour | 7.35 | 24.61 | 2.11 |
| `davis_blur_grey` | 3.b Blur and greyscale | blurred greyscale | 7.62 | 24.69 | 2.18 |
| `davis_finetune_blur` | 3.c Finetuned from 3.a | sharp colour | 8.23 | 25.43 | 2.06 |
| `davis_finetune_blur_grey` | 3.c Finetuned from 3.b | sharp colour | 8.01 | 24.93 | 2.13 |

**CO3D** (200 test videos, 800 clips, 4,721 object masks)

| Run | Setup | Test input | FG-ARI (%) | mBO (%) | ARI, all pixels (%) |
|---|---|---|---|---|---|
| `co3d_grid` | Fixed 3x5 grid (no model) | sharp colour | 0.25 | 24.53 | 2.31 |
| `co3d_base` | 2.b Baseline | sharp colour | 0.12 | 41.36 | 4.66 |
| `co3d_blur` | 3.a Blur | blurred colour | 0.12 | 43.00 | 4.68 |
| `co3d_blur_grey` | 3.b Blur and greyscale | blurred greyscale | 0.38 | 37.97 | 4.12 |
| `co3d_finetune_blur` | 3.c Finetuned from 3.a | sharp colour | 0.25 | 40.00 | 4.57 |
| `co3d_finetune_blur_grey` | 3.c Finetuned from 3.b | sharp colour | 0.00 | 37.19 | 3.94 |

### Sample segmentations: DAVIS

Each image shows 8 test clips at the first and last frame: the input, the ground truth
and the predicted slots.

Baseline:

![davis base](results/davis_base_samples.png)

3.a Blur:

![davis blur](results/davis_blur_samples.png)

3.b Blur and greyscale:

![davis blur_grey](results/davis_blur_grey_samples.png)

3.c Finetuned from 3.a:

![davis finetune_blur](results/davis_finetune_blur_samples.png)

3.c Finetuned from 3.b:

![davis finetune_blur_grey](results/davis_finetune_blur_grey_samples.png)

### Sample segmentations: CO3D

Baseline:

![co3d base](results/co3d_base_samples.png)

3.a Blur:

![co3d blur](results/co3d_blur_samples.png)

3.b Blur and greyscale:

![co3d blur_grey](results/co3d_blur_grey_samples.png)

3.c Finetuned from 3.a:

![co3d finetune_blur](results/co3d_finetune_blur_samples.png)

3.c Finetuned from 3.b:

![co3d finetune_blur_grey](results/co3d_finetune_blur_grey_samples.png)

### Discussion

- **DAVIS:** the differences are small. mBO is between 24.30 and 25.43 for the five
  models. The model finetuned from 3.a has the highest FG-ARI and mBO of the five, 0.63
  and 1.13 points above the baseline, and the one finetuned from 3.b is second on both.
  With one seed this is only a slight improvement. All models beat the grid on mBO by
  about 2 to 3 points but are below it on FG-ARI, so they do not segment the objects
  reliably. With 61 training videos, the small training set is a likely reason.
- **CO3D:** all models are well above the grid on mBO (37.19 to 43.00 against 24.53).
  Blur alone gave the highest mBO, 1.64 points above the baseline. The model finetuned
  from 3.a was 1.36 points below the baseline, blur with greyscale 3.39 below and the
  model finetuned from 3.b 4.17 below. The staged return to sharp colour did not improve
  segmentation here.
- **Starting point for 3.c:** on both datasets, finetuning from the blurred colour model
  (3.a) gave a higher mBO than finetuning from the blurred greyscale model (3.b).
- **FG-ARI on CO3D is close to zero for every run, including the grid.** Each CO3D video
  has one annotated object. With a single foreground segment, the ARI of a clip is 100
  only if the whole object falls in one slot and 0 if it is split at all. The samples
  show objects split over several slots, so mBO is the more useful score on CO3D.
- Finetuning came out slightly ahead of the baseline on DAVIS but behind it on CO3D, so
  these runs do not clearly support the hypothesis that a developmental diet improves
  segmentation.

### Limitations of Phase 3

- One seed per run, so small differences may be due to chance.
- Training was short because of the GPU quota (the STEVE default is 200,000 steps).
- The 3.a and 3.b models are tested on input with their own diet, so their scores
  reflect both the training and the test input.
- The finetuned models had 30 more epochs than the baseline, and no baseline with the
  same extra training was run. The effect of the schedule cannot be separated from the
  effect of longer training.

## Citation

```
@inproceedings{singh2022simple,
  title={Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos},
  author={Gautam Singh and Yi-Fu Wu and Sungjin Ahn},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```

The visual diets in Phase 3 follow:

- Cai, Y., Lin, Q., Nunna, B. S., and Zhang, M. "Learning to See Through a Baby's Eyes:
  Early Visual Diets Enable Robust Visual Intelligence in Humans and Machines." CVPR
  2026, pp. 13766-13780. Code: https://github.com/ZhangLab-DeepNeuroCogLab/CATDiet
