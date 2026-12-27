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

Python 3 and an NVIDIA GPU are required. Trained on Google Colab (Tesla T4) and evaluated on a Colab CPU runtime.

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
then finetuned back to sharp colour. All runs use the Kaggle notebook
`notebooks/phase3_kaggle.ipynb`. The commands below show what it runs.

### CO3D subset

`prep_co3d.py` builds a 64x64 CO3D v2 subset in the MOVi layout. It reads frames and
foreground masks straight out of the remote zip archives (`remotezip`), so the full
dataset is never downloaded. The 10 categories depend on the parity of your index
number:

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
python prep_co3d.py --index_parity odd --out_dir co3d64
```

The training sequences come first in `trainval`, so `--train_frac 0.9 --val_end 1.0`
uses 720 for training and 80 for validation.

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
| CO3D | `co3d64` from `prep_co3d.py` | 0.9 | 50 | 2 |

```bash
python train.py --image_size 64 --num_workers 2 --data_path "co3d64/trainval/*" \
    --train_frac 0.9 --val_end 1.0 --epochs 50 --steps 20000 --lr_warmup_steps 3000 \
    --tau_steps 3000 --lr_half_life 25000 --sigma 1.14 --saturation 0.0 \
    --run_dir runs/co3d_blur_grey
```

With `--run_dir`, rerunning the same command resumes from `checkpoint.pt.tar` in that
folder. At the end, `train.py` also saves `final_model.pt`. For the DAVIS `base` run,
the notebook uses your Phase 2 model if you attach it as `davis_best_model.pt`.
Otherwise it trains one for 120 epochs.

### Finetuning and the base control

`FINETUNE_FROM` in the notebook sets the source model: `blur` or `blur_grey`. Its
`best_model.pt` is loaded with `--init_weights` and trained with `--schedule`, which
changes the diet over 8 stages. Validation stays at sharp colour.

| Stage | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Epochs (DAVIS) | 20 | 12 | 2 | 10 | 2 | 4 | 6 | 4 |
| Epochs (CO3D) | 10 | 6 | 1 | 5 | 1 | 2 | 3 | 2 |
| `sigma` | 1.14 | 0.86 | 0.57 | 0.57 | 0.29 | 0.29 | 0.0 | 0.0 |
| `saturation` from `blur_grey` | 0.28 | 0.44 | 0.44 | 0.60 | 0.60 | 0.76 | 0.90 | 1.0 |
| `saturation` from `blur` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

That is 60 epochs on DAVIS and 30 on CO3D. The base control starts from the base model
and trains for the same number of epochs on sharp colour. Both use
`--lr_warmup_steps 300 --tau_start 0.1 --tau_final 0.1`. Each `--schedule` stage is
written as `epochs:sigma:saturation`, for example:

```bash
python train.py --image_size 64 --num_workers 2 --data_path "co3d64/trainval/*" \
    --train_frac 0.9 --val_end 1.0 --steps 20000 --lr_warmup_steps 300 \
    --tau_steps 3000 --tau_start 0.1 --tau_final 0.1 --lr_half_life 25000 \
    --init_weights runs/co3d_blur/best_model.pt \
    --schedule "10:1.14:1.0,6:0.86:1.0,1:0.57:1.0,5:0.57:1.0,1:0.29:1.0,2:0.29:1.0,3:0.0:1.0,2:0.0:1.0" \
    --run_dir runs/co3d_finetune_blur
```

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
base, grid, finetuned and control models are tested on sharp colour. The diet runs use
`best_model.pt`. The finetuned and control runs use `final_model.pt`.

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

### Running the Kaggle notebook

1. Create a Kaggle notebook from `notebooks/phase3_kaggle.ipynb`. Set the accelerator
   to GPU T4 x2 (one GPU is used) and turn Internet on. The notebook clones the
   `phase3` branch.
2. Optionally add an input that contains your Phase 2 model as `davis_best_model.pt`.
3. In section 0, set `INDEX_PARITY` (`'odd'` or `'even'`), `FINETUNE_FROM`
   (`'blur'` or `'blur_grey'`), `RUN` (`['davis']`, `['co3d']` or both) and
   `MAX_HOURS` (default 11).
4. Run interactively with `QUICK_CHECK = True`. This prepares DAVIS, times one training
   epoch and checks that the CO3D partial download works.
5. Set `QUICK_CHECK = False` and use **Save Version > Save & Run All**. The notebook
   stops itself after `MAX_HOURS`, so the output is saved before the session limit.
6. To resume, add the notebook's own latest output as an input (attach only one) and
   use Save & Run All again. Finished runs (with `final_model.pt`) are skipped,
   unfinished runs resume from their checkpoint and the CO3D categories are restored
   from their tars. Evaluations run again each session.

The results are in `/kaggle/working/devo_ocl/results`. Copy the JSON and PNG files to
`results/` in this repo.

### Phase 3 results

Taken from the `eval.py` JSON files in `results/`. No run has a file there yet.

| Run | FG-ARI (%) | ARI, all pixels (%) | mBO (%) |
|---|---|---|---|
| `davis_base` | not run | not run | not run |
| `davis_grid` | not run | not run | not run |
| `davis_blur` | not run | not run | not run |
| `davis_blur_grey` | not run | not run | not run |
| `davis_finetune_<FINETUNE_FROM>` | not run | not run | not run |
| `davis_base_control` | not run | not run | not run |
| `co3d_base` | not run | not run | not run |
| `co3d_grid` | not run | not run | not run |
| `co3d_blur` | not run | not run | not run |
| `co3d_blur_grey` | not run | not run | not run |
| `co3d_finetune_<FINETUNE_FROM>` | not run | not run | not run |
| `co3d_base_control` | not run | not run | not run |

## Citation

```
@inproceedings{singh2022simple,
  title={Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos},
  author={Gautam Singh and Yi-Fu Wu and Sungjin Ahn},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
