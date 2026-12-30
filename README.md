# Object-Centric Learning with Developmental Constraints

This repository contains the code and results for Phases 1, 2 and 3 of the project. The
object-centric model STEVE (Singh et al., NeurIPS 2022) was trained without supervision
at a resolution of 64x64 on MOVi-A (Phase 1), DAVIS 2017 (Phase 2), and DAVIS 2017 and
CO3D with blurred and greyscale input (Phase 3). Slots were randomly initialised, and
only RGB frames were used, without optical flow. The implementation is based on the
`evaluate` branch of the authors' code, https://github.com/singhgautam/steve (see
`LICENSE`).

## Results of Phases 1 and 2

| Model | Dataset | Evaluation clips | Training steps | FG-ARI (%) | mBO (%) |
|---|---|---|---|---|---|
| STEVE | MOVi-A | 250 videos from the validation split, 6-frame clips | 13,514 | **51.69** | not computed |
| STEVE | DAVIS 2017 | 18 held-out videos, 6-frame clips | 3,828 (best epoch) | **7.19** | **23.69** |

Each model was trained with a single random seed, so no standard deviation is reported.
The Phase 3 results are given in the Phase 3 section, as they were obtained with a
different evaluation script.

## Setup

The code requires Python 3 and an NVIDIA GPU. All models were trained on Google Colab
with a Tesla T4. Evaluation was run on a Colab CPU runtime in Phases 1 and 2, and on the
T4 in Phase 3.

```bash
git clone -b phase3 https://github.com/Malithi2021/devo-ocl-steve
cd devo-ocl-steve
pip install -r requirements.txt
```

## Phase 1: MOVi-A

### Data

Frames were downloaded at 128x128 and resized to 64x64 by the data loader.

```bash
python download_movi.py --level a --image_size 128 \
    --out_path data/movi_a --max_videos 1000

python download_movi_with_masks.py --level a --image_size 128 --split validation \
    --max_num_objs 11 --out_path eval_data/movi_a --max_videos 250
```

The 1000 downloaded videos were split by `train.py` into 70% for training and 15% for
validation, which was used for model selection. The remaining 15% was not used. FG-ARI
was computed on a separate set of evaluation videos.

### Training

```bash
python train.py --image_size 64 --data_path "data/movi_a/*" --log_path logs \
    --num_workers 2 --epochs 58 --steps 30000 --lr_warmup_steps 4500 \
    --tau_steps 4500 --lr_half_life 37500
```

The learning rate and temperature schedules were planned for 30,000 steps (129 epochs),
but the Colab GPU limit ended training after 58 epochs (13,514 steps). The value
`--epochs 58` reproduces this stopping point, while `--steps 30000` only affects the
name of an additional saved model file.

Training is resumed by adding `--checkpoint_path logs/<run>/checkpoint.pt.tar`. Each
resumed run writes to a new log folder.

### Evaluation

The model with the lowest validation loss (`best_model.pt`, epoch 58) was evaluated. If
training was resumed, this file is in the latest run folder that contains one.

```bash
python eval_fgari_video.py --image_size 64 --data_path "eval_data/movi_a/*" \
    --trained_model_paths logs/<run>/best_model.pt \
    --data_num_segs_per_frame 11 --batch_size 10 --num_workers 2
```

The reported score was computed on a CPU. For this, the two `.cuda()` calls in the
evaluation script were disabled, and the resulting `eval_cpu.py` was run with the same
arguments:

```bash
sed 's/model = model\.cuda()/pass/; s/video = video\.cuda()/pass/' \
    eval_fgari_video.py > eval_cpu.py
```

### Training configuration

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

### Changes from the original implementation

Because of limited computing resources, training was stopped at 13,514 steps (default:
200,000) and used the first 1000 videos of the MOVi-A training split. The warm-up and
temperature steps (default: 30,000) and the learning rate half-life (default: 250,000)
were set to 15% of their default values. One model with one seed was evaluated. The
model architecture and the loss function were not changed.

## Phase 2: DAVIS 2017

STEVE was trained from scratch on DAVIS 2017 (unsupervised, 480p) at 64x64.

### Data and split

The DAVIS 2017 unsupervised trainval package at 480p (`Annotations_unsupervised` and
`JPEGImages`) was prepared with `prep_davis.py`. The videos were split at random with
seed 0 into 80% for training and validation (72 videos) and 20% for testing (18 videos),
and the video names were saved in `split.json`. Frames and masks were stored at 64x64 in
the MOVi folder layout. Mask 00 is the background, and masks 01 to 11 are the objects.
The void label 255 was treated as background.

```bash
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip
unzip DAVIS-2017-Unsupervised-trainval-480p.zip      # creates DAVIS/
python prep_davis.py --davis_root DAVIS --out_dir davis64
```

The options `--train_frac` and `--val_end` were added to `train.py`, with defaults of
0.7 and 0.85 that keep the original split. For DAVIS, `--train_frac 0.85 --val_end 1.0`
divides the 72 videos into 61 for training and 11 for validation. The test videos were
not used for training or model selection.

### Training

```bash
python train.py --image_size 64 --data_path "davis64/trainval/*" \
    --train_frac 0.85 --val_end 1.0 --log_path davis_logs --num_workers 2 \
    --epochs 345 --steps 20000 --lr_warmup_steps 3000 \
    --tau_steps 3000 --lr_half_life 25000
```

One epoch has 58 steps, and the schedule was planned for 20,000 steps (345 epochs). The
validation loss was lowest at epoch 66 (3,828 steps) and then increased while the
training loss continued to fall. Training was therefore stopped at about epoch 200, and
the model from epoch 66 (`best_model.pt`) was used for testing. All other settings were
the same as in Phase 1.

### Evaluation

```bash
python eval_fgari_video.py --image_size 64 --data_path "davis64/test/*" \
    --trained_model_paths davis_logs/<run>/best_model.pt \
    --data_num_segs_per_frame 12 --batch_size 6

python eval_mbo_samples.py --model_path davis_logs/<run>/best_model.pt \
    --data_path "davis64/test/*" --num_samples 8 --sample_path results/davis_samples.png
```

Both scripts were run on a CPU. The first requires the same change as in Phase 1, and
the second has a `--device` option.

- **FG-ARI = 7.19.** This was computed over 32 full batches of 6 clips. It covers 192 of
  the 194 test clips, because the original script drops the last incomplete batch.
- **mBO = 23.69.** Each ground-truth object mask, excluding the background, was matched
  to the predicted slot mask with the highest IoU. The IoU values were averaged over all
  2,189 object masks in the 194 test clips. Predicted masks were obtained from the
  argmax of the slot attention maps, as for FG-ARI.

### Sample segmentations

The figure shows the first and last frame of 8 test clips, with the input frame, the
ground-truth objects and the predicted slots.

![DAVIS samples](results/davis_samples.png)

## Phase 3: CO3D and developmental visual diets

In this phase, STEVE was trained on a CO3D subset to obtain a second baseline. It was
then trained on blurred videos and on blurred greyscale videos of both datasets, and
finally finetuned while the input was gradually returned to sharp colour. All
experiments were run with the Colab notebook `notebooks/phase3_colab.ipynb`, and the
main commands are given below.

| Task | Runs |
|---|---|
| 2.b CO3D baseline | `co3d_base` |
| 3.a Blur | `davis_blur`, `co3d_blur` |
| 3.b Blur and greyscale | `davis_blur_grey`, `co3d_blur_grey` |
| 3.c Finetuning from 3.a | `davis_finetune_blur`, `co3d_finetune_blur` |
| 3.c Finetuning from 3.b (extra) | `davis_finetune_blur_grey`, `co3d_finetune_blur_grey` |

### CO3D subset

The CO3D v2 subset was prepared at 64x64 with `prep_co3d.py`. The script reads the
frames and foreground masks directly from the remote zip archives using `remotezip`,
which avoids downloading the full dataset. The 10 categories were selected by index
number. The index number for this work is 268202T, which is even, so the `even` set
(the second 10 categories) was used:

| `--index_parity` | Categories |
|---|---|
| `odd` | apple, backpack, ball, banana, baseballbat, baseballglove, bench, bicycle, book, bottle |
| `even` | bowl, broccoli, cake, car, carrot, cellphone, chair, couch, cup, donut |

From each category, 100 sequences with at least 24 frames were selected at random with
seed 0. The first 80 were used for training and validation (72 and 8 sequences) and the
last 20 for testing. This gave 720 training, 80 validation and 200 test sequences, which
are listed in `results/co3d_split.json`. From each sequence, 24 frames were taken at
intervals of 4 frames, or closer together in short sequences. Mask 00 is the background
and mask 01 is the foreground object.

```bash
python prep_co3d.py --index_parity even --out_dir co3d64
```

The script skips sequences that have already been saved, and `--backup_dir` stores one
tar file per finished category. The training split above corresponds to
`--train_frac 0.9 --val_end 1.0` in `train.py`.

### Visual diets

The diets are implemented in `diet.py` and applied to each frame after resizing to
64x64. A Gaussian blur (kernel size 2 x ceil(3 sigma) + 1) is applied first, followed by
a change in saturation, where 1 is full colour and 0 is greyscale. The same diet was
applied to the training and validation clips.

| Diet | `--sigma` | `--saturation` |
|---|---|---|
| `base` | 0.0 | 1.0 |
| `blur` | 1.14 | 1.0 |
| `blur_grey` | 1.14 | 0.0 |

All models were trained with the Phase 2 settings:
`--image_size 64 --num_workers 2 --val_end 1.0 --steps 20000 --lr_warmup_steps 3000 --tau_steps 3000 --lr_half_life 25000`.

| Dataset | Data | `--train_frac` | Epochs | Masks per frame |
|---|---|---|---|---|
| DAVIS | `davis64` from `prep_davis.py` | 0.85 | 120 | 12 |
| CO3D | `co3d64` from `prep_co3d.py` | 0.9 | 30 | 2 |

This corresponds to 6,960 steps on DAVIS (58 per epoch) and 7,200 steps on CO3D (240 per
epoch). The number of epochs was limited by the free Colab GPU quota.

```bash
python train.py --image_size 64 --num_workers 2 --data_path "co3d64/trainval/*" \
    --train_frac 0.9 --val_end 1.0 --epochs 30 --steps 20000 --lr_warmup_steps 3000 \
    --tau_steps 3000 --lr_half_life 25000 --sigma 1.14 --saturation 0.0 \
    --run_dir runs/co3d_blur_grey
```

When `--run_dir` is given, repeating the same command resumes training from the
checkpoint in that folder, and the last model is saved as `final_model.pt`. The DAVIS
baseline (`davis_base`) was trained again with these settings, so that all Phase 3
models on DAVIS had the same training length and were evaluated with the same script.

### Finetuning (Task 3.c)

Task 3.c specifies that the model from 3.a is finetuned by gradually reducing the blur
and restoring colour. However, the 3.a model was trained on colour videos, so it has no
colour to restore. Two versions were therefore run on each dataset:

- **From 3.a (as stated in the task):** the model trained on blurred videos was
  finetuned while the blur was gradually reduced. Full colour was used throughout.
- **From 3.b (based on the assumption that "restoring colour" refers to greyscale
  input):** the model trained on blurred greyscale videos was finetuned while the blur
  was reduced and the colour was restored. This follows the staged curriculum of Cai et
  al. (2026), which moves from blurred input with low saturation to sharp colour input.

Finetuning started from the `best_model.pt` of the source model and lasted 30 epochs,
divided into 8 stages. The stage lengths were taken from Cai et al. (2026), and their
blur values (4 to 0 pixels at 224x224) were scaled to 64x64. For the version from 3.b,
the saturation of each stage was set to the middle of the range used by Cai et al.
(2026). The last two stages were set to 0.90 and 1.0, so that training ended with full
colour. Validation used sharp colour videos.

| Stage | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Epochs | 10 | 6 | 1 | 5 | 1 | 2 | 3 | 2 |
| `sigma` | 1.14 | 0.86 | 0.57 | 0.57 | 0.29 | 0.29 | 0.0 | 0.0 |
| `saturation` from 3.a | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `saturation` from 3.b | 0.28 | 0.44 | 0.44 | 0.60 | 0.60 | 0.76 | 0.90 | 1.0 |

In the command, each stage is written as `epochs:sigma:saturation`. The version from 3.a
was run as follows:

```bash
python train.py --image_size 64 --num_workers 2 --data_path "co3d64/trainval/*" \
    --train_frac 0.9 --val_end 1.0 --steps 20000 --lr_warmup_steps 300 \
    --tau_steps 3000 --tau_start 0.1 --tau_final 0.1 --lr_half_life 25000 \
    --init_weights runs/co3d_blur/best_model.pt \
    --schedule "10:1.14:1.0,6:0.86:1.0,1:0.57:1.0,5:0.57:1.0,1:0.29:1.0,2:0.29:1.0,3:0.0:1.0,2:0.0:1.0" \
    --run_dir runs/co3d_finetune_blur
```

The version from 3.b used `--init_weights runs/co3d_blur_grey/best_model.pt`,
`--run_dir runs/co3d_finetune_blur_grey` and
`--schedule "10:1.14:0.28,6:0.86:0.44,1:0.57:0.44,5:0.57:0.6,1:0.29:0.6,2:0.29:0.76,3:0.0:0.9,2:0.0:1.0"`.

### Evaluation

The models were evaluated with `eval.py` on 6-frame clips from the test videos. For each
model, the script saves the scores as `<name>.json` and 8 sample clips as
`<name>_samples.png`. Two metrics were computed:

- **FG-ARI:** the adjusted Rand index over the ground-truth foreground pixels of each
  clip, averaged over all clips. Clips without foreground pixels are excluded and
  counted in `clips_without_foreground`.
- **mBO:** computed as in Phase 2.

A fixed 3x5 grid of 15 regions (`--grid_baseline`) was included as a reference that uses
no model. The models from 3.a and 3.b were tested on videos with the same diet as in
training. The baseline, the grid and the finetuned models were tested on sharp colour
videos. The model with the lowest validation loss (`best_model.pt`) was used in all
cases except finetuning, where the model at the end of the schedule (`final_model.pt`)
was used.

```bash
python eval.py --name co3d_blur_grey --model_path runs/co3d_blur_grey/best_model.pt \
    --data_path "co3d64/test/*" --data_num_segs_per_frame 2 --sigma 1.14 --saturation 0.0

python eval.py --name co3d_grid --grid_baseline --data_path "co3d64/test/*" \
    --data_num_segs_per_frame 2
```

This script averages FG-ARI per clip and includes all test clips, whereas the Phase 2
script averages per batch and drops the last incomplete batch. The Phase 2 and Phase 3
scores are therefore not directly comparable.

### Running the notebook

1. Open `notebooks/phase3_colab.ipynb` in Google Colab and select **Runtime > Change
   runtime type > T4 GPU**. The notebook clones the `phase3` branch.
2. In section 0, set `INDEX_PARITY` (`'odd'` or `'even'`), `FINETUNE_FROM` (`'blur'` for
   3.a or `'blur_grey'` for 3.b) and `RUN` (`['davis']`, `['co3d']` or both). The
   results below require one run of the notebook with each value of `FINETUNE_FROM`.
   Setting `QUICK_CHECK = True` only tests the setup and times one epoch.
3. Select **Runtime > Run all** and allow access to Google Drive.
4. If Colab disconnects, select **Run all** again. Checkpoints are stored in
   `MyDrive/devo_ocl`, so finished models are skipped and unfinished models resume from
   the last completed epoch.

The results are written to `MyDrive/devo_ocl/results` and were copied to `results/` in
this repository.

### Results

The scores below were obtained with one seed per model and are also available as JSON
files in `results/`.

**DAVIS 2017** (18 test videos, 194 clips, 2,189 object masks)

| Run | Setup | Test input | FG-ARI (%) | mBO (%) |
|---|---|---|---|---|
| `davis_grid` | Fixed 3x5 grid (no model) | sharp colour | 10.41 | 22.15 |
| `davis_base` | Baseline | sharp colour | 7.60 | 24.30 |
| `davis_blur` | 3.a Blur | blurred colour | 7.35 | 24.61 |
| `davis_blur_grey` | 3.b Blur and greyscale | blurred greyscale | 7.62 | 24.69 |
| `davis_finetune_blur` | 3.c Finetuned from 3.a | sharp colour | 8.23 | 25.43 |
| `davis_finetune_blur_grey` | 3.c Finetuned from 3.b | sharp colour | 8.01 | 24.93 |

**CO3D** (200 test videos, 800 clips, 4,721 object masks)

| Run | Setup | Test input | FG-ARI (%) | mBO (%) |
|---|---|---|---|---|
| `co3d_grid` | Fixed 3x5 grid (no model) | sharp colour | 0.25 | 24.53 |
| `co3d_base` | 2.b Baseline | sharp colour | 0.12 | 41.36 |
| `co3d_blur` | 3.a Blur | blurred colour | 0.12 | 43.00 |
| `co3d_blur_grey` | 3.b Blur and greyscale | blurred greyscale | 0.38 | 37.97 |
| `co3d_finetune_blur` | 3.c Finetuned from 3.a | sharp colour | 0.25 | 40.00 |
| `co3d_finetune_blur_grey` | 3.c Finetuned from 3.b | sharp colour | 0.00 | 37.19 |

FG-ARI is close to zero for all CO3D runs because each video has only one annotated
object. In this case, the index is 100 for a clip only if the whole object is assigned
to one slot, and 0 otherwise. mBO was therefore used to compare the CO3D runs.

On DAVIS, the differences between the five models were small (FG-ARI 7.35 to 8.23, mBO
24.30 to 25.43). All of them scored below the fixed grid in FG-ARI (10.41) but above it
in mBO (22.15). In the sample images, the models often split one object across several
slots, and the regions appear to follow colour and position more than whole objects.
FG-ARI penalises this splitting. For clips with only one annotated object, it is 0
unless the whole object is in one slot.

On CO3D, all models scored well above the grid in mBO (37.19 to 43.00, compared with
24.53). The model trained on blurred videos had the highest mBO (43.00, compared with
41.36 for the baseline). However, it was tested on blurred videos and the baseline on
sharp videos, and each model was trained with one seed, so this small difference is not
conclusive. Finetuning did not improve on the CO3D baseline, although the finetuned
models were trained for 30 more epochs.

### Sample segmentations: DAVIS

Each figure shows the first and last frame of 8 test clips, with the input, the ground
truth and the predicted slots.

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

## References

Caelles, S., Pont-Tuset, J., Perazzi, F., Montes, A., Maninis, K.-K., and Van Gool, L.
(2019). The 2019 DAVIS Challenge on VOS: Unsupervised Multi-Object Segmentation.
arXiv:1905.00737.

Cai, Y., Lin, Q., Nunna, B. S., and Zhang, M. (2026). Learning to See Through a Baby's
Eyes: Early Visual Diets Enable Robust Visual Intelligence in Humans and Machines. In
Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp.
13766-13780. Code: https://github.com/ZhangLab-DeepNeuroCogLab/CATDiet

Greff, K., et al. (2022). Kubric: A Scalable Dataset Generator. In Proceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recognition. (MOVi-A)

Pont-Tuset, J., Perazzi, F., Caelles, S., Arbeláez, P., Sorkine-Hornung, A., and Van
Gool, L. (2017). The 2017 DAVIS Challenge on Video Object Segmentation.
arXiv:1704.00675.

Reizenstein, J., Shapovalov, R., Henzler, P., Sbordone, L., Labatut, P., and Novotny, D.
(2021). Common Objects in 3D: Large-Scale Learning and Evaluation of Real-Life 3D
Category Reconstruction. In Proceedings of the IEEE/CVF International Conference on
Computer Vision.

Singh, G., Wu, Y.-F., and Ahn, S. (2022). Simple Unsupervised Object-Centric Learning
for Complex and Naturalistic Videos. In Advances in Neural Information Processing
Systems 35, pp. 18181-18196.
