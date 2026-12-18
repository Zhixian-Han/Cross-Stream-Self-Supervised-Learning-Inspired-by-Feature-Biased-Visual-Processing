# Cross-Stream Self-Supervised Learning Inspired by Feature-Biased Visual Processing in the Brain

Code for the paper:

> Han, Li, Edwards, & Sereno (2026). *Cross-Stream Self-Supervised Learning Inspired by Feature-Biased Visual Processing in the Brain.* bioRxiv. https://doi.org/10.64898/2026.11.09.765087

This repository contains the ImageNet-100 pretraining code for **BioCLR** and all comparison models, and the downstream evaluation code (frozen linear evaluation and limited-label fine-tuning). The code is one shared module, 12 numbered stage scripts, and one notebook that runs the scripts in order.

## Overview

BioCLR trains one student encoder using two specialized teacher pathways instead of image augmentations.

1. **Teacher pathways.** Two ResNet-18 networks are trained on ImageNet-100 images that receive one random right-angle rotation (0/90/180/270 degrees) per fetch.
   - **Color teacher:** classifies the mean hue of the center 60% x 60% region into 12 hue bins.
   - **Orientation teacher:** classifies the rotation of the image (4 classes).
2. **Student.** A ResNet-18 student is trained on upright images only, with the teachers frozen. The loss is an NT-Xent loss in which
   - the positive is the same image seen by the student and by a teacher: `student(x_i) <-> teacher(x_i)`;
   - the negatives are different images seen by the student: `student(x_i) <-> student(x_j)`, `j != i`.

   Teacher representations of other images are not used as negatives, and no second augmented view is needed.
3. **Hybrids.** BioCLR can be added to SimCLR. The student then receives two SimCLR views for the SimCLR loss and the upright image for the teacher losses.

## Models

The key is the name used in `PRETRAIN_MODEL_KEYS` (Stage 02) and in the checkpoint file names.

| Model | Key | Notes |
|---|---|---|
| BioCLR (color + orientation) | `full_bioclr` | Full model, no augmentation |
| BioCLR (color only) | `color_only_bioclr` | Color teacher only |
| BioCLR (orientation only) | `orientation_only_bioclr` | Orientation teacher only |
| SimCLR | `simclr` | Original ImageNet SimCLR augmentation, original 2N NT-Xent |
| SimCLR no color jitter/grayscale | `simclr_no_color_jitter_grayscale` | Ablation |
| SimCLR no horizontal flip | `simclr_no_horizontal_flip` | Ablation |
| SimCLR + BioCLR (color only) | `simclr_plus_color` | Hybrid, paired N x N SimCLR loss |
| SimCLR + BioCLR (orientation only) | `simclr_plus_orientation` | Hybrid, paired N x N SimCLR loss |
| SimCLR + BioCLR (color + orientation) | `simclr_plus_color_orientation` | Hybrid, paired N x N SimCLR loss |
| SimCLR + AugSelf (color + orientation) | `augself_color_orientation` | Predicts the color-jitter difference and the relative rotation between two views |
| SimCLR + RotNet (color + orientation) | `rotnet_color_orientation` | Predicts the absolute hue bin and the absolute rotation in one shared encoder |
| Supervised ImageNet-100 pretraining (standard augmentation) | `supervised_pretrained` | Random resized crop and horizontal flip |
| Supervised ImageNet-100 pretraining (no augmentation) | `supervised_pretrained_no_augmentation` | Upright images only |

Controls that need no pretraining of their own:

- Untrained frozen encoder (frozen linear evaluation) and random initialization (fine-tuning).
- Frozen-linear-only controls: color teacher, orientation teacher, color teacher || orientation teacher, and SimCLR || color teacher || orientation teacher (`||` is feature concatenation).

All encoders are ResNet-18 (512-d features, 128-d projection).

## Requirements

- Python 3.10 or later
- PyTorch and torchvision
- `scipy` (needed by torchvision for Flowers102)
- `datasets[vision]` (only for the Hugging Face ImageNet-100 download; installed automatically if missing)

```bash
pip install torch torchvision scipy "datasets[vision]"
```

A CUDA GPU is strongly recommended. The code uses the GPU automatically when PyTorch detects one.

## Data

### ImageNet-100 (source dataset)

The code expects ImageFolder folders with the same 100 class folders in `train` and `val`:

```
data/
  imagenet100/
    train/<class>/...
    val/<class>/...
```

If these folders are missing, the code tries, in order:

1. **Download from Hugging Face** (`clane9/imagenet-100`, then `ilee0022/ImageNet100`, then `galilai-group/imagenet100`) and export it to the folders above.
2. **Build from a local full ImageNet** at `./data/imagenet` (with `train` and `val` class folders). This needs a class list file `./data/imagenet100_classes.txt` with exactly 100 ImageNet synset folder names, one per line. The class folders are linked (or copied) into `./data/imagenet100`.

The ImageNet-100 `val` split is used as the test set.

### Downstream datasets

CIFAR-10, Flowers102, GTSRB, and EMNIST Balanced are downloaded automatically by torchvision into `./data`.

- **GTSRB Directional Signs** keeps 8 GTSRB classes: dangerous curve left/right (19, 20), turn right/left ahead (33, 34), go straight or right/left (36, 37), keep right/left (38, 39).
- **EMNIST Balanced** (47 classes) images are converted to upright orientation and to 3 channels.

### Preprocessing

Every ImageNet-100 image first uses `Resize(shorter side = 256)` + `CenterCrop(224)`. All model-specific augmentations are applied only after this common step. Downstream images use the same resize/crop. All inputs use ImageNet mean/std normalization.

## Files

| File | Content |
|---|---|
| `bioclr_imagenet100_shared.py` | All settings, datasets, models, losses, training functions, and evaluation functions |
| `01_train_teachers_imagenet100.py` | Stage 01: train and test the color and orientation teachers |
| `02_pretrain_ssl_imagenet100_models.py` | Stage 02: pretrain the selected source models on ImageNet-100 |
| `03_full_linear_eval_imagenet100.py`<br>`04_full_linear_eval_cifar10.py`<br>`05_full_linear_eval_flowers102.py`<br>`06_full_linear_eval_gtsrb_directional.py`<br>`07_full_linear_eval_emnist_balanced.py` | Stages 03 to 07: full-label frozen linear evaluation, one script per dataset |
| `08_limited_finetune_imagenet100.py`<br>`09_limited_finetune_cifar10.py`<br>`10_limited_finetune_flowers102.py`<br>`11_limited_finetune_gtsrb_directional.py`<br>`12_limited_finetune_emnist_balanced.py` | Stages 08 to 12: limited-label fine-tuning, one script per dataset |
| `bioCLR_Official_Imagenet100.ipynb` | Notebook that runs the stage scripts in order |

## How to run

Run everything from the repository folder, because the data, checkpoint, and log paths are relative to it.

**With the scripts:**

```bash
python 01_train_teachers_imagenet100.py
python 02_pretrain_ssl_imagenet100_models.py

python 03_full_linear_eval_imagenet100.py
python 04_full_linear_eval_cifar10.py
python 05_full_linear_eval_flowers102.py
python 06_full_linear_eval_gtsrb_directional.py
python 07_full_linear_eval_emnist_balanced.py

python 08_limited_finetune_imagenet100.py
python 09_limited_finetune_cifar10.py
python 10_limited_finetune_flowers102.py
python 11_limited_finetune_gtsrb_directional.py
python 12_limited_finetune_emnist_balanced.py
```

**With the notebook:** open `bioCLR_Official_Imagenet100.ipynb`, change the `%cd` path in the first cell to your own repository folder, and run the cells in order. The first cell also selects the GPU with `CUDA_VISIBLE_DEVICES`.

Notes:

- **Order.** Stage 01 must finish before Stage 02, because the BioCLR models load the saved teachers. Stage 02 must finish before Stages 03 to 12. Stages 03 to 12 do not depend on each other.
- **Choosing models in Stage 02.** Stage 02 trains only the models listed in `PRETRAIN_MODEL_KEYS` at the top of `02_pretrain_ssl_imagenet100_models.py`. The list currently contains `simclr`, `simclr_plus_color`, `simclr_plus_orientation`, `simclr_plus_color_orientation`, `augself_color_orientation`, and `rotnet_color_orientation`. To train all models, set

  ```python
  PRETRAIN_MODEL_KEYS = ALL_PRETRAIN_MODEL_KEYS.copy()
  ```

- **Missing models.** Stages 03 to 12 evaluate every model whose pretrained checkpoint exists. Models without a checkpoint are skipped, and the skipped models are listed in the log.
- **Output goes to log files only.** The scripts print nothing to the screen. Progress, results, and error tracebacks are written to `./logs/<stage name>.log` and to `./logs/all_results.log`. To follow a running stage:

  ```bash
  tail -f logs/02_pretrain_ssl_imagenet100_models.log
  ```

## Evaluation protocol

| Dataset | Classes | Frozen linear | Fine-tuning |
|---|---|---|---|
| ImageNet-100 | 100 | 100% labels | 1%, 10% labels |
| CIFAR-10 | 10 | 100% labels | 0.1%, 1% labels |
| Flowers102 | 102 | Full labels | 1-shot, 5-shot per class |
| GTSRB Directional Signs | 8 | 100% labels | 5-shot, 50-shot per class |
| EMNIST Balanced | 47 | 100% labels | 0.1%, 1% labels |

- **Frozen linear evaluation:** the encoder is frozen and one linear classifier is trained on deterministic (no augmentation) images.
- **Fine-tuning:** the encoder and the classification head are both trained. BatchNorm layers of pretrained encoders are kept in eval mode. The random-initialization control is trained from scratch on the same label subsets.
- Label subsets are class-balanced, saved to disk, and shared by all models.
- All training uses a fixed number of epochs. There is no validation set and no early stopping; the final-epoch model is kept.
- **No random seed is set.**

## Main settings

All hyperparameters and paths are at the top of `bioclr_imagenet100_shared.py`.

| Setting | Value |
|---|---|
| Epochs | teachers 200 each, pretraining 400, linear 200, fine-tuning 200 |
| Batch size | teachers 256, pretraining 1024, linear 256, fine-tuning 256 |
| Optimizer | Adam with cosine annealing, weight decay 1e-4 |
| Learning rate | teachers 1e-3, pretraining 1e-3, linear 1e-2, fine-tuning encoder 1e-5 and head 1e-3, random initialization 1e-3 |
| Temperature | BioCLR 0.10, SimCLR 0.50 |
| Loss weights | 1.0 for every loss term |
| Color label | 12 hue bins, center crop fraction 0.60 |
| SimCLR augmentation | random resized crop (scale 0.08 to 1.00), horizontal flip, color jitter (strength 1.0, p = 0.8), grayscale (p = 0.2), Gaussian blur (p = 0.5) |

If you run out of GPU memory or CPU workers, lower `batch_ssl_value` and `num_workers_value`.

## Outputs

| Location | Content |
|---|---|
| `./checkpoints/bioclr_imagenet100_alone/` | Color and orientation teachers |
| `./checkpoints/imagenet100_original_simclr_augmentation_complete_baselines/` | Pretrained student encoders and supervised baselines |
| `./checkpoints/imagenet100_original_simclr_augmentation_full_label_linear_eval/<dataset>/` | Linear classifiers and `<dataset>_full_frozen_linear_results.csv` |
| `./checkpoints/imagenet100_original_simclr_augmentation_limited_label_finetune/<dataset>/` | Fine-tuned models and `<dataset>_finetune_results.csv` |
| `./checkpoints/shared_downstream_label_subsets_imagenet100_standard_simclr_hybrids/` | Shared label subsets |
| `./logs/` | One log file per stage script (overwritten on rerun) and a combined `all_results.log` (cleared when Stage 01 starts) |

The results files report accuracy and balanced accuracy on the test set.

Saved models are reused by default (`reuse_saved_models_value = True`), so a rerun skips models that are already trained. Set it to `False` to retrain.

## Citation

If you use this code, please cite:

> Han, Li, Edwards, & Sereno (2026). *Cross-Stream Self-Supervised Learning Inspired by Feature-Biased Visual Processing in the Brain.* bioRxiv. https://doi.org/10.64898/2026.11.09.765087

## License

MIT License. See `LICENSE`.

## Contact

Zhixian Han, han594@purdue.edu
