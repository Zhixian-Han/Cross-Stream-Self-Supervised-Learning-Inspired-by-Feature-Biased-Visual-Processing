# Shared BioCLR / SimCLR ImageNet-100 training and high-resolution downstream evaluation code
#
# Updated ImageNet workflow:
#   - EVERY source image first uses Resize(shorter side=256) + CenterCrop(224).
#   - All stochastic model-specific augmentations are applied only after that common base preprocessing.
#   - Source pretraining uses ImageNet-100 from ImageFolder folders.
#   - Missing ImageNet-100 folders can be downloaded from Hugging Face or built from a local full ImageNet root.
#   - Source and transfer images use ImageNet-style 224 x 224 inputs.
#   - Teacher training uses random right-angle rotation per fetch.
#   - bioCLR-only SSL training uses upright images only.
#   - BioCLR NT-Xent uses same-image student-teacher distillation positives and
#     different-image student-student instance-discrimination negatives.
#   - Standard SimCLR uses the original ImageNet SimCLR stochastic-view augmentation:
#     0.08-1.00 random resized crop, horizontal flip, strong color distortion,
#     random grayscale, and 50% Gaussian blur.
#   - Standard SimCLR uses original 2N SimCLR NT-Xent.
#   - SimCLR-teacher hybrids use paired N x N SimCLR loss with horizontal flipping.
#   - A supervised ImageNet-100 source-pretraining baseline is transferred with exactly the same
#     frozen-linear and fine-tuning protocols used for SimCLR.
#   - Image normalization is preserved throughout source and downstream evaluation.
#   - Stage output is written only to log files.
#
# No random seed is set.

import csv
import gc
import os
import re
import shutil
import subprocess
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import resnet18


# ============================================================
# ALL HYPERPARAMETER AND PATH SETTINGS
# ============================================================
source_dataset_name_value = "ImageNet-100"
source_dataset_dir_value = "./data/imagenet100"
source_auto_download_imagenet100_value = True
source_hf_imagenet100_dataset_value = "clane9/imagenet-100"
source_hf_imagenet100_dataset_fallbacks_value = [
    "ilee0022/ImageNet100",
    "galilai-group/imagenet100",
]
source_hf_imagenet100_config_value = None
source_hf_train_split_value = "train"
source_hf_val_split_value = "validation"
source_hf_image_column_value = "image"
source_hf_label_column_value = "label"
source_hf_cache_dir_value = None
source_auto_install_hf_datasets_value = True
source_hf_trust_remote_code_value = True
source_full_imagenet_dir_value = "./data/imagenet"
source_imagenet100_class_list_file_value = "./data/imagenet100_classes.txt"
source_auto_build_imagenet100_value = True
source_use_symlinks_value = True
target_dataset_root_value = "./data"
source_train_folder_value = "train"
source_val_folder_value = "val"
source_image_size_value = 224
source_resize_size_value = 256
# Every ImageNet-100 source image is deterministically resized/center-cropped
# BEFORE any model-specific stochastic augmentation is applied.
common_source_preprocessing_protocol_value = (
    "resize_shorter_side_256_then_center_crop_224_before_all_model_augmentations_v1"
)
source_mean_value = (0.485, 0.456, 0.406)
source_std_value = (0.229, 0.224, 0.225)

ep_ssl_value = 400
max_ep_color_value = 200
max_ep_orient_value = 200
ep_linear_max_value = 200
ep_finetune_max_value = 200


Temperature_bioCLR_value = 0.10
Temperature_SimCLR_value = 0.50
color_crop_frac_value = 0.60
val_fraction_value = 0.0

batch_pathways_value = 256
batch_ssl_value = 1024  
batch_linear_value = 256
batch_finetune_value = 256

feat_dim_value = 512
proj_dim_value = 128
num_classes_value = 100
num_source_classes_value = 100

lr_color_value = 1e-3
lr_orient_value = 1e-3
lr_ssl_value = 1e-3
lr_linear_value = 1e-2
lr_finetune_encoder_value = 1e-5
lr_finetune_head_value = 1e-3
lr_random_init_value = 1e-3

weight_decay_color_value = 1e-4
weight_decay_orient_value = 1e-4
weight_decay_ssl_value = 1e-4
weight_decay_linear_value = 1e-4
weight_decay_finetune_value = 1e-4
weight_decay_random_init_value = 1e-4

patience_color_value = 0
patience_orient_value = 0
patience_linear_value = 0

print_every_pathways_value = 10
print_every_ssl_value = 10
print_every_linear_value = 10
print_every_finetune_value = 10

num_workers_value = 24  
pin_memory_value = True

lambda_simclr_value = 1.0
lambda_color_value = 1.0
lambda_orient_value = 1.0

# Additional comparison-method objective weights.
lambda_augself_color_value = 1.0
lambda_augself_orient_value = 1.0
lambda_rotnet_color_value = 1.0
lambda_rotnet_orient_value = 1.0
augself_rotation_probability_value = 0.50
augself_predictor_hidden_value = 512

use_shared_student_projector_value = False

# Original SimCLR ImageNet stochastic-view augmentation settings.
simclr_crop_scale_min_value = 0.08
simclr_crop_ratio_min_value = 3.0 / 4.0
simclr_crop_ratio_max_value = 4.0 / 3.0
simclr_color_jitter_strength_value = 1.00
simclr_color_jitter_probability_value = 0.80
simclr_grayscale_probability_value = 0.20
simclr_gaussian_blur_probability_value = 0.50
simclr_gaussian_blur_sigma_min_value = 0.10
simclr_gaussian_blur_sigma_max_value = 2.00

checkpoint_dir_value = "./checkpoints/bioclr_imagenet100_alone"
teacher_checkpoint_dir_value = "./checkpoints/bioclr_imagenet100_alone"
baseline_checkpoint_dir_value = (
    "./checkpoints/imagenet100_original_simclr_augmentation_complete_baselines"
)
limited_eval_checkpoint_dir_value = (
    "./checkpoints/imagenet100_original_simclr_augmentation_full_label_linear_eval"
)
shared_downstream_split_dir_value = (
    "./checkpoints/shared_downstream_splits_imagenet100_standard_simclr_hybrids"
)
shared_downstream_subset_dir_value = (
    "./checkpoints/shared_downstream_label_subsets_imagenet100_standard_simclr_hybrids"
)
fine_tune_checkpoint_dir_value = (
    "./checkpoints/imagenet100_original_simclr_augmentation_limited_label_finetune"
)

reuse_saved_models_value = True 
save_models_value = True
transfer_val_fraction_value = 0.0
label_fraction_values = [0.01, 0.10, 1.00]
freeze_batchnorm_during_finetune_value = True
clear_stage_log_on_rerun_value = True
clear_combined_log_when_stage01_starts_value = True

# ----------------------------
# Helpers
# ----------------------------
ANGLES = [0, 90, 180, 270]
IMAGENET_MEAN = source_mean_value
IMAGENET_STD = source_std_value


def rotate_chw(x: torch.Tensor, angle: int) -> torch.Tensor:
    return TF.rotate(x, angle)


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    """Apply the ImageNet normalization expected by all ImageNet-100-pretrained encoders."""
    return TF.normalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD)


def fix_emnist_orientation(img):
    """Convert torchvision EMNIST images to upright MNIST-style orientation."""
    return TF.hflip(TF.rotate(img, -90))


def save_checkpoint(checkpoint_path: Path, payload: dict, label: str) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    print(f"[Checkpoint] Saved {label}: {checkpoint_path}")


def load_checkpoint(checkpoint_path: Path, device: str, label: str) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"[Checkpoint] Loaded {label}: {checkpoint_path}")
    return checkpoint


def release_gpu_memory() -> None:
    """Collect unreachable Python objects and release unused cached CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_cleanup_after(function):
    """Run active GPU cleanup after a complete model/evaluation function exits."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        finally:
            release_gpu_memory()

    return wrapped


def load_or_create_split_indices(
    n: int,
    val_fraction: float,
    split_path: Path,
    reuse_saved_models: bool,
    save_models: bool,
):
    """Return all examples for training and no validation examples.

    This function keeps the old name/signature so existing stage files still import it,
    but the no-validation protocol always returns the full dataset as the training pool.
    """
    train_idx = list(range(n))
    val_idx: list[int] = []

    if save_models:
        save_checkpoint(
            checkpoint_path=split_path,
            payload={
                "dataset": source_dataset_name_value,
                "n": n,
                "val_fraction": 0.0,
                "train_idx": train_idx,
                "val_idx": val_idx,
                "protocol": "no_validation_fixed_epoch",
            },
            label="no-validation train split",
        )

    return train_idx, val_idx


def center_crop_chw(x: torch.Tensor, frac: float) -> torch.Tensor:
    assert x.ndim == 3
    assert 0.0 < frac <= 1.0

    _, h, w = x.shape

    crop_h = max(1, int(round(h * frac)))
    crop_w = max(1, int(round(w * frac)))

    top = (h - crop_h) // 2
    left = (w - crop_w) // 2

    return x[:, top : top + crop_h, left : left + crop_w]


def rgb_to_hsv_torch(rgb: torch.Tensor) -> torch.Tensor:
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    maxc, _ = torch.max(rgb, dim=-1)
    minc, _ = torch.min(rgb, dim=-1)

    v = maxc
    delta = maxc - minc

    s = torch.zeros_like(maxc)
    nonzero = maxc > 0
    s[nonzero] = delta[nonzero] / maxc[nonzero].clamp_min(1e-12)

    h = torch.zeros_like(maxc)
    nz = delta > 1e-12

    mask = (maxc == r) & nz
    h[mask] = ((g[mask] - b[mask]) / delta[mask]) % 6.0

    mask = (maxc == g) & nz
    h[mask] = ((b[mask] - r[mask]) / delta[mask]) + 2.0

    mask = (maxc == b) & nz
    h[mask] = ((r[mask] - g[mask]) / delta[mask]) + 4.0

    h = (h / 6.0) % 1.0

    hsv = torch.stack([h, s, v], dim=-1)

    return hsv


def hue12_label_from_image(
    x_chw: torch.Tensor,
    crop_frac: float,
) -> int:
    x_center = center_crop_chw(x_chw, frac=crop_frac)

    rgb_mean = x_center.mean(dim=(1, 2))
    hsv = rgb_to_hsv_torch(rgb_mean[None, :])[0]

    hue = float(hsv[0].item())
    label = int(hue * 12.0)

    return min(label, 11)


# ----------------------------
# ResNet-18 encoder
# ----------------------------
def make_resnet18_encoder():
    """Return a standard ResNet-18 encoder for 224 x 224 ImageNet-style inputs."""
    model = resnet18(weights=None)
    model.fc = nn.Identity()
    return model


# ----------------------------
# Source ImageNet-100 datasets
# ----------------------------
def _imagefolder_class_dirs(split_dir: Path) -> list[Path]:
    if not split_dir.exists():
        return []
    return [child for child in split_dir.iterdir() if child.is_dir()]


def _imagefolder_class_names(split_dir: Path) -> set[str]:
    """Return the class-folder names in one ImageFolder split."""
    return {path.name for path in _imagefolder_class_dirs(split_dir)}


def _has_imagefolder_split(split_dir: Path) -> bool:
    """Return whether one prepared ImageNet-100 split has exactly 100 classes."""
    return len(_imagefolder_class_names(split_dir)) == int(num_source_classes_value)


def _has_matching_imagenet100_splits(root: Path) -> bool:
    """Require exactly 100 identical class folders in train and validation."""
    train_classes = _imagefolder_class_names(root / source_train_folder_value)
    val_classes = _imagefolder_class_names(root / source_val_folder_value)
    return (
        len(train_classes) == int(num_source_classes_value)
        and train_classes == val_classes
    )


def _has_full_imagenet_splits(root: Path) -> bool:
    """Return whether a full/local source has at least 100 shared train/val classes."""
    train_classes = _imagefolder_class_names(root / source_train_folder_value)
    val_classes = _imagefolder_class_names(root / source_val_folder_value)
    return len(train_classes & val_classes) >= int(num_source_classes_value)


def _safe_class_folder_name(name: object) -> str:
    text = str(name).replace("/", "_").replace("\\", "_").strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")
    return text or "class"


def _install_and_import_hf_datasets():
    try:
        from datasets import load_dataset

        return load_dataset
    except ModuleNotFoundError as first_error:
        if not source_auto_install_hf_datasets_value:
            raise ModuleNotFoundError(
                "Install Hugging Face datasets with: pip install datasets[vision]"
            ) from first_error
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "datasets[vision]"]
        )
        from datasets import load_dataset

        return load_dataset


def _pick_hf_split(dataset_dict, preferred_name: str, fallbacks: list[str]) -> str:
    if preferred_name in dataset_dict:
        return preferred_name
    for name in fallbacks:
        if name in dataset_dict:
            return name
    raise FileNotFoundError(
        f"Could not find split {preferred_name!r}; available splits: {list(dataset_dict.keys())}"
    )


def _export_hf_split_to_imagefolder(split_dataset, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    label_names = None
    try:
        label_names = list(split_dataset.features[source_hf_label_column_value].names)
    except Exception:
        pass
    total = len(split_dataset)
    print(f"[ImageNet-100] Exporting {total} images to {output_dir}")
    for index, sample in enumerate(split_dataset):
        image = sample[source_hf_image_column_value].convert("RGB")
        label = int(sample[source_hf_label_column_value])
        class_name = (
            label_names[label] if label_names is not None else f"class_{label:03d}"
        )
        class_dir = output_dir / _safe_class_folder_name(class_name)
        class_dir.mkdir(parents=True, exist_ok=True)
        output_path = class_dir / f"{index:08d}.jpg"
        if not output_path.exists():
            image.save(output_path, format="JPEG", quality=95)
        if (index + 1) % 10000 == 0:
            print(f"[ImageNet-100] Exported {index + 1}/{total}")


def _download_imagenet100_from_huggingface(target_root: Path) -> bool:
    if not source_auto_download_imagenet100_value:
        return False
    load_dataset = _install_and_import_hf_datasets()
    candidates = [source_hf_imagenet100_dataset_value] + list(
        source_hf_imagenet100_dataset_fallbacks_value
    )
    errors = []
    for dataset_name in dict.fromkeys(
        candidate for candidate in candidates if candidate
    ):
        try:
            kwargs = {"trust_remote_code": source_hf_trust_remote_code_value}
            if source_hf_cache_dir_value is not None:
                kwargs["cache_dir"] = source_hf_cache_dir_value
            if source_hf_imagenet100_config_value is None:
                dataset_dict = load_dataset(dataset_name, **kwargs)
            else:
                dataset_dict = load_dataset(
                    dataset_name, source_hf_imagenet100_config_value, **kwargs
                )
            train_name = _pick_hf_split(
                dataset_dict, source_hf_train_split_value, ["train", "training"]
            )
            val_name = _pick_hf_split(
                dataset_dict,
                source_hf_val_split_value,
                ["validation", "val", "valid", "test"],
            )
            for split_dataset in (dataset_dict[train_name], dataset_dict[val_name]):
                required = {source_hf_image_column_value, source_hf_label_column_value}
                if not required.issubset(set(split_dataset.column_names)):
                    raise KeyError(
                        f"Missing required columns {required}; found {split_dataset.column_names}"
                    )
            for split_name in (source_train_folder_value, source_val_folder_value):
                split_dir = target_root / split_name
                if split_dir.exists():
                    shutil.rmtree(split_dir)
            _export_hf_split_to_imagefolder(
                dataset_dict[train_name], target_root / source_train_folder_value
            )
            _export_hf_split_to_imagefolder(
                dataset_dict[val_name], target_root / source_val_folder_value
            )
            if _has_matching_imagenet100_splits(target_root):
                return True
            raise RuntimeError(
                "Export completed without 100 class folders in both splits."
            )
        except Exception as error:
            errors.append(f"{dataset_name}: {type(error).__name__}: {error}")
            print(f"[ImageNet-100] Hugging Face source failed: {errors[-1]}")
    raise FileNotFoundError(
        "All Hugging Face ImageNet-100 sources failed:\n" + "\n".join(errors)
    )


def _read_imagenet100_class_names(full_root: Path) -> list[str]:
    """Read and validate the exact ImageNet-100 synset manifest.

    Building ImageNet-100 from a full ImageNet installation must never select an
    arbitrary alphabetical subset. The configured manifest must contain exactly
    100 unique class-folder names, and every listed class must exist in both the
    training and validation splits.
    """
    class_file = Path(source_imagenet100_class_list_file_value).expanduser()
    if not class_file.exists():
        raise FileNotFoundError(
            "Cannot build ImageNet-100 from full ImageNet without an explicit "
            f"class manifest. Create {class_file} with exactly "
            f"{num_source_classes_value} ImageNet synset folder names, one per line."
        )

    names = [
        line.strip()
        for line in class_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    expected_count = int(num_source_classes_value)
    if len(names) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} classes in {class_file}, "
            f"found {len(names)}."
        )

    seen: set[str] = set()
    duplicate_names: list[str] = []
    for name in names:
        if name in seen and name not in duplicate_names:
            duplicate_names.append(name)
        seen.add(name)

    if duplicate_names:
        raise ValueError(
            f"Duplicate class names in {class_file}: {sorted(duplicate_names)}"
        )

    train_classes = _imagefolder_class_names(full_root / source_train_folder_value)
    val_classes = _imagefolder_class_names(full_root / source_val_folder_value)

    missing_from_train = sorted(set(names) - train_classes)
    missing_from_val = sorted(set(names) - val_classes)
    if missing_from_train or missing_from_val:
        details = []
        if missing_from_train:
            details.append("missing from train: " + ", ".join(missing_from_train))
        if missing_from_val:
            details.append("missing from val: " + ", ".join(missing_from_val))
        raise FileNotFoundError(
            f"The ImageNet-100 manifest {class_file} does not match "
            f"{full_root}: " + "; ".join(details)
        )

    return names


def _link_or_copy_class_folder(source_dir: Path, target_dir: Path) -> None:
    if target_dir.exists():
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if source_use_symlinks_value:
        try:
            os.symlink(source_dir.resolve(), target_dir, target_is_directory=True)
            return
        except OSError:
            pass
    shutil.copytree(source_dir, target_dir)


def ensure_imagenet100_imagefolder(root: str | Path) -> Path:
    target_root = Path(root).expanduser()
    candidates = [
        target_root,
        target_root.parent / "imagenet100",
        target_root.parent / "ImageNet100",
        target_root.parent / "imagenet-100",
        target_root.parent / "ImageNet-100",
    ]
    for candidate in candidates:
        if _has_matching_imagenet100_splits(candidate):
            return candidate
    target_root.mkdir(parents=True, exist_ok=True)
    try:
        if _download_imagenet100_from_huggingface(target_root):
            return target_root
    except Exception as error:
        print(f"[ImageNet-100] Auto-download failed: {error}")
    if not source_auto_build_imagenet100_value:
        raise FileNotFoundError(f"ImageNet-100 not found under {target_root}")
    full_candidates = [
        Path(source_full_imagenet_dir_value),
        target_root.parent / "imagenet",
        target_root.parent / "ImageNet",
        target_root.parent / "ILSVRC2012",
    ]
    full_root = next(
        (
            candidate
            for candidate in full_candidates
            if _has_full_imagenet_splits(candidate)
        ),
        None,
    )
    if full_root is None:
        raise FileNotFoundError(
            "Could not find, download, or build ImageNet-100. Set source_dataset_dir_value or source_full_imagenet_dir_value."
        )

    if target_root.resolve() == full_root.resolve():
        raise ValueError(
            "source_dataset_dir_value points to the full ImageNet root. "
            "Use a different empty target folder for ImageNet-100 so the full dataset is not modified."
        )

    class_names = _read_imagenet100_class_names(full_root)

    # Remove incomplete or mixed old exports before creating the exact 100-class subset.
    for split in (source_train_folder_value, source_val_folder_value):
        target_split = target_root / split
        if target_split.exists():
            shutil.rmtree(target_split)
        target_split.mkdir(parents=True, exist_ok=True)
        for class_name in class_names:
            _link_or_copy_class_folder(
                full_root / split / class_name,
                target_split / class_name,
            )

    if not _has_matching_imagenet100_splits(target_root):
        raise RuntimeError(
            "The constructed ImageNet-100 root does not contain exactly the same 100 class folders in train and val."
        )
    return target_root


def make_common_source_base_transform() -> T.Compose:
    """Create the mandatory ImageNet-100 base preprocessing used by every model.

    The shorter side is resized to 256 pixels with aspect ratio preserved, then
    the image is center-cropped to 224 x 224. All model-specific augmentations
    (SimCLR, AugSelf, RotNet, or supervised augmentation) are applied only AFTER
    this deterministic base preprocessing.
    """
    return T.Compose(
        [
            T.Resize(source_resize_size_value),
            T.CenterCrop(source_image_size_value),
        ]
    )


class ImageNet100BaseDataset(Dataset):
    """Return the shared deterministic 224 x 224 ImageNet-100 base image."""

    def __init__(self, root: str, split: str):
        prepared_root = ensure_imagenet100_imagefolder(root)
        dataset_root = prepared_root / split
        self.ds = torchvision.datasets.ImageFolder(
            root=str(dataset_root), transform=None
        )
        self.preprocess_raw = make_common_source_base_transform()

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        image, label = self.ds[idx]
        image = self.preprocess_raw(image.convert("RGB"))
        return TF.to_tensor(image), torch.tensor(label, dtype=torch.long)


class ImageNet100RandomOrientationEachFetch(Dataset):
    def __init__(self, root: str, train: bool):
        split = source_train_folder_value if train else source_val_folder_value
        self.base = ImageNet100BaseDataset(root, split)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_raw, label = self.base[idx]
        rot_label = int(torch.randint(0, 4, (1,)).item())
        x_raw = rotate_chw(x_raw, ANGLES[rot_label])
        return (
            normalize_imagenet(x_raw),
            x_raw,
            label,
            torch.tensor(rot_label, dtype=torch.long),
        )


class ImageNet100UprightDataset(Dataset):
    def __init__(self, root: str, train: bool):
        split = source_train_folder_value if train else source_val_folder_value
        self.base = ImageNet100BaseDataset(root, split)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_raw, label = self.base[idx]
        return (
            normalize_imagenet(x_raw),
            x_raw,
            label,
            torch.tensor(0, dtype=torch.long),
        )


class PathwayPretrainDatasetRandomRot(Dataset):
    def __init__(self, base_randrot: Dataset, color_crop_frac: float):
        self.base = base_randrot
        self.color_crop_frac = color_crop_frac

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_norm, x_raw, _label, rot_label = self.base[idx]
        color_label = hue12_label_from_image(x_raw, self.color_crop_frac)
        return x_norm, torch.tensor(color_label, dtype=torch.long), rot_label


class SSLUprightDataset(Dataset):
    def __init__(self, base_upright: Dataset):
        self.base = base_upright

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_norm, _x_raw, label, _rot = self.base[idx]
        return x_norm, label


class LinearEvalDataset(Dataset):
    def __init__(self, base_dataset: Dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        if isinstance(item, tuple) and len(item) == 4:
            x_norm, _x_raw, label, _rot = item
            return x_norm, label
        return item


# ----------------------------
# Heads / Projectors
# ----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------
# Pathway models
# ----------------------------
class ColorPathway(nn.Module):
    """
    12-class color classification on penultimate features.
    """

    def __init__(self, feat_dim: int = 512):
        super().__init__()

        self.encoder = make_resnet18_encoder()
        self.head = MLP(feat_dim, 12)

    def forward(self, x):
        feats = self.encoder(x)
        logits = self.head(feats)

        return logits, feats


class OrientPathway(nn.Module):
    """
    4-class orientation classification on penultimate features.
    """

    def __init__(self, feat_dim: int = 512):
        super().__init__()

        self.encoder = make_resnet18_encoder()
        self.head = MLP(feat_dim, 4)

    def forward(self, x):
        feats = self.encoder(x)
        logits = self.head(feats)

        return logits, feats


# ----------------------------
# Contrastive loss
# ----------------------------
def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2):
    """Compute the symmetric paired-batch N x N contrastive loss.

    This helper is used for the SimCLR component of SimCLR+BioCLR hybrid models.
    z1 and z2 are the two augmented student-view batches. Matching minibatch
    indices are positives, and nonmatching indices on the opposite side are negatives.
    """
    z1 = F.normalize(z1, dim=1)  # Normalize the first projected embedding batch.
    z2 = F.normalize(z2, dim=1)  # Normalize the second projected embedding batch.

    batch_size = z1.size(
        0
    )  # Store the number of paired examples in each embedding batch.
    if batch_size != z2.size(
        0
    ):  # Check that both paired batches have the same number of examples.
        raise ValueError(
            "Paired-batch contrastive loss requires both embedding batches to have the same batch size."
        )  # Stop when paired positives cannot be formed.

    logits_12 = (
        (z1 @ z2.T) / temperature
    )  # Compute similarities from batch-one anchors to batch-two candidates.
    logits_21 = (
        (z2 @ z1.T) / temperature
    )  # Compute similarities from batch-two anchors to batch-one candidates.

    labels = torch.arange(
        batch_size, device=z1.device
    )  # Match each anchor to the candidate with the same minibatch index.

    loss_12 = F.cross_entropy(
        logits_12, labels
    )  # Compute the batch-one-to-batch-two contrastive classification loss.
    loss_21 = F.cross_entropy(
        logits_21, labels
    )  # Compute the batch-two-to-batch-one contrastive classification loss.

    return 0.5 * (loss_12 + loss_21)  # Average both paired-batch directions.


def bioclr_distill_instance_nt_xent(
    student_z: torch.Tensor,
    teacher_z: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Compute BioCLR NT-Xent with teacher distillation as the positive
    and different-image student representations as the negatives.

    For student anchor i:
        positive:  student(x_i) <-> teacher(x_i)
        negatives: student(x_i) <-> student(x_j), for every j != i

    Teacher representations from other images are NOT used as negatives.
    No second augmented student view is required.
    """
    student_z = F.normalize(
        student_z, dim=1
    )  # Normalize student representations so dot products are cosine similarities.
    teacher_z = F.normalize(
        teacher_z, dim=1
    )  # Normalize teacher targets so dot products are cosine similarities.

    batch_size = student_z.size(0)

    if batch_size != teacher_z.size(0):
        raise ValueError(
            "BioCLR distillation-instance NT-Xent requires student and teacher "
            "batches to have the same batch size."
        )

    if batch_size < 2:
        raise ValueError(
            "BioCLR distillation-instance NT-Xent requires at least two images "
            "so different-image negatives can be formed."
        )

    positive_logits = (
        torch.sum(student_z * teacher_z, dim=1, keepdim=True) / temperature
    )

    student_similarity = (student_z @ student_z.T) / temperature

    negative_mask = ~torch.eye(
        batch_size,
        dtype=torch.bool,
        device=student_z.device,
    )

    negative_logits = student_similarity[negative_mask].view(
        batch_size,
        batch_size - 1,
    )

    logits = torch.cat(
        [positive_logits, negative_logits],
        dim=1,
    )

    labels = torch.zeros(
        batch_size,
        dtype=torch.long,
        device=student_z.device,
    )

    return F.cross_entropy(logits, labels)


def simclr_nt_xent(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Compute the original SimCLR 2N NT-Xent loss over the combined augmented-view batch."""
    z1 = F.normalize(
        z1, dim=1
    )  # Normalize projected embeddings from augmented view one.
    z2 = F.normalize(
        z2, dim=1
    )  # Normalize projected embeddings from augmented view two.

    batch_size = z1.size(0)  # Store the number of images in the minibatch.
    if batch_size != z2.size(
        0
    ):  # Check that both augmented-view batches have the same size.
        raise ValueError(
            "SimCLR NT-Xent requires both augmented-view batches to have the same batch size."
        )  # Stop if the positive-pair structure is invalid.

    embeddings = torch.cat(
        [z1, z2], dim=0
    )  # Combine both augmented-view batches into one 2N batch.
    logits = (
        embeddings @ embeddings.T
    ) / temperature  # Compute all pairwise similarity logits in the combined batch.

    num_embeddings = logits.size(
        0
    )  # Store the combined batch size, which should be 2N.
    diagonal_mask = torch.eye(
        num_embeddings, dtype=torch.bool, device=logits.device
    )  # Identify each anchor's self-similarity entry.
    logits = logits.masked_fill(
        diagonal_mask, float("-inf")
    )  # Remove the anchor itself from each denominator.

    labels = torch.arange(
        num_embeddings, device=logits.device
    )  # Create one label per anchor in the combined batch.
    labels = (
        (labels + batch_size) % num_embeddings
    )  # Map each view-one anchor to view two and each view-two anchor to view one.

    return F.cross_entropy(
        logits, labels
    )  # Compute the original SimCLR 2N-way NT-Xent loss.


# ============================================================
# Stage 1A: Train COLOR pathway with Adam
# ============================================================
# Removed unused validation-related helper: eval_color_acc


def train_color_pathway_earlystop(
    color_model: ColorPathway,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    print_every: int = 10,
    checkpoint_path: Path | None = None,
    reuse_saved_models: bool = reuse_saved_models_value,
):
    """Train the color pathway, or restore the saved teacher when reuse is enabled.

    The function name and optional val_loader/patience arguments are kept only for backward
    compatibility with existing stage scripts.
    """
    if checkpoint_path is None:
        checkpoint_path = Path(checkpoint_dir_value) / "color_teacher_final.pt"

    if reuse_saved_models and checkpoint_path.exists():
        checkpoint = load_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            label="saved color teacher",
        )
        color_model.load_state_dict(checkpoint["model_state_dict"])
        color_model.to(device)
        print(
            f"[Color-12] Reusing saved teacher; skipped retraining: {checkpoint_path}"
        )
        return

    color_model.to(device)

    optimizer = torch.optim.Adam(
        color_model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    for epoch in range(1, max_epochs + 1):
        color_model.train()
        total_ce = 0.0
        total_acc = 0.0
        n = 0

        for x, color12, _rot_label in train_loader:
            x = x.to(device, non_blocking=True)
            color12 = color12.to(device, non_blocking=True)
            logits, _ = color_model(x)
            loss = F.cross_entropy(logits, color12)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = x.size(0)
            total_ce += loss.item() * batch_size
            total_acc += (
                logits.argmax(dim=1) == color12
            ).float().mean().item() * batch_size
            n += batch_size

        scheduler.step()
        train_ce = total_ce / max(1, n)
        train_acc = total_acc / max(1, n)

        if epoch == 1 or epoch % print_every == 0 or epoch == max_epochs:
            print(
                f"[Color-12 | random-rot | fixed-epoch no-val] Epoch {epoch:03d}/{max_epochs:03d} | "
                f"train_ce={train_ce:.4f} | train_acc={train_acc:.3f} | "
                f"lr={optimizer.param_groups[0]['lr']:.6f} | weight_decay={weight_decay:.1e}"
            )

    print(
        f"[Color-12 | random-rot | fixed-epoch no-val] Kept FINAL checkpoint after epoch {max_epochs:03d}."
    )


# ============================================================
# Stage 1B: Train ORIENTATION pathway with Adam
# ============================================================
# Removed unused validation-related helper: eval_orient_acc


def train_orient_pathway_earlystop(
    orient_model: OrientPathway,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    print_every: int = 10,
    checkpoint_path: Path | None = None,
    reuse_saved_models: bool = reuse_saved_models_value,
):
    """Train the orientation pathway, or restore the saved teacher when reuse is enabled.

    The function name and optional val_loader/patience arguments are kept only for backward
    compatibility with existing stage scripts.
    """
    if checkpoint_path is None:
        checkpoint_path = Path(checkpoint_dir_value) / "orientation_teacher_final.pt"

    if reuse_saved_models and checkpoint_path.exists():
        checkpoint = load_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            label="saved orientation teacher",
        )
        orient_model.load_state_dict(checkpoint["model_state_dict"])
        orient_model.to(device)
        print(
            f"[Orient] Reusing saved teacher; skipped retraining: {checkpoint_path}"
        )
        return

    orient_model.to(device)

    optimizer = torch.optim.Adam(
        orient_model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    for epoch in range(1, max_epochs + 1):
        orient_model.train()
        total_ce = 0.0
        total_acc = 0.0
        n = 0

        for x, _color12, rot_label in train_loader:
            x = x.to(device, non_blocking=True)
            rot_label = rot_label.to(device, non_blocking=True)
            logits, _ = orient_model(x)
            loss = F.cross_entropy(logits, rot_label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = x.size(0)
            total_ce += loss.item() * batch_size
            total_acc += (
                logits.argmax(dim=1) == rot_label
            ).float().mean().item() * batch_size
            n += batch_size

        scheduler.step()
        train_ce = total_ce / max(1, n)
        train_acc = total_acc / max(1, n)

        if epoch == 1 or epoch % print_every == 0 or epoch == max_epochs:
            print(
                f"[Orient | random-rot | fixed-epoch no-val] Epoch {epoch:03d}/{max_epochs:03d} | "
                f"train_ce={train_ce:.4f} | train_acc={train_acc:.3f} | "
                f"lr={optimizer.param_groups[0]['lr']:.6f} | weight_decay={weight_decay:.1e}"
            )

    print(
        f"[Orient | random-rot | fixed-epoch no-val] Kept FINAL checkpoint after epoch {max_epochs:03d}."
    )


# ============================================================
# Stage 2: SSL training with Adam
# ============================================================
# Removed unused validation-related helper: eval_ssl_loss


def train_ssl_backbone_final_encoder(
    student_enc: nn.Module,
    proj_s: nn.Module,
    color_teacher_enc: nn.Module,
    proj_c: nn.Module,
    orient_teacher_enc: nn.Module,
    proj_o: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    epochs: int = 400,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    temperature: float = 0.2,
    print_every: int = 10,
):
    """Train the full BioCLR-alone student for fixed epochs with no validation and no early stopping."""
    student_enc.to(device)
    proj_s.to(device)
    proj_c.to(device)
    proj_o.to(device)
    color_teacher_enc.to(device)
    orient_teacher_enc.to(device)
    color_teacher_enc.eval()
    orient_teacher_enc.eval()

    for parameter in color_teacher_enc.parameters():
        parameter.requires_grad = False
    for parameter in orient_teacher_enc.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.Adam(
        list(student_enc.parameters())
        + list(proj_s.parameters())
        + list(proj_c.parameters())
        + list(proj_o.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    final_train_loss = float("nan")
    for epoch in range(1, epochs + 1):
        student_enc.train()
        proj_s.train()
        proj_c.train()
        proj_o.train()
        total_loss = 0.0
        example_count = 0

        for images, _unused_labels in train_loader:
            images = images.to(device, non_blocking=True)
            with torch.no_grad():
                color_features = color_teacher_enc(images)
                orientation_features = orient_teacher_enc(images)
            color_targets = proj_c(color_features)
            orientation_targets = proj_o(orientation_features)
            student_embeddings = proj_s(student_enc(images))
            loss = bioclr_distill_instance_nt_xent(
                student_embeddings, color_targets, temperature=temperature
            ) + bioclr_distill_instance_nt_xent(
                student_embeddings, orientation_targets, temperature=temperature
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            example_count += batch_size

        scheduler.step()
        final_train_loss = total_loss / max(1, example_count)
        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            print(
                f"[SSL | upright | fixed-epoch no-val] Epoch {epoch:03d}/{epochs:03d} | "
                f"train_loss={final_train_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.6f} | weight_decay={weight_decay:.1e}"
            )

    print(
        f"[SSL | upright | fixed-epoch no-val] Kept FINAL student encoder after epoch {epochs:03d} (final_train_loss={final_train_loss:.4f})."
    )


# ============================================================
# Stage 3: Frozen linear evaluation with Adam
# ============================================================
def linear_eval_upright_train_test_fixed_epoch(
    student_enc: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    test_loader: DataLoader,
    device: str,
    feat_dim: int,
    num_classes: int = 100,
    max_epochs: int = 400,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 50,
    print_every: int = 10,
    checkpoint_path: Path | None = None,
    reuse_saved_models: bool = reuse_saved_models_value,
    save_models: bool = save_models_value,
):
    """Train a frozen linear classifier for a fixed number of epochs and evaluate the final epoch.

    The old function name/signature is kept for compatibility. val_loader and patience are ignored.
    """
    student_enc.to(device)
    student_enc.eval()
    for p in student_enc.parameters():
        p.requires_grad = False

    clf = nn.Linear(feat_dim, num_classes).to(device)

    @torch.no_grad()
    def eval_acc(loader):
        student_enc.eval()
        clf.eval()
        correct = 0
        total = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            feats = student_enc(x)
            logits = clf(feats)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        return correct / max(1, total)

    expected_linear_input_protocol = (
        "upright_resize256_centercrop224_imagenet_normalized_no_augmentation"
    )

    if checkpoint_path is not None and reuse_saved_models and checkpoint_path.exists():
        checkpoint = load_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            label="fixed-epoch ImageNet-100 frozen linear classifier",
        )
        if checkpoint.get("linear_train_input_protocol") == expected_linear_input_protocol:
            clf.load_state_dict(checkpoint["classifier_state_dict"])
            test_acc = eval_acc(test_loader)
            print(
                f"[Linear Eval | upright no-augmentation | fixed-epoch no-val] "
                f"Loaded classifier test_acc={test_acc:.3f}"
            )
            return test_acc
        print(
            "[Linear Eval] Existing classifier was trained with an older/unknown "
            "input protocol; retraining on deterministic upright ImageNet-100 images."
        )
        del checkpoint

    optimizer = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    for epoch in range(1, max_epochs + 1):
        clf.train()
        total_loss = 0.0
        n = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                feats = student_enc(x)
            logits = clf(feats)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            n += batch_size
        scheduler.step()
        if epoch == 1 or epoch % print_every == 0 or epoch == max_epochs:
            print(
                f"[Linear Eval | fixed-epoch no-val] Epoch {epoch:03d}/{max_epochs:03d} | "
                f"train_loss={total_loss / max(1, n):.4f} | lr={optimizer.param_groups[0]['lr']:.6f} | weight_decay={weight_decay:.1e}"
            )

    if checkpoint_path is not None and save_models:
        save_checkpoint(
            checkpoint_path=checkpoint_path,
            payload={
                "dataset": source_dataset_name_value,
                "stage": "fixed_epoch_frozen_linear_evaluation",
                "classifier_state_dict": {
                    k: v.detach().cpu().clone() for k, v in clf.state_dict().items()
                },
                "final_epoch": max_epochs,
                "feat_dim": feat_dim,
                "num_classes": num_classes,
                "linear_train_input_protocol": expected_linear_input_protocol,
                "protocol": "no_validation_no_early_stopping",
            },
            label="fixed-epoch ImageNet-100 frozen linear classifier",
        )

    test_acc = eval_acc(test_loader)
    print(f"[Linear Eval | fixed-epoch no-val] Final test_acc={test_acc:.3f}")
    return test_acc


# Backward-compatible alias for older stage scripts. This alias still uses fixed epochs, no validation, and no early stopping.
linear_eval_upright_train_val_test_earlystop = (
    linear_eval_upright_train_test_fixed_epoch
)


# ----------------------------
# Config + main
# ----------------------------
@dataclass
class Config:
    root: str = source_dataset_dir_value
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    val_fraction: float = val_fraction_value

    # Center crop fraction for average-color label
    color_crop_frac: float = color_crop_frac_value

    # loaders
    batch_pathways: int = batch_pathways_value
    batch_ssl: int = batch_ssl_value
    batch_linear: int = batch_linear_value

    # dims
    feat_dim: int = feat_dim_value
    proj_dim: int = proj_dim_value

    # ImageNet-100 classes
    num_classes: int = num_source_classes_value

    # epochs
    max_ep_color: int = max_ep_color_value
    max_ep_orient: int = max_ep_orient_value
    ep_ssl: int = ep_ssl_value
    ep_linear_max: int = ep_linear_max_value

    # Adam learning rates
    lr_color: float = lr_color_value
    lr_orient: float = lr_orient_value
    lr_ssl: float = lr_ssl_value
    lr_linear: float = lr_linear_value

    # Weight decay
    weight_decay_color: float = weight_decay_color_value
    weight_decay_orient: float = weight_decay_orient_value
    weight_decay_ssl: float = weight_decay_ssl_value
    weight_decay_linear: float = weight_decay_linear_value

    temperature: float = Temperature_bioCLR_value

    # fixed-epoch training
    patience_color: int = patience_color_value
    patience_orient: int = patience_orient_value
    patience_linear: int = patience_linear_value

    # logging
    print_every_pathways: int = print_every_pathways_value
    print_every_ssl: int = print_every_ssl_value
    print_every_linear: int = print_every_linear_value

    # loader workers
    num_workers: int = num_workers_value
    pin_memory: bool = pin_memory_value

    # checkpoint behavior
    checkpoint_dir: str = checkpoint_dir_value
    reuse_saved_models: bool = reuse_saved_models_value
    save_models: bool = save_models_value


# ============================================================
# Utilities used by the staged notebook workflow
# ============================================================
def get_checkpoint_paths(cfg: Config) -> dict[str, Path]:
    """Return all checkpoint paths used across the staged notebooks."""
    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return {
        "directory": checkpoint_dir,
        "split": checkpoint_dir / "imagenet100_train_all_no_val_split.pt",
        "color_teacher": checkpoint_dir / "color_teacher_final.pt",
        "orientation_teacher": checkpoint_dir / "orientation_teacher_final.pt",
        "teacher_metrics": checkpoint_dir / "teacher_test_metrics.pt",
        "student": checkpoint_dir / "bioclr_student_final.pt",
        "linear_classifier": checkpoint_dir / "imagenet100_linear_classifier_final.pt",
    }


def require_checkpoint(checkpoint_path: Path, stage_label: str) -> None:
    """Stop with a clear instruction if a required earlier-stage checkpoint is missing."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing {stage_label} checkpoint: {checkpoint_path}. "
            f"Run the earlier notebook stage first."
        )


class ImageNet100UprightColorTeacherTestDataset(Dataset):
    """Held-out upright ImageNet-100 validation images with center-crop hue-bin labels."""

    def __init__(self, root: str, color_crop_frac: float):
        self.base = ImageNet100UprightDataset(root=root, train=False)
        self.color_crop_frac = color_crop_frac

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_norm, x_raw, _label, _rot = self.base[idx]
        return x_norm, torch.tensor(
            hue12_label_from_image(x_raw, self.color_crop_frac), dtype=torch.long
        )


class ImageNet100AllRotationsOrientationTestDataset(Dataset):
    """Held-out ImageNet-100 validation images evaluated once at every right-angle rotation."""

    def __init__(self, root: str):
        self.base = ImageNet100BaseDataset(root=root, split=source_val_folder_value)

    def __len__(self):
        return len(self.base) * len(ANGLES)

    def __getitem__(self, idx):
        image_idx = idx // len(ANGLES)
        rot_label = idx % len(ANGLES)
        x_raw, _label = self.base[image_idx]
        x_rotated = rotate_chw(x_raw, ANGLES[rot_label])
        return normalize_imagenet(x_rotated), torch.tensor(rot_label, dtype=torch.long)


@torch.no_grad()
def evaluate_teacher_classifier(
    teacher_model: nn.Module,
    loader: DataLoader,
    device: str,
    num_classes: int,
) -> dict[str, object]:
    """Return accuracy, balanced accuracy, class supports, and a confusion matrix."""
    teacher_model.to(device)
    teacher_model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, _features = teacher_model(x)
        predictions = logits.argmax(dim=1).cpu()
        targets = y.cpu()

        for target, prediction in zip(targets, predictions):
            confusion[int(target), int(prediction)] += 1

    support = confusion.sum(dim=1)
    correct_by_class = confusion.diag()
    valid_classes = support > 0
    per_class_accuracy = torch.zeros(num_classes, dtype=torch.float32)
    per_class_accuracy[valid_classes] = (
        correct_by_class[valid_classes].float() / support[valid_classes].float()
    )
    total = int(confusion.sum().item())
    accuracy = float(confusion.diag().sum().item() / max(1, total))
    balanced_accuracy = float(per_class_accuracy[valid_classes].mean().item())

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "support": support,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion,
    }


# ============================================================
# Additional ImageNet-100 Baselines and Ablations
# ============================================================


@dataclass(frozen=True)
class ConditionSpec:
    """Describe which SSL signals and SimCLR augmentations train one student representation."""

    key: str  # Store a filename-safe identifier for saved checkpoints.
    label: str  # Store a readable model label for output and paper tables.
    use_simclr: bool  # Indicate whether two-view SimCLR is included.
    use_color: bool  # Indicate whether the saved color teacher is included.
    use_orient: bool  # Indicate whether the saved orientation teacher is included.
    simclr_use_color_jitter_grayscale: bool = True  # Keep SimCLR color jitter and random grayscale unless this ablation disables them.
    simclr_use_horizontal_flip: bool = (
        True  # Keep SimCLR random horizontal flipping unless this ablation disables it.
    )
    method: str = "bioclr_simclr"  # Route special comparison baselines without changing existing condition semantics.


CONDITIONS = {  # Define each trained model needed for the paper comparison.
    "color_only_bioclr": ConditionSpec(
        "color_only_bioclr", "BioCLR (color only)", False, True, False
    ),  # Test color-teacher signals alone without SimCLR augmentations.
    "orientation_only_bioclr": ConditionSpec(
        "orientation_only_bioclr", "BioCLR (orientation only)", False, False, True
    ),  # Test orientation-teacher signals alone without SimCLR augmentations.
    "full_bioclr": ConditionSpec(
        "full_bioclr", "BioCLR (color + orientation)", False, True, True
    ),  # Train the full bioCLR-alone student in Stage 02, using color and orientation teachers.
    "simclr": ConditionSpec(
        "simclr", "SimCLR", True, False, False
    ),  # Provide the standard SimCLR baseline without random rotation.
    "simclr_no_color_jitter_grayscale": ConditionSpec(
        "simclr_no_color_jitter_grayscale",
        "SimCLR no color jitter/grayscale",
        True,
        False,
        False,
        False,
        True,
    ),  # Test SimCLR without color jitter and without random grayscale.
    "simclr_no_horizontal_flip": ConditionSpec(
        "simclr_no_horizontal_flip",
        "SimCLR no horizontal flip",
        True,
        False,
        False,
        True,
        False,
    ),  # Test SimCLR without random horizontal flipping.
    "simclr_plus_color": ConditionSpec(
        "simclr_plus_color", "SimCLR + BioCLR (color only)", True, True, False
    ),  # Test color guidance added to standard SimCLR.
    "simclr_plus_orientation": ConditionSpec(
        "simclr_plus_orientation", "SimCLR + BioCLR (orientation only)", True, False, True
    ),  # Test orientation guidance added to standard SimCLR.
    "simclr_plus_color_orientation": ConditionSpec(
        "simclr_plus_color_orientation",
        "SimCLR + BioCLR (color + orientation)",
        True,
        True,
        True,
    ),  # Test the full standard-SimCLR hybrid model.
    "augself_color_orientation": ConditionSpec(
        "augself_color_orientation",
        "SimCLR + AugSelf (color + orientation)",
        True,
        False,
        False,
        method="augself_color_orientation",
    ),  # Compare against SimCLR+AugSelf using color-jitter differences plus relative right-angle rotation.
    "rotnet_color_orientation": ConditionSpec(
        "rotnet_color_orientation",
        "SimCLR + RotNet (color + orientation)",
        True,
        False,
        False,
        method="rotnet_color_orientation",
    ),  # Compare SimCLR plus direct absolute color and one-random-rotation-per-fetch prediction in one shared encoder.
}  # Finish objective-condition definitions.


@dataclass
class BaselineConfig:
    """Store fixed settings shared across new baseline and ablation models."""

    root: str = (
        source_dataset_dir_value  # Store or retrieve ImageNet-100 under this folder.
    )
    device: str = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )  # Use GPU when PyTorch detects one.
    teacher_checkpoint_dir: str = (
        teacher_checkpoint_dir_value  # Load saved split and teachers from Stage 1.
    )
    baseline_checkpoint_dir: str = (
        baseline_checkpoint_dir_value  # Save all newly trained baselines separately.
    )
    batch_ssl: int = batch_ssl_value  # Set SSL minibatch size.
    batch_linear: int = batch_linear_value  # Set frozen-linear minibatch size.
    feat_dim: int = feat_dim_value  # Set encoder feature dimension.
    proj_dim: int = proj_dim_value  # Set projection output dimension.
    num_classes: int = (
        num_source_classes_value  # Set ImageNet-100 downstream class count.
    )
    ep_ssl: int = ep_ssl_value  # Set SSL pretraining epochs.
    ep_linear_max: int = ep_linear_max_value  # Set fixed linear-probe epochs.
    lr_ssl: float = lr_ssl_value  # Set SSL learning rate.
    lr_linear: float = lr_linear_value  # Set linear-probe learning rate.
    weight_decay_ssl: float = weight_decay_ssl_value  # Set SSL weight decay.
    weight_decay_linear: float = (
        weight_decay_linear_value  # Set linear-probe weight decay.
    )
    temperature_bioclr: float = (
        Temperature_bioCLR_value  # Set teacher-guided contrastive temperature.
    )
    temperature_simclr: float = (
        Temperature_SimCLR_value  # Set SimCLR contrastive temperature.
    )
    patience_linear: int = (
        patience_linear_value  # Unused compatibility field; no early stopping is used.
    )
    print_every_ssl: int = print_every_ssl_value  # Set SSL logging interval.
    print_every_linear: int = (
        print_every_linear_value  # Set linear-evaluation logging interval.
    )
    num_workers: int = num_workers_value  # Set data-loader worker count.
    pin_memory: bool = pin_memory_value  # Set pinned-memory data loading.
    lambda_simclr: float = lambda_simclr_value  # Set SimCLR loss weight.
    lambda_color: float = lambda_color_value  # Set color bioCLR loss weight.
    lambda_orient: float = lambda_orient_value  # Set orientation bioCLR loss weight.
    lambda_augself_color: float = lambda_augself_color_value
    lambda_augself_orient: float = lambda_augself_orient_value
    lambda_rotnet_color: float = lambda_rotnet_color_value
    lambda_rotnet_orient: float = lambda_rotnet_orient_value
    augself_rotation_probability: float = augself_rotation_probability_value
    augself_predictor_hidden: int = augself_predictor_hidden_value
    color_crop_frac: float = color_crop_frac_value
    use_shared_student_projector: bool = use_shared_student_projector_value  # Share the student projection head across SimCLR and bioCLR losses.
    reuse_saved_models: bool = (
        reuse_saved_models_value  # Follow the top-level checkpoint reuse setting.
    )
    save_models: bool = (
        save_models_value  # Follow the top-level checkpoint saving setting.
    )


def get_baseline_paths(cfg: BaselineConfig) -> dict[str, object]:
    """Return the Stage 1 prerequisite paths and all new output paths."""
    teacher_dir = Path(
        cfg.teacher_checkpoint_dir
    )  # Define the folder holding the trained teachers and shared split.
    baseline_dir = Path(
        cfg.baseline_checkpoint_dir
    )  # Define the folder holding new model checkpoints.
    baseline_dir.mkdir(
        parents=True, exist_ok=True
    )  # Create the output folder before saving models.
    paths: dict[str, object] = {  # Begin the shared path dictionary.
        "teacher_dir": teacher_dir,  # Store the Stage 1 checkpoint folder.
        "baseline_dir": baseline_dir,  # Store the new baseline checkpoint folder.
        "split": teacher_dir
        / "imagenet100_train_all_no_val_split.pt",  # Reuse exactly the original data split.
        "color_teacher": teacher_dir
        / "color_teacher_final.pt",  # Reuse the saved color teacher.
        "orientation_teacher": teacher_dir
        / "orientation_teacher_final.pt",  # Reuse the saved orientation teacher.
        "supervised_pretrained": baseline_dir
        / "supervised_imagenet100_pretrained_standard_augmentation_final.pt",  # Save the standard-augmentation supervised encoder.
        "supervised_pretrained_no_augmentation": baseline_dir
        / "supervised_imagenet100_pretrained_no_augmentation_final.pt",  # Save the no-augmentation supervised encoder.
        "untrained_summary": baseline_dir
        / "untrained_backbone_summary.pt",  # Save random-feature control results.
    }  # Finish fixed path entries.
    for spec in CONDITIONS.values():  # Visit every trainable condition.
        paths[f"{spec.key}_student"] = (
            baseline_dir / f"{spec.key}_student_final.pt"
        )  # Save the final-epoch SSL representation checkpoint.
        paths[f"{spec.key}_linear"] = (
            baseline_dir / f"{spec.key}_imagenet100_linear_classifier_final.pt"
        )  # Save one downstream head.
    return paths  # Return all paths used by the stage scripts.


def make_simclr_transform(
    use_color_jitter_grayscale: bool = True,
    use_horizontal_flip: bool = True,
) -> T.Compose:
    """Build the SimCLR stochastic-view pipeline applied after common base preprocessing.

    After Resize(256) -> CenterCrop(224), SimCLR-family views use:
      - RandomResizedCrop(224), area scale 0.08-1.00 and ratio 3/4-4/3
      - RandomHorizontalFlip(p=0.5)
      - strong color distortion with strength s=1.0, applied with p=0.8
      - RandomGrayscale(p=0.2)
      - Gaussian blur applied with p=0.5 and sigma 0.1-2.0

    Existing ablations remain narrowly defined:
      - ``use_color_jitter_grayscale=False`` removes only color jitter and
        grayscale; it keeps crop, optional flip, and Gaussian blur.
      - ``use_horizontal_flip=False`` removes only horizontal flipping.
    """
    transform_steps = [
        T.RandomResizedCrop(
            source_image_size_value,
            scale=(simclr_crop_scale_min_value, 1.0),
            ratio=(
                simclr_crop_ratio_min_value,
                simclr_crop_ratio_max_value,
            ),
        )
    ]

    if use_horizontal_flip:
        transform_steps.append(T.RandomHorizontalFlip(p=0.5))

    if use_color_jitter_grayscale:
        strength = simclr_color_jitter_strength_value
        transform_steps.append(
            T.RandomApply(
                [
                    T.ColorJitter(
                        brightness=0.8 * strength,
                        contrast=0.8 * strength,
                        saturation=0.8 * strength,
                        hue=0.2 * strength,
                    )
                ],
                p=simclr_color_jitter_probability_value,
            )
        )
        transform_steps.append(T.RandomGrayscale(p=simclr_grayscale_probability_value))

    blur_kernel_size = max(3, int(round(0.10 * source_image_size_value)))
    if blur_kernel_size % 2 == 0:
        blur_kernel_size += 1

    transform_steps.append(
        T.RandomApply(
            [
                T.GaussianBlur(
                    kernel_size=blur_kernel_size,
                    sigma=(
                        simclr_gaussian_blur_sigma_min_value,
                        simclr_gaussian_blur_sigma_max_value,
                    ),
                )
            ],
            p=simclr_gaussian_blur_probability_value,
        )
    )

    return T.Compose(transform_steps)


def make_full_network_input_transform() -> T.Compose:
    """Backward-compatible alias for the common ImageNet-100 base preprocessing."""
    return make_common_source_base_transform()


class ImageNet100ObjectiveDataset(Dataset):
    """Return two SimCLR views and one deterministic upright teacher-alignment input."""

    def __init__(
        self,
        root: str,
        train: bool,
        use_simclr: bool,
        simclr_use_color_jitter_grayscale: bool = True,
        simclr_use_horizontal_flip: bool = True,
    ):
        split = source_train_folder_value if train else source_val_folder_value
        prepared_root = ensure_imagenet100_imagefolder(root)
        self.ds = torchvision.datasets.ImageFolder(
            root=str(prepared_root / split), transform=None
        )
        self.use_simclr = use_simclr
        # Every condition starts from the same deterministic 224 x 224 base image.
        self.base_transform = make_common_source_base_transform()
        self.simclr_transform = (
            make_simclr_transform(
                use_color_jitter_grayscale=simclr_use_color_jitter_grayscale,
                use_horizontal_flip=simclr_use_horizontal_flip,
            )
            if use_simclr
            else None
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        image, label = self.ds[idx]
        base_image = self.base_transform(image.convert("RGB"))
        # BioCLR receives the entire common 224 x 224 base image. The center
        # 60% x 60% region is used only to construct the color-teacher label.
        upright = normalize_imagenet(TF.to_tensor(base_image))
        if self.use_simclr:
            # SimCLR stochastic augmentation is applied AFTER the common base crop.
            view_one = normalize_imagenet(TF.to_tensor(self.simclr_transform(base_image)))
            view_two = normalize_imagenet(TF.to_tensor(self.simclr_transform(base_image)))
        else:
            view_one = upright
            view_two = upright
        return view_one, view_two, upright, torch.tensor(label, dtype=torch.long)


def build_objective_loaders(
    spec: ConditionSpec, cfg: BaselineConfig, paths: dict[str, object]
) -> DataLoader:
    """Construct the SSL training loader using all ImageNet-100 training examples and no validation set."""
    full_dataset = ImageNet100ObjectiveDataset(
        cfg.root,
        train=True,
        use_simclr=spec.use_simclr,
        simclr_use_color_jitter_grayscale=spec.simclr_use_color_jitter_grayscale,
        simclr_use_horizontal_flip=spec.simclr_use_horizontal_flip,
    )
    train_loader = DataLoader(
        full_dataset,
        batch_size=cfg.batch_ssl,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    print(f"[{spec.label}] SSL TRAIN={len(full_dataset)} | VAL=0")
    return train_loader


def build_linear_loaders(
    cfg: BaselineConfig, paths: dict[str, object]
) -> tuple[DataLoader, DataLoader]:
    """Construct deterministic upright ImageNet-100 train/test loaders with no augmentation."""
    # Frozen-linear evaluation must not reuse the supervised-pretraining augmentation.
    # Both classifier training and testing use the same deterministic source preprocessing:
    # Resize(shorter side=256) -> CenterCrop(224) -> ToTensor -> ImageNet normalization.
    train_dataset = LinearEvalDataset(
        ImageNet100UprightDataset(root=cfg.root, train=True)
    )
    test_dataset = LinearEvalDataset(
        ImageNet100UprightDataset(root=cfg.root, train=False)
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_linear,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_linear,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    print(
        f"[Linear Evaluation | upright no-augmentation | fixed-epoch no-val] TRAIN={len(train_dataset)} | VAL=0 | TEST={len(test_dataset)}"
    )
    return train_loader, test_loader


def load_required_teachers(
    spec: ConditionSpec, cfg: BaselineConfig, paths: dict[str, object]
) -> tuple[nn.Module | None, nn.Module | None]:
    """Load only the specialized teacher encoders required by one objective condition."""
    color_encoder = None  # Begin without a color teacher.
    orient_encoder = None  # Begin without an orientation teacher.
    if spec.use_color:  # Load color features only for conditions that require them.
        require_checkpoint(
            paths["color_teacher"], "color teacher"
        )  # Require the trained color teacher.
        color_model = ColorPathway(
            feat_dim=cfg.feat_dim
        )  # Recreate the color-teacher network.
        color_checkpoint = load_checkpoint(
            paths["color_teacher"], cfg.device, "color teacher"
        )  # Load saved color weights.
        color_model.load_state_dict(
            color_checkpoint["model_state_dict"]
        )  # Restore the color-teacher network.
        color_encoder = (
            color_model.encoder
        )  # Retain its encoder as the specialized signal source.
    if (
        spec.use_orient
    ):  # Load orientation features only for conditions that require them.
        require_checkpoint(
            paths["orientation_teacher"], "orientation teacher"
        )  # Require the trained orientation teacher.
        orient_model = OrientPathway(
            feat_dim=cfg.feat_dim
        )  # Recreate the orientation-teacher network.
        orient_checkpoint = load_checkpoint(
            paths["orientation_teacher"], cfg.device, "orientation teacher"
        )  # Load saved orientation weights.
        orient_model.load_state_dict(
            orient_checkpoint["model_state_dict"]
        )  # Restore the orientation-teacher network.
        orient_encoder = (
            orient_model.encoder
        )  # Retain its encoder as the specialized signal source.
    return color_encoder, orient_encoder  # Return only the needed teacher encoders.


def create_condition_modules(
    spec: ConditionSpec, cfg: BaselineConfig
) -> tuple[nn.Module, nn.ModuleDict]:
    """Create one student encoder and the projectors needed for one SSL objective condition."""
    student_encoder = (
        make_resnet18_encoder()
    )  # Create a fresh ImageNet-style ResNet-18 student encoder.
    projectors = nn.ModuleDict()  # Store condition-specific projector modules.

    if (
        cfg.use_shared_student_projector
    ):  # Use one student projector for SimCLR and bioCLR losses.
        if (
            spec.use_simclr or spec.use_color or spec.use_orient
        ):  # Add the shared student projector whenever the student has an SSL objective.
            projectors["student"] = MLP(
                cfg.feat_dim, cfg.proj_dim
            )  # Create the shared student projection head.
    else:  # Use separate student projectors for SimCLR and bioCLR losses.
        if (
            spec.use_simclr
        ):  # Add a SimCLR-only student projector when SimCLR is active.
            projectors["simclr"] = MLP(
                cfg.feat_dim, cfg.proj_dim
            )  # Create the SimCLR student projection head.
        if (
            spec.use_color or spec.use_orient
        ):  # Add a bioCLR-only student projector when teacher guidance is active.
            projectors["bio"] = MLP(
                cfg.feat_dim, cfg.proj_dim
            )  # Create the bioCLR student projection head.

    if spec.use_color:  # Add a color-target projector when color guidance is active.
        projectors["color"] = MLP(
            cfg.feat_dim, cfg.proj_dim
        )  # Create the color-teacher projection head.
    if (
        spec.use_orient
    ):  # Add an orientation-target projector when orientation guidance is active.
        projectors["orient"] = MLP(
            cfg.feat_dim, cfg.proj_dim
        )  # Create the orientation-teacher projection head.
    return (
        student_encoder,
        projectors,
    )  # Return initialized student and projector modules.


def compute_condition_loss(
    spec: ConditionSpec,
    student_encoder: nn.Module,
    projectors: nn.ModuleDict,
    color_encoder: nn.Module | None,
    orient_encoder: nn.Module | None,
    view_one: torch.Tensor,
    view_two: torch.Tensor,
    upright: torch.Tensor,
    cfg: BaselineConfig,
    freeze_teachers: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the weighted SimCLR/bioCLR objective and active diagnostic loss components."""
    components: dict[str, torch.Tensor] = {}  # Store active objective components.
    student_projector_key = (
        "student" if cfg.use_shared_student_projector else "bio"
    )  # Select the bioCLR student projector key.
    simclr_projector_key = (
        "student" if cfg.use_shared_student_projector else "simclr"
    )  # Select the SimCLR student projector key.

    if spec.use_simclr:  # Compute two-view SimCLR only when requested.
        z_one = projectors[simclr_projector_key](
            student_encoder(view_one)
        )  # Project augmented view one.
        z_two = projectors[simclr_projector_key](
            student_encoder(view_two)
        )  # Project augmented view two.

        if (
            spec.use_color or spec.use_orient
        ):  # Use paired N x N SimCLR loss only for SimCLR+bioCLR hybrid models.
            components["simclr"] = nt_xent(
                z_one,
                z_two,
                temperature=cfg.temperature_simclr,
            )  # Measure paired-view N x N contrastive alignment for hybrid objectives.
        else:
            components["simclr"] = simclr_nt_xent(
                z_one,
                z_two,
                temperature=cfg.temperature_simclr,
            )  # Keep original 2N SimCLR NT-Xent for pure SimCLR baselines and SimCLR ablations.

    if (
        spec.use_color or spec.use_orient
    ):  # Compute one upright student projection for teacher alignment.
        student_bio = projectors[student_projector_key](
            student_encoder(upright)
        )  # Project upright student features.

    if spec.use_color:  # Compute color-teacher alignment only when requested.
        if (
            freeze_teachers
        ):  # Stop gradients through the fixed color teacher during training.
            with torch.no_grad():  # Avoid teacher encoder gradients.
                color_features = color_encoder(
                    upright
                )  # Obtain color-teacher features.
        else:  # Validation already runs under no_grad.
            color_features = color_encoder(upright)  # Obtain color-teacher features.
        color_target = projectors["color"](
            color_features
        )  # Project color-teacher features.
        components["color"] = bioclr_distill_instance_nt_xent(
            student_bio, color_target, temperature=cfg.temperature_bioclr
        )  # Match the same-image color teacher positive against different-image student negatives.

    if spec.use_orient:  # Compute orientation-teacher alignment only when requested.
        if (
            freeze_teachers
        ):  # Stop gradients through the fixed orientation teacher during training.
            with torch.no_grad():  # Avoid teacher encoder gradients.
                orient_features = orient_encoder(
                    upright
                )  # Obtain orientation-teacher features.
        else:  # Validation already runs under no_grad.
            orient_features = orient_encoder(
                upright
            )  # Obtain orientation-teacher features.
        orient_target = projectors["orient"](
            orient_features
        )  # Project orientation-teacher features.
        components["orient"] = bioclr_distill_instance_nt_xent(
            student_bio, orient_target, temperature=cfg.temperature_bioclr
        )  # Match the same-image orientation teacher positive against different-image student negatives.

    total_loss = torch.zeros(
        (), device=upright.device
    )  # Initialize weighted total objective on the correct device.
    if "simclr" in components:  # Add SimCLR term when active.
        total_loss = (
            total_loss + cfg.lambda_simclr * components["simclr"]
        )  # Apply SimCLR objective weight.
    if "color" in components:  # Add color-teacher term when active.
        total_loss = (
            total_loss + cfg.lambda_color * components["color"]
        )  # Apply color objective weight.
    if "orient" in components:  # Add orientation-teacher term when active.
        total_loss = (
            total_loss + cfg.lambda_orient * components["orient"]
        )  # Apply orientation objective weight.
    return total_loss, components  # Return total and per-component losses.


# Removed unused validation-related helper: evaluate_condition_ssl_loss


class ImageNet100AugSelfColorOrientationDataset(Dataset):
    """Return two ImageNet SimCLR-style views plus AugSelf color/rotation parameters."""

    def __init__(self, root: str, train: bool, rotation_probability: float):
        split = source_train_folder_value if train else source_val_folder_value
        prepared_root = ensure_imagenet100_imagefolder(root)
        self.ds = torchvision.datasets.ImageFolder(
            root=str(prepared_root / split),
            transform=None,
        )
        self.base_transform = make_common_source_base_transform()
        self.rotation_probability = float(rotation_probability)

    def __len__(self) -> int:
        return len(self.ds)

    @staticmethod
    def _sample_color_jitter(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        brightness_range = 0.8 * simclr_color_jitter_strength_value
        contrast_range = 0.8 * simclr_color_jitter_strength_value
        saturation_range = 0.8 * simclr_color_jitter_strength_value
        hue_range = 0.2 * simclr_color_jitter_strength_value

        if float(torch.rand(()).item()) >= simclr_color_jitter_probability_value:
            return x, torch.zeros(4, dtype=torch.float32)

        brightness = 1.0 + float(
            torch.empty(()).uniform_(-brightness_range, brightness_range).item()
        )
        contrast = 1.0 + float(
            torch.empty(()).uniform_(-contrast_range, contrast_range).item()
        )
        saturation = 1.0 + float(
            torch.empty(()).uniform_(-saturation_range, saturation_range).item()
        )
        hue = float(torch.empty(()).uniform_(-hue_range, hue_range).item())

        operations = [
            lambda image: TF.adjust_brightness(image, brightness),
            lambda image: TF.adjust_contrast(image, contrast),
            lambda image: TF.adjust_saturation(image, saturation),
            lambda image: TF.adjust_hue(image, hue),
        ]
        for operation_index in torch.randperm(4).tolist():
            x = operations[operation_index](x)

        # Normalize each sampled parameter to [-0.5, 0.5], so the two-view
        # difference target lies in [-1, 1] and can be predicted with tanh + MSE.
        color_parameters = torch.tensor(
            [
                (brightness - 1.0) / (2.0 * brightness_range),
                (contrast - 1.0) / (2.0 * contrast_range),
                (saturation - 1.0) / (2.0 * saturation_range),
                hue / (2.0 * hue_range),
            ],
            dtype=torch.float32,
        )
        return x, color_parameters

    @staticmethod
    def _apply_gaussian_blur(x: torch.Tensor) -> torch.Tensor:
        if float(torch.rand(()).item()) >= simclr_gaussian_blur_probability_value:
            return x

        blur_kernel_size = max(3, int(round(0.10 * source_image_size_value)))
        if blur_kernel_size % 2 == 0:
            blur_kernel_size += 1

        sigma = float(
            torch.empty(()).uniform_(
                simclr_gaussian_blur_sigma_min_value,
                simclr_gaussian_blur_sigma_max_value,
            ).item()
        )
        return TF.gaussian_blur(
            x,
            kernel_size=[blur_kernel_size, blur_kernel_size],
            sigma=[sigma, sigma],
        )

    def _make_view(self, image) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i, j, h, w = T.RandomResizedCrop.get_params(
            image,
            scale=(simclr_crop_scale_min_value, 1.0),
            ratio=(simclr_crop_ratio_min_value, simclr_crop_ratio_max_value),
        )
        x = TF.resized_crop(
            image,
            i,
            j,
            h,
            w,
            size=[source_image_size_value, source_image_size_value],
            interpolation=T.InterpolationMode.BILINEAR,
            antialias=True,
        )

        if float(torch.rand(()).item()) < 0.5:
            x = TF.hflip(x)

        x = TF.to_tensor(x)
        x, color_parameters = self._sample_color_jitter(x)

        if float(torch.rand(()).item()) < simclr_grayscale_probability_value:
            x = TF.rgb_to_grayscale(x, num_output_channels=3)

        x = self._apply_gaussian_blur(x)

        rotation_label = 0
        if float(torch.rand(()).item()) < self.rotation_probability:
            rotation_label = int(torch.randint(0, 4, (1,)).item())
            x = torch.rot90(x, rotation_label, dims=(1, 2))

        return (
            normalize_imagenet(x),
            color_parameters,
            torch.tensor(rotation_label, dtype=torch.long),
        )

    def __getitem__(self, idx: int):
        image, _object_label = self.ds[idx]
        base_image = self.base_transform(image.convert("RGB"))
        # Both AugSelf/SimCLR views are generated from the same common 224 x 224 base.
        view_one, color_one, rotation_one = self._make_view(base_image)
        view_two, color_two, rotation_two = self._make_view(base_image)
        return view_one, view_two, color_one, color_two, rotation_one, rotation_two


def make_augself_pair_predictor(
    feat_dim: int,
    out_dim: int,
    hidden_dim: int,
) -> nn.Module:
    """Build the pairwise predictor used for one AugSelf auxiliary target."""
    return nn.Sequential(
        nn.Linear(2 * feat_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


def train_or_load_augself_color_orientation(
    spec: ConditionSpec,
    cfg: BaselineConfig,
    paths: dict[str, object],
) -> Path:
    """Train SimCLR + AugSelf with color-jitter-difference and relative-rotation objectives."""
    student_path = Path(paths[f"{spec.key}_student"])
    if cfg.reuse_saved_models and student_path.exists():
        existing_checkpoint = torch.load(student_path, map_location="cpu", weights_only=False)
        if (
            existing_checkpoint.get("source_input_preprocessing_protocol")
            == common_source_preprocessing_protocol_value
        ):
            print(f"[{spec.label}] Reusing saved FINAL SSL student: {student_path}")
            return student_path
        print(
            f"[{spec.label}] Existing checkpoint predates the common base-preprocessing protocol; "
            "retraining from the shared Resize(256) -> CenterCrop(224) base image."
        )
        del existing_checkpoint

    dataset = ImageNet100AugSelfColorOrientationDataset(
        root=cfg.root,
        train=True,
        rotation_probability=cfg.augself_rotation_probability,
    )
    train_loader = DataLoader(
        dataset,
        batch_size=cfg.batch_ssl,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    print(f"[{spec.label}] SSL TRAIN={len(dataset)} | VAL=0")

    student_encoder = make_resnet18_encoder().to(cfg.device)
    simclr_projector = MLP(cfg.feat_dim, cfg.proj_dim).to(cfg.device)
    color_predictor = make_augself_pair_predictor(
        cfg.feat_dim, 4, cfg.augself_predictor_hidden
    ).to(cfg.device)
    orient_predictor = make_augself_pair_predictor(
        cfg.feat_dim, 4, cfg.augself_predictor_hidden
    ).to(cfg.device)

    optimizer = torch.optim.Adam(
        list(student_encoder.parameters())
        + list(simclr_projector.parameters())
        + list(color_predictor.parameters())
        + list(orient_predictor.parameters()),
        lr=cfg.lr_ssl,
        weight_decay=cfg.weight_decay_ssl,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.ep_ssl,
    )

    final_train_total = float("nan")
    final_train_components: dict[str, float] = {}
    final_rotation_accuracy = float("nan")

    for epoch in range(1, cfg.ep_ssl + 1):
        student_encoder.train()
        simclr_projector.train()
        color_predictor.train()
        orient_predictor.train()

        total_sum = 0.0
        simclr_sum = 0.0
        color_sum = 0.0
        orient_sum = 0.0
        orient_correct = 0
        orient_count = 0
        example_count = 0

        for (
            view_one,
            view_two,
            color_one,
            color_two,
            rotation_one,
            rotation_two,
        ) in train_loader:
            view_one = view_one.to(cfg.device, non_blocking=True)
            view_two = view_two.to(cfg.device, non_blocking=True)
            color_one = color_one.to(cfg.device, non_blocking=True)
            color_two = color_two.to(cfg.device, non_blocking=True)
            rotation_one = rotation_one.to(cfg.device, non_blocking=True)
            rotation_two = rotation_two.to(cfg.device, non_blocking=True)

            features_one = student_encoder(view_one)
            features_two = student_encoder(view_two)
            z_one = simclr_projector(features_one)
            z_two = simclr_projector(features_two)
            simclr_loss = simclr_nt_xent(
                z_one,
                z_two,
                temperature=cfg.temperature_simclr,
            )

            pair_features = torch.cat(
                [
                    torch.cat([features_one, features_two], dim=1),
                    torch.cat([features_two, features_one], dim=1),
                ],
                dim=0,
            )
            color_target = torch.cat(
                [color_one - color_two, color_two - color_one],
                dim=0,
            )
            orient_target = torch.cat(
                [
                    torch.remainder(rotation_one - rotation_two, 4),
                    torch.remainder(rotation_two - rotation_one, 4),
                ],
                dim=0,
            )

            color_prediction = color_predictor(pair_features)
            orient_logits = orient_predictor(pair_features)
            color_loss = F.mse_loss(torch.tanh(color_prediction), color_target)
            orient_loss = F.cross_entropy(orient_logits, orient_target)

            total_loss = (
                cfg.lambda_simclr * simclr_loss
                + cfg.lambda_augself_color * color_loss
                + cfg.lambda_augself_orient * orient_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            batch_size = view_one.size(0)
            total_sum += total_loss.item() * batch_size
            simclr_sum += simclr_loss.item() * batch_size
            color_sum += color_loss.item() * batch_size
            orient_sum += orient_loss.item() * batch_size
            orient_correct += (
                orient_logits.argmax(dim=1) == orient_target
            ).sum().item()
            orient_count += orient_target.numel()
            example_count += batch_size

        scheduler.step()
        denominator = max(1, example_count)
        final_train_total = total_sum / denominator
        final_train_components = {
            "simclr": simclr_sum / denominator,
            "augself_color": color_sum / denominator,
            "augself_orient": orient_sum / denominator,
        }
        final_rotation_accuracy = orient_correct / max(1, orient_count)

        if epoch == 1 or epoch % cfg.print_every_ssl == 0 or epoch == cfg.ep_ssl:
            print(
                f"[{spec.label} | fixed-epoch no-val] Epoch {epoch:03d}/{cfg.ep_ssl:03d} | "
                f"train_total={final_train_total:.4f} | "
                f"train_simclr={final_train_components['simclr']:.4f} | "
                f"train_augself_color_mse={final_train_components['augself_color']:.4f} | "
                f"train_augself_orient_ce={final_train_components['augself_orient']:.4f} | "
                f"train_augself_orient_acc={final_rotation_accuracy:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.6f}"
            )

    final_payload = {
        "dataset": source_dataset_name_value,
        "condition_key": spec.key,
        "condition_label": spec.label,
        "comparison_method": "simclr_plus_augself_color_jitter_difference_and_relative_rotation",
        "student_encoder_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in student_encoder.state_dict().items()
        },
        "projector_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in simclr_projector.state_dict().items()
        },
        "augself_color_predictor_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in color_predictor.state_dict().items()
        },
        "augself_orient_predictor_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in orient_predictor.state_dict().items()
        },
        "ssl_checkpoint_selection": "final_epoch_no_validation",
        "final_epoch": cfg.ep_ssl,
        "final_train_loss": final_train_total,
        "final_train_components": final_train_components,
        "final_augself_relative_rotation_accuracy": final_rotation_accuracy,
        "temperature_simclr": cfg.temperature_simclr,
        "lambda_simclr": cfg.lambda_simclr,
        "lambda_augself_color": cfg.lambda_augself_color,
        "lambda_augself_orient": cfg.lambda_augself_orient,
        "augself_rotation_probability": cfg.augself_rotation_probability,
        "augself_color_target": "difference_of_normalized_brightness_contrast_saturation_hue_jitter_parameters",
        "augself_orientation_target": "relative_right_angle_rotation_difference_mod_4",
        "simclr_loss_type": "original_2n",
        "source_input_preprocessing_protocol": common_source_preprocessing_protocol_value,
        "source_input_preprocessing": "Resize(shorter_side=256)+CenterCrop(224)_before_AugSelf_and_SimCLR_augmentations",
        "protocol": "no_validation_no_early_stopping",
    }
    if cfg.save_models:
        save_checkpoint(
            student_path,
            final_payload,
            f"{spec.label} FINAL SSL student",
        )
    print(
        f"[{spec.label}] Kept FINAL SSL student encoder after epoch {cfg.ep_ssl:03d} "
        f"(final_train_loss={final_train_total:.4f})."
    )
    return student_path


class ImageNet100RotNetColorOrientationDataset(Dataset):
    """Return two SimCLR views plus one randomly rotated RotNet view per source-image fetch.

    Each source image receives exactly one uniformly sampled right-angle orientation
    (0/90/180/270 degrees) on every fetch, matching the BioCLR orientation-teacher
    exposure rule instead of expanding each source image into all four rotations.
    """

    def __init__(self, root: str, train: bool, color_crop_frac: float):
        split = source_train_folder_value if train else source_val_folder_value
        prepared_root = ensure_imagenet100_imagefolder(root)
        self.ds = torchvision.datasets.ImageFolder(
            root=str(prepared_root / split),
            transform=None,
        )
        self.color_crop_frac = float(color_crop_frac)
        self.base_transform = make_common_source_base_transform()
        self.simclr_transform = make_simclr_transform()

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        image, _object_label = self.ds[idx]
        base_image = self.base_transform(image.convert("RGB"))

        # SimCLR views are augmented only after the common deterministic base crop.
        view_one = normalize_imagenet(TF.to_tensor(self.simclr_transform(base_image)))
        view_two = normalize_imagenet(TF.to_tensor(self.simclr_transform(base_image)))

        # RotNet receives the same complete 224 x 224 base image as BioCLR;
        # right-angle rotation is the only extra auxiliary-branch transformation.
        rotnet_raw = TF.to_tensor(base_image)

        rotation_label = int(torch.randint(0, len(ANGLES), (1,)).item())
        rotnet_raw = torch.rot90(rotnet_raw, k=rotation_label, dims=(-2, -1))

        color_label = hue12_label_from_image(rotnet_raw, self.color_crop_frac)

        return (
            view_one,
            view_two,
            rotnet_raw,
            torch.tensor(color_label, dtype=torch.long),
            torch.tensor(rotation_label, dtype=torch.long),
        )


def train_or_load_rotnet_color_orientation(
    spec: ConditionSpec,
    cfg: BaselineConfig,
    paths: dict[str, object],
) -> Path:
    """Train SimCLR plus absolute color and one random absolute rotation per fetch."""
    student_path = Path(paths[f"{spec.key}_student"])

    expected_orientation_sampling = (
        "one_uniform_random_right_angle_rotation_per_source_image_per_fetch"
    )
    expected_auxiliary_input_protocol = (
        "same_common_224x224_base_as_bioclr_rotation_only"
    )
    if cfg.reuse_saved_models and student_path.exists():
        existing_checkpoint = torch.load(
            student_path, map_location="cpu", weights_only=False
        )
        if (
            existing_checkpoint.get("rotnet_orientation_sampling")
            == expected_orientation_sampling
            and existing_checkpoint.get("rotnet_auxiliary_input_protocol")
            == expected_auxiliary_input_protocol
            and existing_checkpoint.get("source_input_preprocessing_protocol")
            == common_source_preprocessing_protocol_value
        ):
            print(f"[{spec.label}] Reusing saved FINAL SSL student: {student_path}")
            return student_path
        print(
            f"[{spec.label}] Existing checkpoint uses an older RotNet sampling or "
            "auxiliary-input protocol; retraining with one random orientation on "
            "the same common 224 x 224 base input used by BioCLR."
        )
        del existing_checkpoint

    dataset = ImageNet100RotNetColorOrientationDataset(
        root=cfg.root,
        train=True,
        color_crop_frac=cfg.color_crop_frac,
    )
    train_loader = DataLoader(
        dataset,
        batch_size=cfg.batch_ssl,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    print(
        f"[{spec.label}] SSL TRAIN={len(dataset)} | VAL=0 | "
        f"simclr_source_batch={cfg.batch_ssl} | "
        f"rotnet_batch={cfg.batch_ssl} | "
        "rotnet_orientations_per_source_fetch=1 | "
        "rotnet_orientation_sampling=uniform_random_0_90_180_270 | "
        "rotnet_auxiliary_input=same_full_image_as_bioclr_rotation_only"
    )

    student_encoder = make_resnet18_encoder().to(cfg.device)
    simclr_projector = MLP(cfg.feat_dim, cfg.proj_dim).to(cfg.device)
    color_head = MLP(cfg.feat_dim, 12).to(cfg.device)
    orient_head = MLP(cfg.feat_dim, 4).to(cfg.device)

    optimizer = torch.optim.Adam(
        list(student_encoder.parameters())
        + list(simclr_projector.parameters())
        + list(color_head.parameters())
        + list(orient_head.parameters()),
        lr=cfg.lr_ssl,
        weight_decay=cfg.weight_decay_ssl,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.ep_ssl,
    )

    final_train_total = float("nan")
    final_train_components: dict[str, float] = {}
    final_color_accuracy = float("nan")
    final_orientation_accuracy = float("nan")

    for epoch in range(1, cfg.ep_ssl + 1):
        student_encoder.train()
        simclr_projector.train()
        color_head.train()
        orient_head.train()

        total_sum = 0.0
        simclr_sum = 0.0
        color_sum = 0.0
        orient_sum = 0.0
        color_correct = 0
        orient_correct = 0
        example_count = 0

        for (
            view_one,
            view_two,
            rotnet_raw,
            color_labels,
            orientation_labels,
        ) in train_loader:
            view_one = view_one.to(cfg.device, non_blocking=True)
            view_two = view_two.to(cfg.device, non_blocking=True)
            color_labels = color_labels.to(cfg.device, non_blocking=True)
            orientation_labels = orientation_labels.to(cfg.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Standard two-view SimCLR branch.
            features_one = student_encoder(view_one)
            features_two = student_encoder(view_two)
            z_one = simclr_projector(features_one)
            z_two = simclr_projector(features_two)
            simclr_loss = simclr_nt_xent(
                z_one,
                z_two,
                temperature=cfg.temperature_simclr,
            )
            simclr_loss_value = simclr_loss.item()
            (cfg.lambda_simclr * simclr_loss).backward()

            batch_size = view_one.size(0)
            del features_one, features_two, z_one, z_two, simclr_loss, view_one, view_two

            # One RotNet/color example per source image, not four.
            rotnet_images = normalize_imagenet(rotnet_raw).to(
                cfg.device, non_blocking=True
            )
            features = student_encoder(rotnet_images)
            color_logits = color_head(features)
            orient_logits = orient_head(features)
            color_loss = F.cross_entropy(color_logits, color_labels)
            orient_loss = F.cross_entropy(orient_logits, orientation_labels)
            rotnet_loss = (
                cfg.lambda_rotnet_color * color_loss
                + cfg.lambda_rotnet_orient * orient_loss
            )
            rotnet_loss.backward()
            optimizer.step()

            batch_total_loss = (
                cfg.lambda_simclr * simclr_loss_value
                + cfg.lambda_rotnet_color * color_loss.item()
                + cfg.lambda_rotnet_orient * orient_loss.item()
            )
            total_sum += batch_total_loss * batch_size
            simclr_sum += simclr_loss_value * batch_size
            color_sum += color_loss.item() * batch_size
            orient_sum += orient_loss.item() * batch_size
            color_correct += (color_logits.argmax(dim=1) == color_labels).sum().item()
            orient_correct += (
                orient_logits.argmax(dim=1) == orientation_labels
            ).sum().item()
            example_count += batch_size

            del rotnet_images, features, color_logits, orient_logits, color_loss, orient_loss, rotnet_loss

        scheduler.step()
        denominator = max(1, example_count)
        final_train_total = total_sum / denominator
        final_train_components = {
            "simclr": simclr_sum / denominator,
            "color": color_sum / denominator,
            "orient": orient_sum / denominator,
        }
        final_color_accuracy = color_correct / denominator
        final_orientation_accuracy = orient_correct / denominator

        if epoch == 1 or epoch % cfg.print_every_ssl == 0 or epoch == cfg.ep_ssl:
            print(
                f"[{spec.label} | fixed-epoch no-val] Epoch {epoch:03d}/{cfg.ep_ssl:03d} | "
                f"train_total={final_train_total:.4f} | "
                f"train_simclr={final_train_components['simclr']:.4f} | "
                f"train_color_ce={final_train_components['color']:.4f} | "
                f"train_orient_ce={final_train_components['orient']:.4f} | "
                f"train_color_acc={final_color_accuracy:.4f} | "
                f"train_orient_acc={final_orientation_accuracy:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.6f}"
            )

    final_payload = {
        "dataset": source_dataset_name_value,
        "condition_key": spec.key,
        "condition_label": spec.label,
        "comparison_method": "simclr_plus_rotnet_one_random_rotation_per_fetch_plus_absolute_color_prediction",
        "student_encoder_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in student_encoder.state_dict().items()
        },
        "simclr_projector_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in simclr_projector.state_dict().items()
        },
        "color_head_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in color_head.state_dict().items()
        },
        "orientation_head_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in orient_head.state_dict().items()
        },
        "ssl_checkpoint_selection": "final_epoch_no_validation",
        "final_epoch": cfg.ep_ssl,
        "final_train_loss": final_train_total,
        "final_train_components": final_train_components,
        "final_color_accuracy": final_color_accuracy,
        "final_orientation_accuracy": final_orientation_accuracy,
        "temperature_simclr": cfg.temperature_simclr,
        "lambda_simclr": cfg.lambda_simclr,
        "lambda_rotnet_color": cfg.lambda_rotnet_color,
        "lambda_rotnet_orient": cfg.lambda_rotnet_orient,
        "simclr_loss_type": "original_2n",
        "color_target": "12_bin_center_crop_mean_hue_on_one_randomly_rotated_view",
        "color_crop_fraction": cfg.color_crop_frac,
        "orientation_target": "one_uniform_random_absolute_rotation_0_90_180_270_per_source_image_per_fetch",
        "rotnet_orientation_sampling": expected_orientation_sampling,
        "rotnet_orientations_per_source_fetch": 1,
        "rotnet_auxiliary_input_protocol": expected_auxiliary_input_protocol,
        "rotnet_auxiliary_input": "same_common_224x224_base_as_bioclr_then_one_random_right_angle_rotation",
        "color_target_region": "center_60pct_by_60pct_square_equals_36pct_of_image_area",
        "source_input_preprocessing_protocol": common_source_preprocessing_protocol_value,
        "source_input_preprocessing": "Resize(shorter_side=256)+CenterCrop(224)_before_SimCLR_and_RotNet_branches",
        "simclr_augmentation": "applied_after_common_224x224_base_preprocessing",
        "simclr_source_batch_size": cfg.batch_ssl,
        "rotnet_batch_size": cfg.batch_ssl,
        "optimizer_steps_per_epoch_match_standard_ssl": True,
        "protocol": "no_validation_no_early_stopping",
    }
    if cfg.save_models:
        save_checkpoint(
            student_path,
            final_payload,
            f"{spec.label} FINAL SSL student",
        )
    print(
        f"[{spec.label}] Kept FINAL shared encoder after epoch {cfg.ep_ssl:03d} "
        f"(final_train_loss={final_train_total:.4f})."
    )
    return student_path


@gpu_cleanup_after
def train_or_load_condition(
    spec: ConditionSpec,
    cfg: BaselineConfig,
    paths: dict[str, object],
) -> Path:
    """Train or reuse one condition-specific SSL encoder, always saving the final SSL epoch."""
    student_path = Path(paths[f"{spec.key}_student"])

    # Special comparison methods validate their own protocol metadata.
    if spec.method == "augself_color_orientation":
        return train_or_load_augself_color_orientation(spec, cfg, paths)
    if spec.method == "rotnet_color_orientation":
        return train_or_load_rotnet_color_orientation(spec, cfg, paths)
    if spec.method != "bioclr_simclr":
        raise ValueError(f"Unknown representation-learning method: {spec.method}")

    if cfg.reuse_saved_models and student_path.exists():
        # Pure BioCLR uses only the deterministic upright base input, which was
        # already correct. Any condition containing SimCLR must have been trained
        # after the new common-base-before-augmentation protocol was introduced.
        if not spec.use_simclr:
            print(f"[{spec.label}] Reusing saved FINAL SSL student: {student_path}")
            return student_path
        existing_checkpoint = torch.load(student_path, map_location="cpu", weights_only=False)
        if (
            existing_checkpoint.get("source_input_preprocessing_protocol")
            == common_source_preprocessing_protocol_value
        ):
            print(f"[{spec.label}] Reusing saved FINAL SSL student: {student_path}")
            return student_path
        print(
            f"[{spec.label}] Existing checkpoint predates the common base-preprocessing protocol; "
            "retraining so SimCLR views are created only after Resize(256) -> CenterCrop(224)."
        )
        del existing_checkpoint

    train_loader = build_objective_loaders(spec, cfg, paths)
    color_encoder, orient_encoder = load_required_teachers(spec, cfg, paths)
    student_encoder, projectors = create_condition_modules(spec, cfg)
    student_encoder.to(cfg.device)
    projectors.to(cfg.device)

    for teacher_encoder in [color_encoder, orient_encoder]:
        if teacher_encoder is not None:
            teacher_encoder.to(cfg.device)
            teacher_encoder.eval()
            for parameter in teacher_encoder.parameters():
                parameter.requires_grad = False

    optimizer = torch.optim.Adam(
        list(student_encoder.parameters()) + list(projectors.parameters()),
        lr=cfg.lr_ssl,
        weight_decay=cfg.weight_decay_ssl,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.ep_ssl)
    final_train_total = float("nan")
    final_train_components: dict[str, float] = {}

    for epoch in range(1, cfg.ep_ssl + 1):
        student_encoder.train()
        projectors.train()
        total_sum = 0.0
        component_sums = {"simclr": 0.0, "color": 0.0, "orient": 0.0}
        example_count = 0
        for view_one, view_two, upright, _unused_label in train_loader:
            view_one = view_one.to(cfg.device, non_blocking=True)
            view_two = view_two.to(cfg.device, non_blocking=True)
            upright = upright.to(cfg.device, non_blocking=True)
            total_loss, components = compute_condition_loss(
                spec,
                student_encoder,
                projectors,
                color_encoder,
                orient_encoder,
                view_one,
                view_two,
                upright,
                cfg,
                freeze_teachers=True,
            )
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            batch_size = upright.size(0)
            total_sum += total_loss.item() * batch_size
            for component_name, component_loss in components.items():
                component_sums[component_name] += component_loss.item() * batch_size
            example_count += batch_size
        scheduler.step()
        denominator = max(1, example_count)
        final_train_total = total_sum / denominator
        final_train_components = {
            name: value / denominator
            for name, value in component_sums.items()
            if value > 0.0
        }
        if epoch == 1 or epoch % cfg.print_every_ssl == 0 or epoch == cfg.ep_ssl:
            train_details = " ".join(
                f"train_{name}={value:.4f}"
                for name, value in final_train_components.items()
            )
            print(
                f"[{spec.label} | fixed-epoch no-val] Epoch {epoch:03d}/{cfg.ep_ssl:03d} | "
                f"train_total={final_train_total:.4f} {train_details} | lr={optimizer.param_groups[0]['lr']:.6f}"
            )

    final_payload = {
        "dataset": source_dataset_name_value,
        "condition_key": spec.key,
        "condition_label": spec.label,
        "use_simclr": spec.use_simclr,
        "use_color": spec.use_color,
        "use_orient": spec.use_orient,
        "simclr_use_color_jitter_grayscale": spec.simclr_use_color_jitter_grayscale,
        "simclr_use_horizontal_flip": spec.simclr_use_horizontal_flip,
        "hybrid_uses_no_horizontal_flip": bool(
            spec.use_simclr
            and (spec.use_color or spec.use_orient)
            and not spec.simclr_use_horizontal_flip
        ),
        "simclr_loss_type": "paired_nxn"
        if (spec.use_simclr and (spec.use_color or spec.use_orient))
        else ("original_2n" if spec.use_simclr else "none"),
        "student_encoder_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in student_encoder.state_dict().items()
        },
        "projector_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in projectors.state_dict().items()
        },
        "ssl_checkpoint_selection": "final_epoch_no_validation",
        "final_epoch": cfg.ep_ssl,
        "final_train_loss": final_train_total,
        "final_train_components": final_train_components,
        "temperature_simclr": cfg.temperature_simclr,
        "temperature_bioclr": cfg.temperature_bioclr,
        "lambda_simclr": cfg.lambda_simclr,
        "lambda_color": cfg.lambda_color,
        "lambda_orient": cfg.lambda_orient,
        "use_shared_student_projector": cfg.use_shared_student_projector,
        "source_input_preprocessing_protocol": common_source_preprocessing_protocol_value,
        "source_input_preprocessing": "Resize(shorter_side=256)+CenterCrop(224)_before_any_SimCLR_augmentation",
        "protocol": "no_validation_no_early_stopping",
    }
    if cfg.save_models:
        save_checkpoint(student_path, final_payload, f"{spec.label} FINAL SSL student")
    print(
        f"[{spec.label}] Kept FINAL SSL student encoder after epoch {cfg.ep_ssl:03d} (final_train_loss={final_train_total:.4f})."
    )
    return student_path


@gpu_cleanup_after
def evaluate_trained_condition(
    spec: ConditionSpec,
    cfg: BaselineConfig,
    paths: dict[str, object],
) -> float:
    """Load one trained representation and run fixed-epoch frozen ImageNet-100 linear evaluation."""
    student_path = paths[f"{spec.key}_student"]
    linear_path = paths[f"{spec.key}_linear"]
    require_checkpoint(student_path, f"{spec.label} student")
    train_loader, test_loader = build_linear_loaders(cfg, paths)
    student_encoder = make_resnet18_encoder()
    student_checkpoint = load_checkpoint(
        student_path, cfg.device, f"{spec.label} student"
    )
    student_encoder.load_state_dict(student_checkpoint["student_encoder_state_dict"])
    test_accuracy = linear_eval_upright_train_test_fixed_epoch(
        student_enc=student_encoder,
        train_loader=train_loader,
        val_loader=None,
        test_loader=test_loader,
        device=cfg.device,
        feat_dim=cfg.feat_dim,
        num_classes=cfg.num_classes,
        max_epochs=cfg.ep_linear_max,
        lr=cfg.lr_linear,
        weight_decay=cfg.weight_decay_linear,
        patience=cfg.patience_linear,
        print_every=cfg.print_every_linear,
        checkpoint_path=linear_path,
        reuse_saved_models=cfg.reuse_saved_models,
        save_models=cfg.save_models,
    )
    print(
        f"[{spec.label}] ImageNet-100 fixed-epoch frozen-linear test accuracy={test_accuracy:.4f}"
    )
    return test_accuracy


@gpu_cleanup_after
def evaluate_untrained_backbone_control(
    cfg: BaselineConfig, paths: dict[str, object]
) -> float:
    """Evaluate one never-pretrained frozen ResNet-18 backbone as the control."""
    train_loader, test_loader = build_linear_loaders(cfg, paths)
    backbone_path = Path(paths["baseline_dir"]) / "untrained_backbone.pt"
    linear_path = (
        Path(paths["baseline_dir"])
        / "untrained_backbone_imagenet100_linear_classifier_final.pt"
    )
    if cfg.reuse_saved_models and backbone_path.exists():
        backbone_checkpoint = load_checkpoint(
            backbone_path, cfg.device, "untrained backbone"
        )
        student_encoder = make_resnet18_encoder()
        student_encoder.load_state_dict(
            backbone_checkpoint["student_encoder_state_dict"]
        )
    else:
        student_encoder = make_resnet18_encoder()
        if cfg.save_models:
            save_checkpoint(
                backbone_path,
                {
                    "dataset": source_dataset_name_value,
                    "stage": "untrained_backbone",
                    "student_encoder_state_dict": student_encoder.state_dict(),
                },
                "untrained backbone",
            )
    test_accuracy = linear_eval_upright_train_test_fixed_epoch(
        student_enc=student_encoder,
        train_loader=train_loader,
        val_loader=None,
        test_loader=test_loader,
        device=cfg.device,
        feat_dim=cfg.feat_dim,
        num_classes=cfg.num_classes,
        max_epochs=cfg.ep_linear_max,
        lr=cfg.lr_linear,
        weight_decay=cfg.weight_decay_linear,
        patience=cfg.patience_linear,
        print_every=cfg.print_every_linear,
        checkpoint_path=linear_path,
        reuse_saved_models=cfg.reuse_saved_models,
        save_models=cfg.save_models,
    )
    if cfg.save_models:
        save_checkpoint(
            paths["untrained_summary"],
            {"accuracy": test_accuracy},
            "untrained backbone summary",
        )
    print(
        f"[Untrained backbone] ImageNet-100 fixed-epoch frozen-linear test accuracy={test_accuracy:.4f}"
    )
    return test_accuracy


class ImageNet100SupervisedPretrainDataset(Dataset):
    """ImageNet-100 source data with standard supervised ImageNet augmentation."""

    def __init__(self, root: str):
        prepared_root = ensure_imagenet100_imagefolder(root)
        dataset_root = prepared_root / source_train_folder_value
        if not _has_matching_imagenet100_splits(prepared_root):
            raise FileNotFoundError(
                f"Expected matching 100-class ImageNet-100 train/val splits under: {prepared_root}"
            )
        self.ds = torchvision.datasets.ImageFolder(
            root=str(dataset_root),
            transform=None,
        )
        self.base_transform = make_common_source_base_transform()
        self.augmentation = T.Compose(
            [
                T.RandomResizedCrop(
                    source_image_size_value,
                    scale=(0.08, 1.0),
                    ratio=(3.0 / 4.0, 4.0 / 3.0),
                ),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        image, label = self.ds[idx]
        base_image = self.base_transform(image.convert("RGB"))
        # Standard supervised augmentation is applied AFTER the common base crop.
        x_norm = self.augmentation(base_image)
        return x_norm, torch.tensor(label, dtype=torch.long)


@gpu_cleanup_after
def _train_or_load_supervised_imagenet100_variant(
    cfg: BaselineConfig,
    paths: dict[str, object] | None,
    use_standard_augmentation: bool,
) -> Path:
    """Train one supervised ImageNet-100 source-pretraining variant."""
    if paths is None:
        paths = get_baseline_paths(cfg)

    model_key = (
        "supervised_pretrained"
        if use_standard_augmentation
        else "supervised_pretrained_no_augmentation"
    )
    variant_label = (
        "standard augmentation" if use_standard_augmentation else "no augmentation"
    )
    checkpoint_path = Path(paths[model_key])

    if cfg.reuse_saved_models and checkpoint_path.exists():
        if use_standard_augmentation:
            existing_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if (
                existing_checkpoint.get("source_input_preprocessing_protocol")
                == common_source_preprocessing_protocol_value
            ):
                print(
                    f"[Supervised ImageNet-100 pretraining | {variant_label}] "
                    f"Reusing saved encoder: {checkpoint_path}"
                )
                return checkpoint_path
            print(
                "[Supervised ImageNet-100 pretraining | standard augmentation] Existing "
                "checkpoint predates common base preprocessing; retraining."
            )
            del existing_checkpoint
        else:
            # The no-augmentation supervised variant already used the deterministic
            # Resize(256) -> CenterCrop(224) upright input and remains compatible.
            print(
                f"[Supervised ImageNet-100 pretraining | {variant_label}] "
                f"Reusing saved encoder: {checkpoint_path}"
            )
            return checkpoint_path

    if use_standard_augmentation:
        train_dataset = ImageNet100SupervisedPretrainDataset(root=cfg.root)
        source_augmentation = (
            "Resize(shorter_side=256)+CenterCrop(224) first; then "
            "RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(3/4, 4/3)) "
            "+ RandomHorizontalFlip(p=0.5)"
        )
        protocol = (
            "supervised_source_pretraining_with_standard_supervised_augmentation_"
            "for_simclr_style_transfer"
        )
    else:
        train_dataset = LinearEvalDataset(
            ImageNet100UprightDataset(root=cfg.root, train=True)
        )
        source_augmentation = "none_resize256_center_crop224_upright_only"
        protocol = (
            "supervised_source_pretraining_without_data_augmentation_"
            "for_simclr_style_transfer"
        )

    # Source evaluation is deterministic for both supervised variants.
    test_dataset = LinearEvalDataset(
        ImageNet100UprightDataset(root=cfg.root, train=False)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_ssl,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_linear,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    encoder = make_resnet18_encoder().to(cfg.device)
    classifier = nn.Linear(cfg.feat_dim, cfg.num_classes).to(cfg.device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(classifier.parameters()),
        lr=cfg.lr_ssl,
        weight_decay=cfg.weight_decay_ssl,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.ep_ssl,
    )

    final_train_loss = float("nan")
    final_train_accuracy = float("nan")

    print(
        f"[Supervised ImageNet-100 pretraining | {variant_label}] "
        f"TRAIN={len(train_dataset)} | TEST={len(test_dataset)} | "
        f"epochs={cfg.ep_ssl} | batch={cfg.batch_ssl} | "
        f"lr={cfg.lr_ssl:.6f} | weight_decay={cfg.weight_decay_ssl:.1e}"
    )

    for epoch in range(1, cfg.ep_ssl + 1):
        encoder.train()
        classifier.train()
        total_loss = 0.0
        total_correct = 0
        example_count = 0

        for images, labels in train_loader:
            images = images.to(cfg.device, non_blocking=True)
            labels = labels.to(cfg.device, non_blocking=True)

            logits = classifier(encoder(images))
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            example_count += batch_size

        scheduler.step()
        denominator = max(1, example_count)
        final_train_loss = total_loss / denominator
        final_train_accuracy = total_correct / denominator

        if epoch == 1 or epoch % cfg.print_every_ssl == 0 or epoch == cfg.ep_ssl:
            print(
                f"[Supervised ImageNet-100 pretraining | {variant_label}] "
                f"Epoch {epoch:03d}/{cfg.ep_ssl:03d} | "
                f"train_loss={final_train_loss:.4f} | "
                f"train_acc={final_train_accuracy:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.6f}"
            )

    encoder.eval()
    classifier.eval()
    source_test_correct = 0
    source_test_count = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(cfg.device, non_blocking=True)
            labels = labels.to(cfg.device, non_blocking=True)
            predictions = classifier(encoder(images)).argmax(dim=1)
            source_test_correct += (predictions == labels).sum().item()
            source_test_count += labels.size(0)

    source_test_accuracy = source_test_correct / max(1, source_test_count)
    print(
        f"[Supervised ImageNet-100 pretraining | {variant_label}] "
        f"Final source test accuracy={source_test_accuracy:.4f}"
    )

    if cfg.save_models:
        save_checkpoint(
            checkpoint_path,
            {
                "dataset": source_dataset_name_value,
                "model_key": model_key,
                "pretraining_type": "supervised_source_pretraining",
                "use_standard_augmentation": use_standard_augmentation,
                "student_encoder_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in encoder.state_dict().items()
                },
                "source_classifier_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in classifier.state_dict().items()
                },
                "final_epoch": cfg.ep_ssl,
                "final_train_loss": final_train_loss,
                "final_train_accuracy": final_train_accuracy,
                "source_test_accuracy": source_test_accuracy,
                "batch_size": cfg.batch_ssl,
                "optimizer": "Adam",
                "learning_rate": cfg.lr_ssl,
                "weight_decay": cfg.weight_decay_ssl,
                "scheduler": "CosineAnnealingLR",
                "source_augmentation": source_augmentation,
                "source_normalization": "ImageNet mean/std",
                "source_input_preprocessing_protocol": common_source_preprocessing_protocol_value,
                "protocol": protocol,
            },
            f"supervised ImageNet-100 pretrained encoder ({variant_label})",
        )

    return checkpoint_path


def train_or_load_supervised_source_baseline(
    cfg: BaselineConfig,
    paths: dict[str, object] | None = None,
) -> Path:
    """Train the standard-augmentation supervised ImageNet-100 baseline."""
    return _train_or_load_supervised_imagenet100_variant(
        cfg=cfg,
        paths=paths,
        use_standard_augmentation=True,
    )


def train_or_load_supervised_source_baseline_no_augmentation(
    cfg: BaselineConfig,
    paths: dict[str, object] | None = None,
) -> Path:
    """Train the no-augmentation supervised ImageNet-100 baseline."""
    return _train_or_load_supervised_imagenet100_variant(
        cfg=cfg,
        paths=paths,
        use_standard_augmentation=False,
    )


# ============================================================
# Downstream dataset helpers for full-label frozen linear evaluation
# ============================================================
#
# The pretrained backbone remains frozen for every downstream dataset.
# Each target task trains its own linear classifier only.
# All target images are resized to 224 x 224 and normalized using the
# ImageNet-100 source-pretraining normalization, because the frozen encoders
# were trained to receive inputs in that normalized space.


@dataclass(frozen=True)
class TransferDatasetSpec:
    """Describe one downstream dataset used for frozen linear evaluation."""

    key: str
    label: str
    num_classes: int


DIRECTIONAL_GTSRB_CLASS_NAMES = {  # Define the original GTSRB classes retained for the directional-sign analysis.
    19: "Dangerous curve to the left",  # Retain the left-curve warning sign.
    20: "Dangerous curve to the right",  # Retain the right-curve warning sign.
    33: "Turn right ahead",  # Retain the compulsory right-turn sign.
    34: "Turn left ahead",  # Retain the compulsory left-turn sign.
    36: "Go straight or right",  # Retain the sign requiring straight travel or a right turn.
    37: "Go straight or left",  # Retain the sign requiring straight travel or a left turn.
    38: "Keep right",  # Retain the keep-right sign.
    39: "Keep left",  # Retain the keep-left sign.
}  # Finish the directional original-class mapping.

DIRECTIONAL_GTSRB_CLASS_IDS = list(
    DIRECTIONAL_GTSRB_CLASS_NAMES.keys()
)  # Store retained original class IDs in output-label order.
DIRECTIONAL_GTSRB_LABEL_MAP = {
    original_label: new_label
    for new_label, original_label in enumerate(DIRECTIONAL_GTSRB_CLASS_IDS)
}  # Remap original labels to contiguous labels from zero through seven.


class DirectionalGTSRBSubset(Dataset):
    """Filter GTSRB to directional categories and remap their labels to eight contiguous outputs."""

    def __init__(self, base_dataset: Dataset):
        self.base_dataset = (
            base_dataset  # Preserve the transformed full-GTSRB source dataset.
        )
        if not hasattr(
            base_dataset, "_samples"
        ):  # Confirm the expected torchvision GTSRB label storage is available.
            raise AttributeError(
                "DirectionalGTSRBSubset expects torchvision.datasets.GTSRB with a _samples attribute."
            )  # Stop rather than silently filter incorrectly.
        self.indices = [  # Select only source-image indices with one of the directional original labels.
            index  # Keep this source-image index.
            for index, sample in enumerate(
                base_dataset._samples
            )  # Visit all image-path and original-label pairs.
            if int(sample[1])
            in DIRECTIONAL_GTSRB_LABEL_MAP  # Retain only the eight directional categories.
        ]  # Finish retained source-image index construction.
        self.targets = [  # Store contiguous remapped labels for stratified downstream sampling.
            DIRECTIONAL_GTSRB_LABEL_MAP[
                int(base_dataset._samples[index][1])
            ]  # Translate each retained original label to zero through seven.
            for index in self.indices  # Visit retained source-image indices.
        ]  # Finish remapped-label storage.

    def __len__(self) -> int:
        return len(
            self.indices
        )  # Report only the number of retained directional signs.

    def __getitem__(self, index: int):
        image, original_label = self.base_dataset[
            self.indices[index]
        ]  # Retrieve one retained transformed image and its original class label.
        remapped_label = DIRECTIONAL_GTSRB_LABEL_MAP[
            int(original_label)
        ]  # Convert the original label to an eight-class target index.
        return (
            image,
            remapped_label,
        )  # Return the image and contiguous directional-class label.


def get_gtsrb_directional_group_key(
    directional_dataset: DirectionalGTSRBSubset,
    directional_index: int,
) -> tuple[int, str]:
    """Return the original-class plus sequence/track group for one directional GTSRB image."""
    source_index = int(directional_dataset.indices[directional_index])
    sample_path, original_label = directional_dataset.base_dataset._samples[
        source_index
    ]
    original_label = int(original_label)
    filename_stem = Path(str(sample_path)).stem
    if "_" in filename_stem:
        track_id = filename_stem.split("_")[0]
    else:
        track_id = filename_stem
    return original_label, track_id


# Removed unused validation-related helper: stratified_group_split_indices


# Removed unused validation-related helper: load_or_create_gtsrb_directional_group_split


class NormalizeLikeImageNet100:
    """Normalize a tensor using the source ImageNet-100 pretraining statistics."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return normalize_imagenet(x)


def make_transfer_transform() -> T.Compose:
    """Create deterministic 224 x 224 preprocessing for downstream evaluation."""
    return T.Compose(
        [
            T.Resize(source_resize_size_value),
            T.CenterCrop(source_image_size_value),
            T.ToTensor(),
            NormalizeLikeImageNet100(),
        ]
    )


def make_emnist_transfer_transform() -> T.Compose:
    """Create deterministic high-resolution preprocessing for upright EMNIST."""
    return T.Compose(
        [
            T.Lambda(fix_emnist_orientation),
            T.Resize(source_resize_size_value),
            T.CenterCrop(source_image_size_value),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            NormalizeLikeImageNet100(),
        ]
    )


@torch.no_grad()
def evaluate_classifier_metrics(
    encoder: nn.Module,
    classifier: nn.Module,
    loader: DataLoader,
    device: str,
    num_classes: int,
) -> dict[str, object]:
    """Measure accuracy, balanced accuracy, support, and confusion matrix."""
    encoder.eval()  # Keep the frozen encoder in evaluation mode.
    classifier.eval()  # Keep the linear classifier in evaluation mode.
    confusion = torch.zeros(
        (num_classes, num_classes), dtype=torch.long
    )  # Allocate a target-by-prediction count matrix.
    for x, y in loader:  # Iterate through labeled downstream batches.
        x = x.to(device, non_blocking=True)  # Move images to the selected device.
        y = y.to(device, non_blocking=True)  # Move labels to the selected device.
        logits = classifier(encoder(x))  # Predict target classes from frozen features.
        predictions = logits.argmax(
            dim=1
        ).cpu()  # Convert class predictions to CPU indices.
        targets = y.cpu()  # Convert ground-truth targets to CPU indices.
        for target, prediction in zip(
            targets, predictions
        ):  # Visit each target-prediction pair.
            confusion[int(target), int(prediction)] += (
                1  # Increment its confusion-matrix entry.
            )
    support = confusion.sum(dim=1)  # Count test examples in each target class.
    valid_classes = support > 0  # Mark classes represented in the evaluation split.
    class_accuracy = torch.zeros(
        num_classes, dtype=torch.float32
    )  # Allocate per-class accuracy values.
    class_accuracy[valid_classes] = (
        confusion.diag()[valid_classes].float() / support[valid_classes].float()
    )  # Compute supported per-class accuracy.
    accuracy = float(
        confusion.diag().sum().item() / max(1, confusion.sum().item())
    )  # Compute overall classification accuracy.
    balanced_accuracy = float(
        class_accuracy[valid_classes].mean().item()
    )  # Compute macro-average class accuracy.
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "support": support,
        "confusion_matrix": confusion,
    }  # Return all reporting metrics.


# ============================================================
# Full-label frozen linear evaluation and SimCLR-style supervised transfer baseline
# ============================================================
#
# Frozen linear evaluation uses only 100% target labels. Limited-label
# frozen-linear evaluation is intentionally removed.
#
# The supervised baseline is pretrained on labeled ImageNet-100, then transferred
# with the same frozen-linear and fine-tuning protocols used for SimCLR.
# A separate random-initialization control is retained for limited-label
# end-to-end target training, matching the distinction made in SimCLR.
# No random seed is set.


@dataclass(frozen=True)
class LabelCondition:
    key: str
    label: str
    fraction: float = 1.0
    shots_per_class: int | None = None


STANDARD_LABEL_CONDITIONS = [
    LabelCondition("1pct", "1% labels", 0.01),
    LabelCondition("10pct", "10% labels", 0.10),
    LabelCondition("100pct", "100% labels", 1.00),
]

FULL_LABEL_CONDITIONS = [
    LabelCondition("100pct", "100% labels", 1.00),
]

# EMNIST and CIFAR-10 fine-tuning only: use 0.1% and 1% labels.
LOW_LABEL_FINE_TUNE_CONDITIONS = [
    LabelCondition("0p1pct", "0.1% labels", 0.001),
    LabelCondition("1pct", "1% labels", 0.01),
]


FLOWERS102_LABEL_CONDITIONS = [
    LabelCondition("1shot", "1-shot per class", 1.0, shots_per_class=1),
    LabelCondition("5shot", "5-shot per class", 1.0, shots_per_class=5),
    LabelCondition("full", "Full labels", 1.0, shots_per_class=None),
]

FLOWERS102_FULL_LABEL_CONDITIONS = [
    LabelCondition("full", "Full labels", 1.0, shots_per_class=None),
]


DOWNSTREAM_DATASETS = {
    "imagenet100": TransferDatasetSpec("imagenet100", "ImageNet-100", 100),
    "cifar10": TransferDatasetSpec("cifar10", "CIFAR-10", 10),
    "flowers102": TransferDatasetSpec("flowers102", "Flowers102", 102),
    "gtsrb_directional": TransferDatasetSpec(
        "gtsrb_directional", "GTSRB Directional Signs", 8
    ),
    "emnist_balanced": TransferDatasetSpec(
        "emnist_balanced", "EMNIST Balanced", 47
    ),
}


# Frozen-linear transfer evaluation uses only full target labels.
DOWNSTREAM_LABEL_CONDITIONS = {
    "imagenet100": FULL_LABEL_CONDITIONS,
    "cifar10": FULL_LABEL_CONDITIONS,
    "flowers102": FLOWERS102_FULL_LABEL_CONDITIONS,
    "gtsrb_directional": FULL_LABEL_CONDITIONS,
    "emnist_balanced": FULL_LABEL_CONDITIONS,
}


# Fine-tuning follows the SimCLR-style limited-label protocol.
# It intentionally excludes full-label / 100% fine-tuning.
FINE_TUNE_LABEL_CONDITIONS = {
    "imagenet100": [
        condition
        for condition in STANDARD_LABEL_CONDITIONS
        if condition.key != "100pct"
    ],
    "cifar10": LOW_LABEL_FINE_TUNE_CONDITIONS,
    "flowers102": [
        condition
        for condition in FLOWERS102_LABEL_CONDITIONS
        if condition.key != "full"
    ],
    "gtsrb_directional": [
        LabelCondition("5shot", "5-shot per class", 1.0, shots_per_class=5),
        LabelCondition("50shot", "50-shot per class", 1.0, shots_per_class=50),
    ],
    "emnist_balanced": LOW_LABEL_FINE_TUNE_CONDITIONS,
}


# Fine-tuning includes the supervised source-pretrained encoder, SSL encoders,
# and a separate random-initialization target-training control. Teacher-only
# representations and feature-concatenation controls are frozen-linear only.
FINE_TUNE_MODEL_KEYS = [
    "random_init",
    "supervised_pretrained",
    "supervised_pretrained_no_augmentation",
    "full_bioclr",
    "color_only_bioclr",
    "orientation_only_bioclr",
    "simclr",
    "simclr_no_color_jitter_grayscale",
    "simclr_no_horizontal_flip",
    "simclr_plus_color",
    "simclr_plus_orientation",
    "simclr_plus_color_orientation",
    "augself_color_orientation",
    "rotnet_color_orientation",
]


# Frozen-linear evaluation models. The supervised source-pretrained encoder
# is evaluated exactly like SimCLR: freeze the encoder and train one linear head.
EVAL_MODEL_KEYS = [
    "untrained_frozen_encoder",
    "supervised_pretrained",
    "supervised_pretrained_no_augmentation",
    "color_teacher_representation",
    "orientation_teacher_representation",
    "color_orientation_teacher_concat",
    "full_bioclr",
    "color_only_bioclr",
    "orientation_only_bioclr",
    "simclr",
    "simclr_no_color_jitter_grayscale",
    "simclr_no_horizontal_flip",
    "simclr_plus_color",
    "simclr_plus_orientation",
    "simclr_plus_color_orientation",
    "augself_color_orientation",
    "rotnet_color_orientation",
    "simclr_color_orientation_concat",
]

EVAL_MODEL_LABELS = {
    "untrained_frozen_encoder": "Untrained frozen encoder",
    "random_init": "Random initialization",
    "supervised_pretrained": "Supervised ImageNet-100 pretraining (standard augmentation)",
    "supervised_pretrained_no_augmentation": "Supervised ImageNet-100 pretraining (no augmentation)",
    "color_teacher_representation": "Color teacher representation",
    "orientation_teacher_representation": "Orientation teacher representation",
    "color_orientation_teacher_concat": "Color teacher || orientation teacher",
    "full_bioclr": "BioCLR (color + orientation)",
    "color_only_bioclr": "BioCLR (color only)",
    "orientation_only_bioclr": "BioCLR (orientation only)",
    "simclr": "SimCLR",
    "simclr_no_color_jitter_grayscale": "SimCLR no color jitter/grayscale",
    "simclr_no_horizontal_flip": "SimCLR no horizontal flip",
    "simclr_plus_color": "SimCLR + BioCLR (color only)",
    "simclr_plus_orientation": "SimCLR + BioCLR (orientation only)",
    "simclr_plus_color_orientation": "SimCLR + BioCLR (color + orientation)",
    "augself_color_orientation": "SimCLR + AugSelf (color + orientation)",
    "rotnet_color_orientation": "SimCLR + RotNet (color + orientation)",
    "simclr_color_orientation_concat": "SimCLR || color teacher || orientation teacher",
}

# Backward-compatible names.


@dataclass
class DownstreamEvalConfig:
    """Store settings for high-resolution downstream frozen-linear and fine-tuning evaluations."""

    root: str = target_dataset_root_value
    source_root: str = source_dataset_dir_value
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    original_bioclr_checkpoint_dir: str = checkpoint_dir_value
    baseline_checkpoint_dir: str = baseline_checkpoint_dir_value
    limited_eval_checkpoint_dir: str = limited_eval_checkpoint_dir_value
    fine_tune_checkpoint_dir: str = fine_tune_checkpoint_dir_value
    shared_downstream_split_dir: str = shared_downstream_split_dir_value
    shared_downstream_subset_dir: str = shared_downstream_subset_dir_value
    val_fraction: float = 0.0
    batch_downstream: int = batch_linear_value
    feat_dim: int = feat_dim_value
    lr_linear: float = lr_linear_value
    weight_decay_linear: float = weight_decay_linear_value
    ep_linear_max: int = ep_linear_max_value
    print_every_linear: int = print_every_linear_value
    lr_finetune_encoder: float = lr_finetune_encoder_value
    lr_finetune_head: float = lr_finetune_head_value
    weight_decay_finetune: float = weight_decay_finetune_value
    ep_finetune_max: int = ep_finetune_max_value
    print_every_finetune: int = print_every_finetune_value
    freeze_batchnorm_during_finetune: bool = freeze_batchnorm_during_finetune_value
    lr_random_init: float = lr_random_init_value
    weight_decay_random_init: float = weight_decay_random_init_value
    num_workers: int = num_workers_value
    pin_memory: bool = pin_memory_value
    reuse_saved_models: bool = reuse_saved_models_value
    save_models: bool = save_models_value


def get_downstream_paths(cfg: DownstreamEvalConfig) -> dict[str, Path]:
    """Return source encoder paths, linear-evaluation output paths, and shared downstream split paths."""
    original_bioclr_dir = Path(cfg.original_bioclr_checkpoint_dir)
    baseline_dir = Path(cfg.baseline_checkpoint_dir)
    output_dir = Path(cfg.limited_eval_checkpoint_dir)
    fine_tune_output_dir = Path(cfg.fine_tune_checkpoint_dir)
    shared_split_dir = Path(cfg.shared_downstream_split_dir)
    shared_subset_dir = Path(cfg.shared_downstream_subset_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    fine_tune_output_dir.mkdir(parents=True, exist_ok=True)
    shared_split_dir.mkdir(parents=True, exist_ok=True)
    shared_subset_dir.mkdir(parents=True, exist_ok=True)

    return {
        "original_bioclr_dir": original_bioclr_dir,
        "original_imagenet100_split": original_bioclr_dir
        / "imagenet100_train_all_no_val_split.pt",
        "full_bioclr_student": baseline_dir / "full_bioclr_student_final.pt",
        "baseline_dir": baseline_dir,
        "output_dir": output_dir,
        "fine_tune_output_dir": fine_tune_output_dir,
        "shared_split_dir": shared_split_dir,
        "shared_subset_dir": shared_subset_dir,
    }


def get_pretrained_encoder_candidates(
    model_key: str, paths: dict[str, Path]
) -> list[Path]:
    """Return possible pretrained encoder checkpoint paths for one evaluation model.

    The standard SimCLR row loads simclr_student_final.pt. The no-horizontal-flip
    SimCLR row loads simclr_no_horizontal_flip_student_final.pt.
    """
    if model_key in {"random_init", "untrained_frozen_encoder"}:
        return []

    baseline_dir = paths["baseline_dir"]
    original_dir = paths["original_bioclr_dir"]

    candidate_paths = {
        "supervised_pretrained": [
            baseline_dir
            / "supervised_imagenet100_pretrained_standard_augmentation_final.pt",
        ],
        "supervised_pretrained_no_augmentation": [
            baseline_dir / "supervised_imagenet100_pretrained_no_augmentation_final.pt",
        ],
        "full_bioclr": [
            baseline_dir / "full_bioclr_student_final.pt",
            original_dir / "bioclr_student_final.pt",
        ],
        "color_only_bioclr": [
            baseline_dir / "color_only_bioclr_student_final.pt",
        ],
        "orientation_only_bioclr": [
            baseline_dir / "orientation_only_bioclr_student_final.pt",
        ],
        # Standard SimCLR must use the standard SimCLR checkpoint.
        "simclr": [
            baseline_dir / "simclr_student_final.pt",
        ],
        # This ablation must use its own checkpoint.
        "simclr_no_color_jitter_grayscale": [
            baseline_dir / "simclr_no_color_jitter_grayscale_student_final.pt",
        ],
        # No-horizontal-flip SimCLR must use the no-horizontal-flip checkpoint.
        "simclr_no_horizontal_flip": [
            baseline_dir / "simclr_no_horizontal_flip_student_final.pt",
        ],
        "simclr_plus_color": [
            baseline_dir / "simclr_plus_color_student_final.pt",
        ],
        "simclr_plus_orientation": [
            baseline_dir / "simclr_plus_orientation_student_final.pt",
        ],
        "simclr_plus_color_orientation": [
            baseline_dir / "simclr_plus_color_orientation_student_final.pt",
        ],
        "augself_color_orientation": [
            baseline_dir / "augself_color_orientation_student_final.pt",
        ],
        "rotnet_color_orientation": [
            baseline_dir / "rotnet_color_orientation_student_final.pt",
        ],
        "color_teacher_representation": [
            original_dir / "color_teacher_final.pt",
        ],
        "orientation_teacher_representation": [
            original_dir / "orientation_teacher_final.pt",
        ],
        "color_orientation_teacher_concat": [
            original_dir / "color_teacher_final.pt",
            original_dir / "orientation_teacher_final.pt",
        ],
        "simclr_color_orientation_concat": [
            baseline_dir / "simclr_student_final.pt",
            original_dir / "color_teacher_final.pt",
            original_dir / "orientation_teacher_final.pt",
        ],
    }

    if model_key not in candidate_paths:
        raise KeyError(f"Unknown downstream model key: {model_key}")

    return candidate_paths[model_key]


def is_feature_concat_model(model_key: str) -> bool:
    """Return whether one downstream model concatenates multiple frozen encoder feature vectors."""
    return model_key in {
        "color_orientation_teacher_concat",
        "simclr_color_orientation_concat",
    }


def is_teacher_representation_model(model_key: str) -> bool:
    """Return whether one downstream model directly evaluates one pretrained teacher encoder."""
    return model_key in {
        "color_teacher_representation",
        "orientation_teacher_representation",
    }


def requires_common_source_preprocessing_protocol(model_key: str) -> bool:
    """Return whether a model depends on a source encoder changed by the common-base fix."""
    return model_key in {
        "supervised_pretrained",
        "simclr",
        "simclr_no_color_jitter_grayscale",
        "simclr_no_horizontal_flip",
        "simclr_plus_color",
        "simclr_plus_orientation",
        "simclr_plus_color_orientation",
        "augself_color_orientation",
        "rotnet_color_orientation",
        # This frozen-linear concatenation contains the SimCLR encoder, so it
        # must be invalidated whenever the SimCLR source-preprocessing protocol changes.
        "simclr_color_orientation_concat",
    }


def require_feature_concat_checkpoints(
    model_key: str, paths: dict[str, Path]
) -> dict[str, Path]:
    """Return checkpoints needed for a requested feature-concatenation control."""
    baseline_dir = paths["baseline_dir"]
    original_dir = paths["original_bioclr_dir"]

    if model_key == "color_orientation_teacher_concat":
        concat_paths = {
            "color_teacher": original_dir / "color_teacher_final.pt",
            "orientation_teacher": original_dir / "orientation_teacher_final.pt",
        }

    elif model_key == "simclr_color_orientation_concat":
        concat_paths = {
            "simclr": baseline_dir / "simclr_student_final.pt",
            "color_teacher": original_dir / "color_teacher_final.pt",
            "orientation_teacher": original_dir / "orientation_teacher_final.pt",
        }

    else:
        raise ValueError(f"Unknown feature-concatenation model: {model_key}")

    component_labels = {
        "simclr": "SimCLR student encoder",
        "color_teacher": "color teacher encoder",
        "orientation_teacher": "orientation teacher encoder",
    }

    for component_key, component_path in concat_paths.items():
        require_checkpoint(
            component_path,
            f"{component_labels[component_key]} component for {EVAL_MODEL_LABELS[model_key]}",
        )

    return concat_paths


class FeatureConcatEncoder(nn.Module):
    """Concatenate frozen feature vectors from multiple pretrained encoders."""

    def __init__(self, encoders: dict[str, nn.Module]):
        super().__init__()
        self.encoders = nn.ModuleDict(encoders)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [encoder(x) for encoder in self.encoders.values()]
        return torch.cat(features, dim=1)


def get_downstream_feature_dim(model_key: str, cfg: DownstreamEvalConfig) -> int:
    """Return the classifier input size for a single encoder or the concatenation controls."""
    if model_key == "color_orientation_teacher_concat":
        return 2 * cfg.feat_dim
    if model_key == "simclr_color_orientation_concat":
        return 3 * cfg.feat_dim
    return cfg.feat_dim


def get_pretrained_encoder_path(model_key: str, paths: dict[str, Path]) -> Path | None:
    """Map one single-encoder model condition to an existing ImageNet-100-pretrained encoder checkpoint."""
    if model_key == "random_init":
        return None
    if is_feature_concat_model(model_key):
        return None
    candidates = get_pretrained_encoder_candidates(model_key, paths)
    for source_path in candidates:
        if source_path.exists():
            return source_path
    missing_text = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Missing {EVAL_MODEL_LABELS[model_key]} pretrained encoder checkpoint.\n"
        f"Expected one of:\n{missing_text}\n"
        f"Run Stage 02 first with this same workflow, or copy the correct checkpoint into one of these paths."
    )


def get_dataset_labels(dataset: Dataset) -> list[int]:
    """Read labels from raw datasets or unwrap dataset wrappers before reading labels."""
    if isinstance(dataset, LinearEvalDataset):
        return get_dataset_labels(dataset.base)
    if isinstance(dataset, Subset):
        base_labels = get_dataset_labels(dataset.dataset)
        return [int(base_labels[int(index)]) for index in dataset.indices]
    if hasattr(dataset, "ds"):
        return get_dataset_labels(dataset.ds)
    if hasattr(dataset, "base"):
        return get_dataset_labels(dataset.base)
    if hasattr(dataset, "targets"):
        return [int(target) for target in dataset.targets]
    if hasattr(dataset, "_labels"):
        labels = dataset._labels
        if isinstance(labels, torch.Tensor):
            labels = labels.tolist()
        return [int(label) for label in labels]
    if hasattr(dataset, "labels"):
        labels = dataset.labels
        if isinstance(labels, torch.Tensor):
            labels = labels.tolist()
        return [int(label) for label in labels]
    raise AttributeError(
        f"Cannot infer labels for dataset type {type(dataset).__name__}."
    )


def stratified_fraction_indices(
    dataset: Dataset,
    candidate_indices: list[int],
    fraction: float,
    shots_per_class: int | None = None,
) -> list[int]:
    """Select a class-balanced subset by fraction or by a fixed number of shots per class."""
    if shots_per_class is None and fraction >= 1.0:
        return list(candidate_indices)
    labels = get_dataset_labels(dataset)
    by_class: dict[int, list[int]] = {}
    for index in candidate_indices:
        label = int(labels[index])
        by_class.setdefault(label, []).append(index)
    selected: list[int] = []
    for label in sorted(by_class):
        class_indices = by_class[label]
        permutation = torch.randperm(len(class_indices)).tolist()
        if shots_per_class is not None:
            take = min(int(shots_per_class), len(class_indices))
        else:
            requested = int(round(len(class_indices) * fraction))
            take = max(1, requested)
            take = min(take, len(class_indices))
        selected.extend([class_indices[position] for position in permutation[:take]])
    selected_permutation = torch.randperm(len(selected)).tolist()
    return [selected[position] for position in selected_permutation]


def load_or_create_downstream_subset(
    dataset_key: str,
    label_condition: LabelCondition,
    train_dataset: Dataset,
    candidate_indices: list[int],
    cfg: DownstreamEvalConfig,
    paths: dict[str, Path],
) -> list[int]:
    """Create or reuse one labeled subset for frozen linear evaluation."""
    subset_dir = paths["shared_subset_dir"] / dataset_key
    subset_dir.mkdir(parents=True, exist_ok=True)
    subset_path = (
        subset_dir / f"{label_condition.key}_subset.pt"
    )  # Store one subset per dataset and label condition.
    expected_candidate_count = len(
        candidate_indices
    )  # Record the available train-pool size for metadata checks.
    expected_dataset_count = len(
        train_dataset
    )  # Record the dataset length for metadata checks.
    expected_candidate_indices = [
        int(index) for index in candidate_indices
    ]  # Store the exact train-pool identity, not only its length.

    if subset_path.exists():  # Always reuse a matching shared subset, independent of model-output reuse settings.
        checkpoint = torch.load(
            subset_path, map_location="cpu", weights_only=False
        )  # Load the saved shared subset.
        saved_candidate_indices = checkpoint.get(
            "candidate_indices"
        )  # Load the exact train-pool identity when available.
        metadata_matches = (  # Check whether the saved subset belongs to this exact downstream setup.
            checkpoint.get("dataset") == dataset_key
            and checkpoint.get("condition") == label_condition.key
            and checkpoint.get("fraction") == label_condition.fraction
            and checkpoint.get("shots_per_class") == label_condition.shots_per_class
            and checkpoint.get("candidate_count") == expected_candidate_count
            and checkpoint.get("train_dataset_count") == expected_dataset_count
            and saved_candidate_indices == expected_candidate_indices
        )  # Finish metadata validation.
        if (
            metadata_matches
        ):  # Reuse only when the subset metadata matches the current dataset setup.
            print(
                f"[Checkpoint] Loaded shared {dataset_key} {label_condition.label} subset: {subset_path}"
            )  # Report shared subset reuse.
            return checkpoint[
                "indices"
            ]  # Return exactly the same saved subset indices.
        print(
            f"[Checkpoint] Existing shared {dataset_key} {label_condition.label} subset metadata does not match; creating a new subset."
        )  # Report mismatch before overwriting.

    selected_indices = stratified_fraction_indices(  # Create a class-balanced subset from the shared train pool.
        train_dataset,
        candidate_indices,
        label_condition.fraction,
        label_condition.shots_per_class,
    )  # Finish subset selection.

    if cfg.save_models:  # Save the subset when checkpoint writing is enabled.
        save_checkpoint(
            subset_path,
            {
                "dataset": dataset_key,
                "condition": label_condition.key,
                "fraction": label_condition.fraction,
                "shots_per_class": label_condition.shots_per_class,
                "candidate_count": expected_candidate_count,
                "train_dataset_count": expected_dataset_count,
                "candidate_indices": expected_candidate_indices,
                "indices": selected_indices,
            },
            f"shared {dataset_key} {label_condition.label} subset",
        )  # Save shared subset metadata and indices.

    print(
        f"[Checkpoint] Using shared {dataset_key} {label_condition.label} subset: {subset_path}"
    )  # Report which shared subset path was used.
    return selected_indices  # Return the newly created shared subset.


def build_downstream_base_datasets(
    dataset_key: str,
    cfg: DownstreamEvalConfig,
    paths: dict[str, Path],
) -> tuple[Dataset, list[int], Dataset, TransferDatasetSpec]:
    """Create target train/test datasets with no validation split."""
    if dataset_key == "imagenet100":
        target_spec = DOWNSTREAM_DATASETS["imagenet100"]
        train_dataset = LinearEvalDataset(
            ImageNet100UprightDataset(root=cfg.source_root, train=True)
        )
        test_dataset = LinearEvalDataset(
            ImageNet100UprightDataset(root=cfg.source_root, train=False)
        )
        train_pool_indices = list(range(len(train_dataset)))
        return train_dataset, train_pool_indices, test_dataset, target_spec

    target_spec = DOWNSTREAM_DATASETS[dataset_key]
    transform = make_transfer_transform()

    if dataset_key == "cifar10":
        train_full = torchvision.datasets.CIFAR10(
            root=cfg.root, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=cfg.root, train=False, download=True, transform=transform
        )
        train_pool_indices = list(range(len(train_full)))
        return train_full, train_pool_indices, test_dataset, target_spec

    if dataset_key == "emnist_balanced":
        emnist_transform = make_emnist_transfer_transform()
        train_full = torchvision.datasets.EMNIST(
            root=cfg.root,
            split="balanced",
            train=True,
            download=True,
            transform=emnist_transform,
        )
        test_dataset = torchvision.datasets.EMNIST(
            root=cfg.root,
            split="balanced",
            train=False,
            download=True,
            transform=emnist_transform,
        )
        train_pool_indices = list(range(len(train_full)))
        return train_full, train_pool_indices, test_dataset, target_spec

    if dataset_key == "flowers102":
        train_dataset = torchvision.datasets.Flowers102(
            root=cfg.root, split="train", download=True, transform=transform
        )
        test_dataset = torchvision.datasets.Flowers102(
            root=cfg.root, split="test", download=True, transform=transform
        )
        train_pool_indices = list(range(len(train_dataset)))
        return train_dataset, train_pool_indices, test_dataset, target_spec

    if dataset_key == "gtsrb_directional":
        full_train_source = torchvision.datasets.GTSRB(
            root=cfg.root, split="train", download=True, transform=transform
        )
        full_test_source = torchvision.datasets.GTSRB(
            root=cfg.root, split="test", download=True, transform=transform
        )
        train_full = DirectionalGTSRBSubset(full_train_source)
        test_dataset = DirectionalGTSRBSubset(full_test_source)
        train_pool_indices = list(range(len(train_full)))
        return train_full, train_pool_indices, test_dataset, target_spec

    raise ValueError(f"Unsupported downstream dataset: {dataset_key}")


def build_downstream_loaders(
    dataset_key: str,
    label_condition: LabelCondition,
    cfg: DownstreamEvalConfig,
    paths: dict[str, Path],
) -> tuple[DataLoader, DataLoader, TransferDatasetSpec, int]:
    """Construct one matched label-fraction training set and one test set. No validation set is used."""
    train_full, train_pool_indices, test_dataset, target_spec = (
        build_downstream_base_datasets(dataset_key, cfg, paths)
    )
    selected_indices = load_or_create_downstream_subset(
        dataset_key, label_condition, train_full, train_pool_indices, cfg, paths
    )
    selected_train_dataset = Subset(train_full, selected_indices)
    train_loader = DataLoader(
        selected_train_dataset,
        batch_size=cfg.batch_downstream,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_downstream,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    print(
        f"[{target_spec.label} | {label_condition.label} | fixed-epoch frozen linear] TRAIN={len(selected_train_dataset)} | VAL=0 | TEST={len(test_dataset)}"
    )
    return train_loader, test_loader, target_spec, len(selected_train_dataset)


def load_color_teacher_encoder(
    checkpoint_path: Path, cfg: DownstreamEvalConfig, label: str
) -> nn.Module:
    """Load the encoder part of the pretrained color teacher."""
    checkpoint = load_checkpoint(checkpoint_path, cfg.device, label)
    color_model = ColorPathway(feat_dim=cfg.feat_dim)
    color_model.load_state_dict(checkpoint["model_state_dict"])
    return color_model.encoder


def load_orientation_teacher_encoder(
    checkpoint_path: Path, cfg: DownstreamEvalConfig, label: str
) -> nn.Module:
    """Load the encoder part of the pretrained orientation teacher."""
    checkpoint = load_checkpoint(checkpoint_path, cfg.device, label)
    orientation_model = OrientPathway(feat_dim=cfg.feat_dim)
    orientation_model.load_state_dict(checkpoint["model_state_dict"])
    return orientation_model.encoder


def initialize_downstream_encoder(
    model_key: str, cfg: DownstreamEvalConfig, paths: dict[str, Path]
) -> nn.Module:
    """Create a random encoder, restore one pretrained encoder, evaluate a teacher encoder, or build a feature-concatenation control."""
    if model_key in {"random_init", "untrained_frozen_encoder"}:
        untrained_path = (
            paths["baseline_dir"] / "untrained_backbone.pt"
        )  # Use one shared random initialization across downstream label conditions.
        encoder = (
            make_resnet18_encoder()
        )  # Create the ImageNet-style ResNet-18 encoder.
        if (
            untrained_path.exists()
        ):  # Reuse the same random backbone whenever it has already been saved.
            checkpoint = load_checkpoint(
                untrained_path, cfg.device, "shared untrained backbone"
            )  # Load the shared random control.
            encoder.load_state_dict(
                checkpoint["student_encoder_state_dict"]
            )  # Restore the shared random encoder weights.
        elif cfg.save_models:  # Save the first random control so later label conditions use the same representation.
            save_checkpoint(
                untrained_path,
                {
                    "dataset": source_dataset_name_value,
                    "stage": "shared_downstream_random_initialization",
                    "student_encoder_state_dict": encoder.state_dict(),
                },
                "shared untrained backbone",
            )  # Store the random-feature control.
        return encoder  # Return the shared random initialization.

    if model_key == "color_teacher_representation":
        source_path = get_pretrained_encoder_path(model_key, paths)
        return load_color_teacher_encoder(
            source_path, cfg, "color teacher representation encoder"
        )

    if model_key == "orientation_teacher_representation":
        source_path = get_pretrained_encoder_path(model_key, paths)
        return load_orientation_teacher_encoder(
            source_path, cfg, "orientation teacher representation encoder"
        )

    if is_feature_concat_model(model_key):
        concat_paths = require_feature_concat_checkpoints(model_key, paths)
        encoders: dict[str, nn.Module] = {}

        if "simclr" in concat_paths:
            simclr_checkpoint = load_checkpoint(
                concat_paths["simclr"],
                cfg.device,
                "SimCLR student encoder component for feature concatenation",
            )
            simclr_encoder = make_resnet18_encoder()
            simclr_encoder.load_state_dict(
                simclr_checkpoint["student_encoder_state_dict"]
            )
            encoders["simclr"] = simclr_encoder

        if "color_teacher" in concat_paths:
            encoders["color_teacher"] = load_color_teacher_encoder(
                concat_paths["color_teacher"],
                cfg,
                "color teacher encoder component for feature concatenation",
            )

        if "orientation_teacher" in concat_paths:
            encoders["orientation_teacher"] = load_orientation_teacher_encoder(
                concat_paths["orientation_teacher"],
                cfg,
                "orientation teacher encoder component for feature concatenation",
            )

        return FeatureConcatEncoder(encoders)

    encoder = make_resnet18_encoder()
    source_path = get_pretrained_encoder_path(model_key, paths)
    if source_path is not None:
        checkpoint = load_checkpoint(
            source_path,
            cfg.device,
            f"{EVAL_MODEL_LABELS[model_key]} pretrained encoder",
        )
        encoder_state_dict = checkpoint.get("student_encoder_state_dict")
        if encoder_state_dict is None:
            encoder_state_dict = checkpoint.get("encoder_state_dict")
        if encoder_state_dict is None:
            raise KeyError(
                f"Checkpoint {source_path} does not contain student_encoder_state_dict "
                f"or encoder_state_dict."
            )
        encoder.load_state_dict(encoder_state_dict)
    return encoder


@torch.no_grad()
def evaluate_model_metrics(
    encoder: nn.Module,
    classifier: nn.Module,
    loader: DataLoader,
    device: str,
    num_classes: int,
) -> dict[str, object]:
    """Evaluate an encoder plus classifier and return accuracy metrics."""
    return evaluate_classifier_metrics(encoder, classifier, loader, device, num_classes)


@gpu_cleanup_after
def train_frozen_linear_one_model(
    model_key: str,
    dataset_key: str,
    label_condition: LabelCondition,
    train_loader: DataLoader,
    test_loader: DataLoader,
    target_spec: TransferDatasetSpec,
    cfg: DownstreamEvalConfig,
    paths: dict[str, Path],
) -> dict[str, object]:
    """Train one frozen linear classifier for fixed epochs with no validation and no early stopping."""
    model_label = EVAL_MODEL_LABELS[model_key]
    output_dir = paths["output_dir"] / dataset_key / label_condition.key
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{model_key}_full_linear_final.pt"
    final_train_loss = float("nan")
    encoder = initialize_downstream_encoder(model_key, cfg, paths).to(cfg.device)
    classifier = nn.Linear(
        get_downstream_feature_dim(model_key, cfg), target_spec.num_classes
    ).to(cfg.device)

    reuse_downstream_checkpoint = checkpoint_path.exists() and cfg.reuse_saved_models
    if reuse_downstream_checkpoint and requires_common_source_preprocessing_protocol(model_key):
        checkpoint_metadata = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        reuse_downstream_checkpoint = (
            checkpoint_metadata.get("source_input_preprocessing_protocol")
            == common_source_preprocessing_protocol_value
        )
        del checkpoint_metadata
        if not reuse_downstream_checkpoint:
            print(
                f"[{model_label} | {target_spec.label}] Existing downstream checkpoint "
                "came from a source encoder trained before common base preprocessing; retraining."
            )

    if reuse_downstream_checkpoint and model_key == "rotnet_color_orientation":
        checkpoint_metadata = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        reuse_downstream_checkpoint = (
            checkpoint_metadata.get("source_rotnet_orientation_sampling")
            == "one_uniform_random_right_angle_rotation_per_source_image_per_fetch"
            and checkpoint_metadata.get("source_rotnet_auxiliary_input_protocol")
            == "same_common_224x224_base_as_bioclr_rotation_only"
        )
        del checkpoint_metadata
        if not reuse_downstream_checkpoint:
            print(
                f"[{model_label} | {target_spec.label}] Existing downstream RotNet "
                "checkpoint came from an older RotNet sampling or auxiliary-input protocol; retraining."
            )

    if reuse_downstream_checkpoint:
        checkpoint = load_checkpoint(
            checkpoint_path,
            cfg.device,
            f"{model_label} {target_spec.label} fixed-epoch linear head",
        )
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        classifier.load_state_dict(checkpoint["classifier_state_dict"])
        final_train_loss = float(checkpoint.get("final_train_loss", float("nan")))
    else:
        encoder.eval()
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=cfg.lr_linear,
            weight_decay=cfg.weight_decay_linear,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.ep_linear_max
        )
        print(
            f"[{target_spec.label} | {label_condition.label} | {model_label}] Fixed-epoch frozen linear evaluation, no validation."
        )
        for epoch in range(1, cfg.ep_linear_max + 1):
            encoder.eval()
            classifier.train()
            total_loss = 0.0
            example_count = 0
            for x, y in train_loader:
                x = x.to(cfg.device, non_blocking=True)
                y = y.to(cfg.device, non_blocking=True)
                with torch.no_grad():
                    features = encoder(x)
                logits = classifier(features)
                loss = F.cross_entropy(logits, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                batch_size = x.size(0)
                total_loss += loss.item() * batch_size
                example_count += batch_size
            scheduler.step()
            final_train_loss = total_loss / max(1, example_count)
            if (
                epoch == 1
                or epoch % cfg.print_every_linear == 0
                or epoch == cfg.ep_linear_max
            ):
                print(
                    f"[{target_spec.label} | {label_condition.label} | {model_label}] Linear Epoch {epoch:03d}/{cfg.ep_linear_max:03d} | "
                    f"train_loss={final_train_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.6f}"
                )
        if cfg.save_models:
            save_checkpoint(
                checkpoint_path,
                {
                    "dataset": dataset_key,
                    "label_condition": label_condition.key,
                    "model_key": model_key,
                    "model_label": model_label,
                    "encoder_state_dict": encoder.state_dict(),
                    "classifier_state_dict": classifier.state_dict(),
                    "final_epoch": cfg.ep_linear_max,
                    "final_train_loss": final_train_loss,
                    "source_input_preprocessing_protocol": (
                        common_source_preprocessing_protocol_value
                        if requires_common_source_preprocessing_protocol(model_key)
                        else None
                    ),
                    "source_rotnet_orientation_sampling": (
                        "one_uniform_random_right_angle_rotation_per_source_image_per_fetch"
                        if model_key == "rotnet_color_orientation"
                        else None
                    ),
                    "source_rotnet_auxiliary_input_protocol": (
                        "same_common_224x224_base_as_bioclr_rotation_only"
                        if model_key == "rotnet_color_orientation"
                        else None
                    ),
                    "protocol": "fixed_epoch_no_validation_no_early_stopping_full_label_frozen_linear",
                },
                f"{model_label} {target_spec.label} fixed-epoch frozen-linear model",
            )

    test_metrics = evaluate_model_metrics(
        encoder, classifier, test_loader, cfg.device, target_spec.num_classes
    )
    print(
        f"[{target_spec.label} | {label_condition.label} | {model_label}] Test accuracy={test_metrics['accuracy']:.4f} | Test balanced accuracy={test_metrics['balanced_accuracy']:.4f}"
    )
    return {
        "dataset": dataset_key,
        "label_condition": label_condition.key,
        "label_description": label_condition.label,
        "model_key": model_key,
        "model": model_label,
        "accuracy": float(test_metrics["accuracy"]),
        "balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "final_train_loss": float(final_train_loss),
        "evaluation_type": "frozen_linear_full_label",
    }


def model_checkpoint_status(model_key: str, paths: dict[str, Path]) -> tuple[bool, str]:
    """Return whether a downstream model has all required pretrained checkpoints."""
    if model_key in {"random_init", "untrained_frozen_encoder"}:
        return True, "no pretrained checkpoint required"

    candidates = get_pretrained_encoder_candidates(model_key, paths)

    if is_feature_concat_model(model_key):
        missing_paths = [path for path in candidates if not path.exists()]
        if missing_paths:
            missing_text = "; ".join(str(path) for path in missing_paths)
            return False, f"missing component checkpoint(s): {missing_text}"

        # The SimCLR+teacher concatenation inherits the source protocol of its
        # SimCLR component. Do not allow an old pre-fix SimCLR encoder to enter
        # a newly trained concatenation control merely because the files exist.
        if model_key == "simclr_color_orientation_concat":
            simclr_path = paths["baseline_dir"] / "simclr_student_final.pt"
            simclr_checkpoint = torch.load(
                simclr_path, map_location="cpu", weights_only=False
            )
            simclr_protocol_matches = (
                simclr_checkpoint.get("source_input_preprocessing_protocol")
                == common_source_preprocessing_protocol_value
            )
            del simclr_checkpoint
            if not simclr_protocol_matches:
                return (
                    False,
                    "SimCLR component exists but uses the pre-fix source preprocessing "
                    "protocol; rerun Stage 02",
                )

        return True, "all feature-concat component checkpoints found"

    existing_paths = [path for path in candidates if path.exists()]
    if existing_paths:
        selected_path = existing_paths[0]
        if requires_common_source_preprocessing_protocol(model_key):
            checkpoint_metadata = torch.load(selected_path, map_location="cpu", weights_only=False)
            protocol_matches = (
                checkpoint_metadata.get("source_input_preprocessing_protocol")
                == common_source_preprocessing_protocol_value
            )
            if model_key == "rotnet_color_orientation":
                protocol_matches = protocol_matches and (
                    checkpoint_metadata.get("rotnet_orientation_sampling")
                    == "one_uniform_random_right_angle_rotation_per_source_image_per_fetch"
                ) and (
                    checkpoint_metadata.get("rotnet_auxiliary_input_protocol")
                    == "same_common_224x224_base_as_bioclr_rotation_only"
                )
            del checkpoint_metadata
            if not protocol_matches:
                return (
                    False,
                    "checkpoint exists but uses the pre-fix source preprocessing protocol; rerun Stage 02",
                )
        return True, f"using {selected_path}"

    candidate_text = "; ".join(str(path) for path in candidates)
    return False, f"missing pretrained checkpoint; expected one of: {candidate_text}"


def get_available_eval_model_keys(paths: dict[str, Path]) -> list[str]:
    """Return only evaluation models whose required checkpoints are available."""
    available_model_keys: list[str] = []
    skipped_messages: list[str] = []

    for model_key in EVAL_MODEL_KEYS:
        is_available, status_message = model_checkpoint_status(model_key, paths)

        if is_available:
            available_model_keys.append(model_key)
            print(f"[Model available] {EVAL_MODEL_LABELS[model_key]}: {status_message}")
        else:
            skipped_messages.append(f"{EVAL_MODEL_LABELS[model_key]}: {status_message}")

    if skipped_messages:
        print(
            "[Model skipped] Some evaluation models are unavailable and will be skipped:"
        )
        for message in skipped_messages:
            print(f"  - {message}")

    if not available_model_keys:
        raise FileNotFoundError(
            "No downstream evaluation models are available. "
            "At least one model checkpoint or the untrained-frozen-encoder control is required."
        )

    return available_model_keys


def check_pretrained_checkpoints_before_evaluation(paths: dict[str, Path]) -> None:
    """Backward-compatible check function.

    This no longer requires every pretrained model. It prints available/skipped models
    and only raises if no model can be evaluated.
    """
    get_available_eval_model_keys(paths)


def run_full_linear_eval_dataset(
    dataset_key: str, cfg: DownstreamEvalConfig
) -> list[dict[str, object]]:
    """Run 100%-label frozen-linear transfer for all available pretrained encoders.

    The supervised baseline is the ImageNet-100 source-supervised encoder, not a
    target-dataset model trained from scratch. It is frozen and evaluated with
    the identical linear-head protocol used for SimCLR and BioCLR.
    """
    paths = get_downstream_paths(cfg)
    available_model_keys = get_available_eval_model_keys(paths)
    results: list[dict[str, object]] = []

    label_conditions = DOWNSTREAM_LABEL_CONDITIONS[dataset_key]
    if len(label_conditions) != 1:
        raise ValueError(
            f"Full-label linear evaluation expected exactly one label condition for {dataset_key}."
        )

    label_condition = label_conditions[0]
    train_loader, test_loader, target_spec, _train_size = build_downstream_loaders(
        dataset_key,
        label_condition,
        cfg,
        paths,
    )

    for model_key in available_model_keys:
        result = train_frozen_linear_one_model(
            model_key,
            dataset_key,
            label_condition,
            train_loader,
            test_loader,
            target_spec,
            cfg,
            paths,
        )
        results.append(result)

    results_dir = paths["output_dir"] / dataset_key
    results_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_models:
        results_csv_path = results_dir / f"{dataset_key}_full_frozen_linear_results.csv"
        with results_csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "dataset",
                    "label_condition",
                    "label_description",
                    "model_key",
                    "model",
                    "accuracy",
                    "balanced_accuracy",
                    "final_train_loss",
                    "evaluation_type",
                ],
            )
            writer.writeheader()
            writer.writerows(results)
        save_checkpoint(
            results_dir / f"{dataset_key}_full_frozen_linear_results.pt",
            {
                "results": results,
                "evaluated_model_keys": available_model_keys,
                "all_requested_model_keys": EVAL_MODEL_KEYS,
                "protocol": "full_label_frozen_linear_with_source_supervised_baseline",
            },
            f"{dataset_key} full-label frozen-linear transfer results",
        )
        print(f"[Full Frozen Linear Results] Saved: {results_csv_path}")
    return results


# Backward-compatible alias: older stage files that call the previous limited-label
# function now run full-label frozen-linear evaluation only.
run_limited_linear_eval_dataset = run_full_linear_eval_dataset


def print_full_linear_results(
    results: list[dict[str, object]], dataset_label: str
) -> None:
    """Print full-label frozen-linear transfer results, including source-supervised pretraining."""
    print(f"\n=== {dataset_label} Full-Label Frozen Linear Transfer Results ===")
    print(
        f"{'Label Condition':<22} {'Model':<40} {'Type':<36} {'Accuracy':>12} {'Bal. Acc.':>14}"
    )
    print("-" * 130)
    for row in results:
        print(
            f"{str(row['label_description']):<22} "
            f"{str(row['model']):<40} "
            f"{str(row.get('evaluation_type', '')):<36} "
            f"{float(row['accuracy']):>12.4f} "
            f"{float(row['balanced_accuracy']):>14.4f}"
        )


# Backward-compatible alias for older stage files.
print_limited_linear_results = print_full_linear_results


# ============================================================
# Limited-label fine-tuning evaluation
# ============================================================
#
# This section uses dataset-specific limited-label downstream training subsets.
# The encoder is not
# frozen. The encoder and classification head are both optimized for a fixed
# number of epochs. No validation set and no early stopping are used.


def set_batchnorm_eval(module: nn.Module) -> None:
    """Keep BatchNorm layers in eval mode during fine-tuning when requested."""
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        module.eval()


@gpu_cleanup_after
def train_finetune_one_model(
    model_key: str,
    dataset_key: str,
    label_condition: LabelCondition,
    train_loader: DataLoader,
    test_loader: DataLoader,
    target_spec: TransferDatasetSpec,
    cfg: DownstreamEvalConfig,
    paths: dict[str, Path],
    output_root_key: str = "fine_tune_output_dir",
    checkpoint_suffix: str = "finetune_final",
) -> dict[str, object]:
    """Fine-tune one source-pretrained encoder or train the random-init control."""
    model_label = EVAL_MODEL_LABELS[model_key]
    is_random_init = model_key == "random_init"

    training_description = (
        "target training from random initialization"
        if is_random_init
        else "fine-tuning a source-pretrained encoder"
    )
    epoch_label = "Random-Init Epoch" if is_random_init else "FineTune Epoch"
    test_label = "Random-init" if is_random_init else "FineTune"
    checkpoint_model_description = (
        "fixed-epoch random-initialization target model"
        if is_random_init
        else "fixed-epoch fine-tuned pretrained model"
    )

    output_dir = paths[output_root_key] / dataset_key / label_condition.key
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{model_key}_{checkpoint_suffix}.pt"

    encoder = initialize_downstream_encoder(model_key, cfg, paths).to(cfg.device)
    classifier = nn.Linear(
        get_downstream_feature_dim(model_key, cfg),
        target_spec.num_classes,
    ).to(cfg.device)

    reuse_downstream_checkpoint = checkpoint_path.exists() and cfg.reuse_saved_models
    if reuse_downstream_checkpoint and requires_common_source_preprocessing_protocol(model_key):
        checkpoint_metadata = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        reuse_downstream_checkpoint = (
            checkpoint_metadata.get("source_input_preprocessing_protocol")
            == common_source_preprocessing_protocol_value
        )
        del checkpoint_metadata
        if not reuse_downstream_checkpoint:
            print(
                f"[{model_label} | {target_spec.label}] Existing downstream checkpoint "
                "came from a source encoder trained before common base preprocessing; retraining."
            )

    if reuse_downstream_checkpoint and model_key == "rotnet_color_orientation":
        checkpoint_metadata = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        reuse_downstream_checkpoint = (
            checkpoint_metadata.get("source_rotnet_orientation_sampling")
            == "one_uniform_random_right_angle_rotation_per_source_image_per_fetch"
            and checkpoint_metadata.get("source_rotnet_auxiliary_input_protocol")
            == "same_common_224x224_base_as_bioclr_rotation_only"
        )
        del checkpoint_metadata
        if not reuse_downstream_checkpoint:
            print(
                f"[{model_label} | {target_spec.label}] Existing fine-tuned RotNet "
                "checkpoint came from an older RotNet sampling or auxiliary-input protocol; retraining."
            )

    if reuse_downstream_checkpoint:
        checkpoint = load_checkpoint(
            checkpoint_path,
            cfg.device,
            f"{model_label} {target_spec.label} {checkpoint_model_description}",
        )
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        classifier.load_state_dict(checkpoint["classifier_state_dict"])
        final_train_loss = float(checkpoint.get("final_train_loss", float("nan")))
    else:
        for parameter in encoder.parameters():
            parameter.requires_grad = True
        for parameter in classifier.parameters():
            parameter.requires_grad = True

        if is_random_init:
            encoder_lr = cfg.lr_random_init
            head_lr = cfg.lr_random_init
            optimizer_weight_decay = cfg.weight_decay_random_init
        else:
            encoder_lr = cfg.lr_finetune_encoder
            head_lr = cfg.lr_finetune_head
            optimizer_weight_decay = cfg.weight_decay_finetune

        optimizer = torch.optim.Adam(
            [
                {"params": encoder.parameters(), "lr": encoder_lr},
                {"params": classifier.parameters(), "lr": head_lr},
            ],
            weight_decay=optimizer_weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg.ep_finetune_max,
        )

        print(
            f"[{target_spec.label} | {label_condition.label} | {model_label}] "
            f"Fixed-epoch {training_description}, no validation. "
            f"TRAIN={len(train_loader.dataset)} | TEST={len(test_loader.dataset)}"
        )

        final_train_loss = float("nan")
        for epoch in range(1, cfg.ep_finetune_max + 1):
            encoder.train()
            classifier.train()

            # Randomly initialized encoders need to learn BatchNorm statistics.
            # All source-pretrained encoders, including the supervised baseline,
            # follow the same optional BatchNorm-freezing policy.
            if not is_random_init and cfg.freeze_batchnorm_during_finetune:
                encoder.apply(set_batchnorm_eval)

            total_loss = 0.0
            example_count = 0
            for x, y in train_loader:
                x = x.to(cfg.device, non_blocking=True)
                y = y.to(cfg.device, non_blocking=True)

                logits = classifier(encoder(x))
                loss = F.cross_entropy(logits, y)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                batch_size = x.size(0)
                total_loss += loss.item() * batch_size
                example_count += batch_size

            scheduler.step()
            final_train_loss = total_loss / max(1, example_count)

            if (
                epoch == 1
                or epoch % cfg.print_every_finetune == 0
                or epoch == cfg.ep_finetune_max
            ):
                current_encoder_lr = optimizer.param_groups[0]["lr"]
                current_head_lr = optimizer.param_groups[1]["lr"]
                print(
                    f"[{target_spec.label} | {label_condition.label} | {model_label}] "
                    f"{epoch_label} {epoch:03d}/{cfg.ep_finetune_max:03d} | "
                    f"train_loss={final_train_loss:.4f} | "
                    f"encoder_lr={current_encoder_lr:.6f} | "
                    f"head_lr={current_head_lr:.6f}"
                )

        if cfg.save_models:
            save_checkpoint(
                checkpoint_path,
                {
                    "dataset": dataset_key,
                    "label_condition": label_condition.key,
                    "model_key": model_key,
                    "model_label": model_label,
                    "encoder_state_dict": encoder.state_dict(),
                    "classifier_state_dict": classifier.state_dict(),
                    "final_epoch": cfg.ep_finetune_max,
                    "final_train_loss": final_train_loss,
                    "initial_encoder_lr": encoder_lr,
                    "initial_head_lr": head_lr,
                    "weight_decay": optimizer_weight_decay,
                    "freeze_batchnorm_during_finetune": (
                        cfg.freeze_batchnorm_during_finetune
                    ),
                    "source_input_preprocessing_protocol": (
                        common_source_preprocessing_protocol_value
                        if requires_common_source_preprocessing_protocol(model_key)
                        else None
                    ),
                    "source_rotnet_orientation_sampling": (
                        "one_uniform_random_right_angle_rotation_per_source_image_per_fetch"
                        if model_key == "rotnet_color_orientation"
                        else None
                    ),
                    "source_rotnet_auxiliary_input_protocol": (
                        "same_common_224x224_base_as_bioclr_rotation_only"
                        if model_key == "rotnet_color_orientation"
                        else None
                    ),
                    "batchnorm_frozen_this_run": bool(
                        not is_random_init and cfg.freeze_batchnorm_during_finetune
                    ),
                    "protocol": (
                        "fixed_epoch_no_validation_no_early_stopping_"
                        "limited_label_pretrained_finetune_or_random_init"
                    ),
                },
                f"{model_label} {target_spec.label} {checkpoint_model_description}",
            )

    test_metrics = evaluate_model_metrics(
        encoder,
        classifier,
        test_loader,
        cfg.device,
        target_spec.num_classes,
    )
    print(
        f"[{target_spec.label} | {label_condition.label} | {model_label}] "
        f"{test_label} test accuracy={test_metrics['accuracy']:.4f} | "
        f"{test_label} test balanced accuracy="
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    return {
        "dataset": dataset_key,
        "label_condition": label_condition.key,
        "label_description": label_condition.label,
        "model_key": model_key,
        "model": model_label,
        "accuracy": float(test_metrics["accuracy"]),
        "balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "final_train_loss": float(final_train_loss),
        "evaluation_type": (
            "random_initialization_target_training"
            if is_random_init
            else "pretrained_encoder_finetune"
        ),
    }


def run_limited_finetune_eval_dataset(
    dataset_key: str, cfg: DownstreamEvalConfig
) -> list[dict[str, object]]:
    """Run fixed-epoch limited-label fine-tuning for available single-encoder models on one dataset."""
    paths = get_downstream_paths(cfg)
    available_model_keys = ["random_init"] + [
        model_key
        for model_key in get_available_eval_model_keys(paths)
        if model_key in FINE_TUNE_MODEL_KEYS
    ]
    skipped_finetune_keys = [
        model_key
        for model_key in EVAL_MODEL_KEYS
        if model_key not in FINE_TUNE_MODEL_KEYS
    ]
    if skipped_finetune_keys:
        print(
            "[FineTune skipped] These frozen-linear-only controls are not fine-tuned:"
        )
        for model_key in skipped_finetune_keys:
            print(f"  - {EVAL_MODEL_LABELS[model_key]}")
    results: list[dict[str, object]] = []

    for label_condition in FINE_TUNE_LABEL_CONDITIONS[dataset_key]:
        train_loader, test_loader, target_spec, _train_size = build_downstream_loaders(
            dataset_key, label_condition, cfg, paths
        )
        for model_key in available_model_keys:
            result = train_finetune_one_model(
                model_key,
                dataset_key,
                label_condition,
                train_loader,
                test_loader,
                target_spec,
                cfg,
                paths,
            )
            results.append(result)

    results_dir = paths["fine_tune_output_dir"] / dataset_key
    results_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_models:
        results_csv_path = results_dir / f"{dataset_key}_finetune_results.csv"
        with results_csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "dataset",
                    "label_condition",
                    "label_description",
                    "model_key",
                    "model",
                    "accuracy",
                    "balanced_accuracy",
                    "final_train_loss",
                    "evaluation_type",
                ],
            )
            writer.writeheader()
            writer.writerows(results)
        save_checkpoint(
            results_dir / f"{dataset_key}_finetune_results.pt",
            {
                "results": results,
                "evaluated_model_keys": available_model_keys,
                "all_requested_model_keys": FINE_TUNE_MODEL_KEYS,
                "protocol": "fixed_epoch_no_validation_no_early_stopping_limited_label_finetune_dataset_specific_single_encoder_models",
            },
            f"{dataset_key} fixed-epoch fine-tuning results",
        )
        print(f"[FineTune Results] Saved: {results_csv_path}")
    return results


def print_limited_finetune_results(
    results: list[dict[str, object]], dataset_label: str
) -> None:
    """Print limited-label fine-tuning results."""
    print(f"\n=== {dataset_label} Limited-Label Fine-Tuning Results ===")
    print(
        f"{'Label Condition':<22} {'Model':<36} {'Type':<30} {'Accuracy':>12} {'Bal. Acc.':>14}"
    )
    print("-" * 120)
    for row in results:
        print(
            f"{str(row['label_description']):<22} "
            f"{str(row['model']):<36} "
            f"{str(row.get('evaluation_type', '')):<30} "
            f"{float(row['accuracy']):>12.4f} "
            f"{float(row['balanced_accuracy']):>14.4f}"
        )


# ============================================================
# Stage Output Logging
# ============================================================
#
# Every numbered stage script calls run_logged_stage so printed epoch progress,
# final results, checkpoint messages, and tracebacks are written ONLY to log files.
# Nothing is intentionally echoed to the Jupyter notebook output during normal runs.
#
# Logging policy:
#   - Each stage-specific log is overwritten on rerun.
#   - The combined all_results.log is reset when Stage 01 starts a fresh full workflow.
#   - Later stages append to all_results.log so a full sequential run keeps one combined record.


class MultiLogWriter:
    """Write the same output text to multiple log files without echoing to Jupyter."""

    def __init__(self, *streams):
        self.streams = streams  # Store only opened log-file streams.

    def write(self, text: str) -> int:
        for stream in self.streams:  # Visit every log destination.
            stream.write(text)  # Write the same output to this log file.
            stream.flush()  # Flush immediately so long-running training progress is preserved.
        return len(text)  # Report how many characters were accepted.

    def flush(self) -> None:
        for stream in self.streams:  # Visit every log destination.
            stream.flush()  # Flush buffered output immediately.


def run_logged_stage(stage_name: str, stage_function) -> None:
    """Run one numbered experiment stage while sending stdout/stderr only to log files."""
    log_dir = Path(
        "./logs"
    )  # Store log files relative to the folder from which the workflow is run.
    log_dir.mkdir(
        parents=True, exist_ok=True
    )  # Create the log directory when it does not yet exist.
    stage_log_path = (
        log_dir / f"{stage_name}.log"
    )  # Define one log file dedicated to this stage.
    combined_log_path = (
        log_dir / "all_results.log"
    )  # Define one cumulative log across every stage.
    run_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )  # Record when this stage execution begins.

    stage_log_mode = (
        "w" if clear_stage_log_on_rerun_value else "a"
    )  # Clear this stage's previous log by default.
    combined_log_mode = (
        "a"  # Append later stages to the combined workflow log by default.
    )
    if clear_combined_log_when_stage01_starts_value and stage_name.startswith("01_"):
        combined_log_mode = (
            "w"  # Clear the combined log at the beginning of a fresh full workflow.
        )

    with (
        stage_log_path.open(stage_log_mode, encoding="utf-8") as stage_log,
        combined_log_path.open(combined_log_mode, encoding="utf-8") as combined_log,
    ):  # Open logs using the configured overwrite/append policy.
        stdout_logger = MultiLogWriter(
            stage_log, combined_log
        )  # Send standard output only to the stage and combined logs.
        stderr_logger = MultiLogWriter(
            stage_log, combined_log
        )  # Send standard errors only to the stage and combined logs.
        with (
            redirect_stdout(stdout_logger),
            redirect_stderr(stderr_logger),
        ):  # Capture all output generated during this stage only.
            print("\n" + "=" * 100)  # Mark the beginning of this stage in both logs.
            print(
                f"START STAGE: {stage_name} | {run_time}"
            )  # Record the stage identifier and start time.
            print(
                f"STAGE LOG FILE: {stage_log_path}"
            )  # Record the stage-specific output location.
            print(
                f"COMBINED LOG FILE: {combined_log_path}"
            )  # Record the cumulative output location.
            print("=" * 100)  # Finish the stage-start header.
            try:  # Run the stage while ensuring failures are also written to the logs.
                stage_function()  # Execute the training or evaluation stage body.
            except Exception:  # Handle any failure generated by the stage body.
                print(
                    f"\nSTAGE FAILED: {stage_name}"
                )  # Mark the stage as failed in the logs.
                traceback.print_exc()  # Write the full Python traceback into both log files.
                raise  # Re-raise so the notebook cell still fails if the stage fails.
            else:  # Handle successful completion of the stage body.
                finish_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )  # Record when the stage completed.
                print(
                    f"\nFINISHED STAGE: {stage_name} | {finish_time}"
                )  # Mark successful completion in the logs.
                print("=" * 100)  # Finish this run's log section.
            finally:
                release_gpu_memory()


# ============================================================
# Old names (kept so existing stage scripts still run)
# ============================================================
# The encoders use ImageNet statistics and inputs; the CIFAR names below are
# historical. Delete this block if no stage script imports these names.
CIFAR100_MEAN = IMAGENET_MEAN
CIFAR100_STD = IMAGENET_STD
normalize_cifar100 = normalize_imagenet
CIFAR100RandomOrientationEachFetch = ImageNet100RandomOrientationEachFetch
CIFAR100UprightDataset = ImageNet100UprightDataset
CIFAR100UprightColorTeacherTestDataset = ImageNet100UprightColorTeacherTestDataset
CIFAR100AllRotationsOrientationTestDataset = ImageNet100AllRotationsOrientationTestDataset
CIFAR100ObjectiveDataset = ImageNet100ObjectiveDataset
