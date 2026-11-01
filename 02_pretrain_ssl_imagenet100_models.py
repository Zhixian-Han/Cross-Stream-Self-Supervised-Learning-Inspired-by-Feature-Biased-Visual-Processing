
"""Stage 02: pretrain selected ImageNet-100 source models.

Edit PRETRAIN_MODEL_KEYS to choose exactly which source models to train.
The original all-model behavior remains available by setting:

    PRETRAIN_MODEL_KEYS = ALL_PRETRAIN_MODEL_KEYS.copy()

The saved stage log name is unchanged.
"""

from bioclr_imagenet100_shared import (
    CONDITIONS,
    BaselineConfig,
    get_baseline_paths,
    run_logged_stage,
    train_or_load_condition,
    train_or_load_supervised_source_baseline,
    train_or_load_supervised_source_baseline_no_augmentation,
)



# All source-pretraining models available in the original Stage 02 workflow.
ALL_PRETRAIN_MODEL_KEYS = [
    "supervised_pretrained",
    "supervised_pretrained_no_augmentation",
    *CONDITIONS.keys(),
]

# Retrain only models affected by the corrected ImageNet-100 preprocessing order:
# Resize(256) -> CenterCrop(224) -> model-specific augmentation.
PRETRAIN_MODEL_KEYS = [
    # "supervised_pretrained",
    "simclr",
    # "simclr_no_color_jitter_grayscale",
    # "simclr_no_horizontal_flip",
    "simclr_plus_color",
    "simclr_plus_orientation",
    "simclr_plus_color_orientation",
    "augself_color_orientation",
    "rotnet_color_orientation",
]

# Examples:
# Train only one model:
# PRETRAIN_MODEL_KEYS = ["full_bioclr"]
#
# Train pure SimCLR plus Full BioCLR:
# PRETRAIN_MODEL_KEYS = ["simclr", "full_bioclr"]
#
# Restore the original all-model Stage 02 behavior:
# PRETRAIN_MODEL_KEYS = ALL_PRETRAIN_MODEL_KEYS.copy()


def run_stage() -> None:
    cfg = BaselineConfig()
    paths = get_baseline_paths(cfg)

    invalid_model_keys = [
        model_key
        for model_key in PRETRAIN_MODEL_KEYS
        if model_key not in ALL_PRETRAIN_MODEL_KEYS
    ]
    if invalid_model_keys:
        raise ValueError(
            "Unknown PRETRAIN_MODEL_KEYS: "
            f"{invalid_model_keys}. Available keys: {ALL_PRETRAIN_MODEL_KEYS}"
        )

    for model_key in PRETRAIN_MODEL_KEYS:
        if model_key == "supervised_pretrained":
            train_or_load_supervised_source_baseline(cfg, paths)
        elif model_key == "supervised_pretrained_no_augmentation":
            train_or_load_supervised_source_baseline_no_augmentation(cfg, paths)
        else:
            train_or_load_condition(CONDITIONS[model_key], cfg, paths)


if __name__ == "__main__":
    run_logged_stage("02_pretrain_ssl_imagenet100_models", run_stage)