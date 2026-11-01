"""Stage 11: limited-label fine-tuning evaluation for gtsrb_directional."""

from bioclr_imagenet100_shared import (
    DOWNSTREAM_DATASETS,
    DownstreamEvalConfig,
    print_limited_finetune_results,
    run_limited_finetune_eval_dataset,
    run_logged_stage,
)

DATASET_KEY = "gtsrb_directional"


def run_stage() -> None:
    cfg = DownstreamEvalConfig()
    label = DOWNSTREAM_DATASETS[DATASET_KEY].label
    results = run_limited_finetune_eval_dataset(DATASET_KEY, cfg)
    print_limited_finetune_results(results, label)


if __name__ == "__main__":
    run_logged_stage("11_limited_finetune_gtsrb_directional", run_stage)
