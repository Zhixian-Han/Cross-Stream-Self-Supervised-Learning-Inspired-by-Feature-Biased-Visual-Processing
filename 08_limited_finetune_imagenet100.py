"""Stage 08: limited-label fine-tuning evaluation for imagenet100."""

from bioclr_imagenet100_shared import (
    DOWNSTREAM_DATASETS,
    DownstreamEvalConfig,
    print_limited_finetune_results,
    run_limited_finetune_eval_dataset,
    run_logged_stage,
)

DATASET_KEY = "imagenet100"


def run_stage() -> None:
    cfg = DownstreamEvalConfig()
    label = DOWNSTREAM_DATASETS[DATASET_KEY].label
    results = run_limited_finetune_eval_dataset(DATASET_KEY, cfg)
    print_limited_finetune_results(results, label)


if __name__ == "__main__":
    run_logged_stage("08_limited_finetune_imagenet100", run_stage)
