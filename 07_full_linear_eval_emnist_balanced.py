"""Stage 07: full-label frozen-linear transfer evaluation for emnist_balanced."""

from bioclr_imagenet100_shared import (
    DOWNSTREAM_DATASETS,
    DownstreamEvalConfig,
    print_full_linear_results,
    run_full_linear_eval_dataset,
    run_logged_stage,
)

DATASET_KEY = "emnist_balanced"


def run_stage() -> None:
    cfg = DownstreamEvalConfig()
    label = DOWNSTREAM_DATASETS[DATASET_KEY].label
    results = run_full_linear_eval_dataset(DATASET_KEY, cfg)
    print_full_linear_results(results, label)


if __name__ == "__main__":
    run_logged_stage("07_full_linear_eval_emnist_balanced", run_stage)
