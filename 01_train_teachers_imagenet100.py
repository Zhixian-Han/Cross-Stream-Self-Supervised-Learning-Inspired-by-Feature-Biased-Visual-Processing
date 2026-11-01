"""Stage 01: train ImageNet-100 color and orientation teachers."""

from torch.utils.data import DataLoader
from bioclr_imagenet100_shared import (
    ImageNet100AllRotationsOrientationTestDataset,
    ImageNet100RandomOrientationEachFetch,
    ImageNet100UprightColorTeacherTestDataset,
    ColorPathway,
    Config,
    OrientPathway,
    PathwayPretrainDatasetRandomRot,
    evaluate_teacher_classifier,
    get_checkpoint_paths,
    load_or_create_split_indices,
    run_logged_stage,
    save_checkpoint,
    train_color_pathway_earlystop,
    train_orient_pathway_earlystop,
)


def run_stage() -> None:
    cfg = Config()
    paths = get_checkpoint_paths(cfg)
    base_train = ImageNet100RandomOrientationEachFetch(root=cfg.root, train=True)
    load_or_create_split_indices(
        len(base_train), 0.0, paths["split"], cfg.reuse_saved_models, cfg.save_models
    )
    train_ds = PathwayPretrainDatasetRandomRot(base_train, cfg.color_crop_frac)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_pathways,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    color_model = ColorPathway(cfg.feat_dim)
    train_color_pathway_earlystop(
        color_model,
        train_loader,
        None,
        cfg.device,
        cfg.max_ep_color,
        cfg.lr_color,
        cfg.weight_decay_color,
        cfg.patience_color,
        cfg.print_every_pathways,
    )
    if cfg.save_models:
        save_checkpoint(
            paths["color_teacher"],
            {
                "dataset": "ImageNet-100",
                "stage": "color_teacher_random_rotation_fixed_epoch",
                "model_state_dict": {
                    k: v.detach().cpu().clone()
                    for k, v in color_model.state_dict().items()
                },
                "final_epoch": cfg.max_ep_color,
                "protocol": "no_validation_no_early_stopping",
            },
            "color teacher",
        )
    orient_model = OrientPathway(cfg.feat_dim)
    train_orient_pathway_earlystop(
        orient_model,
        train_loader,
        None,
        cfg.device,
        cfg.max_ep_orient,
        cfg.lr_orient,
        cfg.weight_decay_orient,
        cfg.patience_orient,
        cfg.print_every_pathways,
    )
    if cfg.save_models:
        save_checkpoint(
            paths["orientation_teacher"],
            {
                "dataset": "ImageNet-100",
                "stage": "orientation_teacher_random_rotation_fixed_epoch",
                "model_state_dict": {
                    k: v.detach().cpu().clone()
                    for k, v in orient_model.state_dict().items()
                },
                "final_epoch": cfg.max_ep_orient,
                "protocol": "no_validation_no_early_stopping",
            },
            "orientation teacher",
        )
    color_loader = DataLoader(
        ImageNet100UprightColorTeacherTestDataset(cfg.root, cfg.color_crop_frac),
        batch_size=cfg.batch_pathways,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    orient_loader = DataLoader(
        ImageNet100AllRotationsOrientationTestDataset(cfg.root),
        batch_size=cfg.batch_pathways,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    color_metrics = evaluate_teacher_classifier(
        color_model, color_loader, cfg.device, 12
    )
    orient_metrics = evaluate_teacher_classifier(
        orient_model, orient_loader, cfg.device, 4
    )
    print(
        f"[Color teacher] test_acc={color_metrics['accuracy']:.4f} | balanced_acc={color_metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"[Orientation teacher] test_acc={orient_metrics['accuracy']:.4f} | balanced_acc={orient_metrics['balanced_accuracy']:.4f}"
    )
    if cfg.save_models:
        save_checkpoint(
            paths["teacher_metrics"],
            {"color_teacher": color_metrics, "orientation_teacher": orient_metrics},
            "teacher test metrics",
        )


if __name__ == "__main__":
    run_logged_stage("01_train_teachers_imagenet100", run_stage)
