#!/usr/bin/env python3
"""
Import historical nnU-Net training data into MLflow.

This is a one-shot utility. Use it to backfill any training run that completed
(or is still running) before the MLflow integration was active.

It reads the training history directly from nnU-Net checkpoint files, which
contain the complete per-epoch metric log, hyperparameters, and plans — so
nothing is lost even mid-run.

After running this script, a `.mlflow_run_id` sidecar file is written next to
the checkpoint. This means if the training job is still running and resumes
(e.g. after a SLURM requeue), the new MLflow-aware code will automatically
continue logging to the same run — giving you one seamless unbroken run.

Usage
-----
Single fold (most common):
    pixi run python scripts/import_run_to_mlflow.py \\
        experiments/nnunet/nnUNet_results/Dataset002_.../nnUNetTrainer1e3__.../fold_3

All folds of an experiment (finds every fold_N dir automatically):
    pixi run python scripts/import_run_to_mlflow.py \\
        experiments/nnunet/nnUNet_results/Dataset002_.../nnUNetTrainer1e3__... \\
        --all-folds

Dry run (prints what would be logged, no MLflow writes):
    pixi run python scripts/import_run_to_mlflow.py <fold_dir> --dry-run

Options
-------
--tracking-uri  MLflow tracking URI. Default: file://<project_root>/experiments/mlruns
--experiment    MLflow experiment name. Default: dataset name parsed from path.
--run-name      Human-readable run name. Default: auto-generated from path.
--tags          Extra tags as JSON string, e.g. '{"note": "retroactive import"}'.
--dry-run       Print summary without writing to MLflow.
--all-folds     Treat <fold_dir> as the trainer dir and import all fold_N subdirs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_checkpoint(fold_dir: Path) -> Path:
    """Return the most informative checkpoint available (latest > best > final)."""
    for name in ("checkpoint_latest.pth", "checkpoint_best.pth", "checkpoint_final.pth"):
        p = fold_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No checkpoint found in {fold_dir}. "
        "Training must have run at least one epoch."
    )


def load_plans(fold_dir: Path) -> dict:
    """Load plans.json from the trainer base dir (parent of fold_N)."""
    plans_file = fold_dir.parent / "plans.json"
    if not plans_file.exists():
        return {}
    with open(plans_file) as f:
        return json.load(f)


def load_dataset_json(fold_dir: Path) -> dict:
    """Load dataset.json from the trainer base dir."""
    ds_file = fold_dir.parent / "dataset.json"
    if not ds_file.exists():
        return {}
    with open(ds_file) as f:
        return json.load(f)


def parse_fold_number(fold_dir: Path) -> str:
    """Extract fold number from directory name 'fold_N'."""
    return fold_dir.name.replace("fold_", "")


def parse_path_components(fold_dir: Path):
    """
    Parse trainer dir name like:
        nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres
    Returns (trainer_name, plans_name, config_name).
    """
    trainer_dir = fold_dir.parent.name
    parts = trainer_dir.split("__")
    trainer = parts[0] if len(parts) > 0 else trainer_dir
    plans   = parts[1] if len(parts) > 1 else "unknown"
    config  = parts[2] if len(parts) > 2 else "unknown"
    return trainer, plans, config


def get_class_names(dataset_json: dict) -> list:
    """Return foreground class names in label-index order (background excluded)."""
    labels = dataset_json.get("labels", {})
    int_to_name = {v: k for k, v in labels.items() if isinstance(v, int)}
    sorted_ids = sorted(int_to_name.keys())
    return [int_to_name[i] for i in sorted_ids if i != 0]


def extract_config_params(plans: dict, config_name: str) -> dict:
    """Pull the most useful configuration parameters out of plans.json."""
    params = {}
    configs = plans.get("configurations", {})
    cfg = configs.get(config_name, {})
    if not cfg:
        return params

    if "patch_size" in cfg:
        params["patch_size"] = str(cfg["patch_size"])
    if "batch_size" in cfg:
        params["batch_size"] = cfg["batch_size"]
    if "spacing" in cfg:
        params["spacing"] = str([round(s, 4) for s in cfg["spacing"]])
    if "n_conv_per_stage_encoder" in cfg:
        params["n_conv_per_stage_encoder"] = str(cfg["n_conv_per_stage_encoder"])
    if "n_conv_per_stage_decoder" in cfg:
        params["n_conv_per_stage_decoder"] = str(cfg["n_conv_per_stage_decoder"])
    if "pool_op_kernel_sizes" in cfg:
        params["pool_op_kernel_sizes"] = str(cfg["pool_op_kernel_sizes"])
    if "network_arch_class_name" in cfg:
        params["network_arch_class_name"] = cfg["network_arch_class_name"]
    if "data_identifier" in cfg:
        params["data_identifier"] = cfg["data_identifier"]
    if "batch_dice" in cfg:
        params["batch_dice"] = cfg["batch_dice"]

    return params


# ─────────────────────────────────────────────────────────────────────────────
# Core import function
# ─────────────────────────────────────────────────────────────────────────────

def import_fold(fold_dir: Path, tracking_uri: str, experiment_name: str,
                run_name: str, extra_tags: dict, dry_run: bool) -> None:
    fold_dir = fold_dir.resolve()
    print(f"\n{'='*70}")
    print(f"Importing: {fold_dir}")

    # ── Load checkpoint ───────────────────────────────────────────────────────
    ckpt_path = find_checkpoint(fold_dir)
    print(f"  Checkpoint : {ckpt_path.name}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    log = ckpt["logging"]          # my_fantastic_logging dict
    n_epochs = len(log["train_losses"])
    print(f"  Epochs in log : {n_epochs}")
    print(f"  Trainer name  : {ckpt.get('trainer_name', '?')}")

    if n_epochs == 0:
        print("  ⚠ No epochs logged yet — skipping.")
        return

    # ── Load plans & dataset ──────────────────────────────────────────────────
    plans       = load_plans(fold_dir)
    dataset_json = load_dataset_json(fold_dir)
    class_names  = get_class_names(dataset_json)
    trainer_name, plans_name, config_name = parse_path_components(fold_dir)
    fold_num = parse_fold_number(fold_dir)
    dataset_name = fold_dir.parent.parent.name  # e.g. Dataset002_...

    # ── Build tags ────────────────────────────────────────────────────────────
    tags = {
        "trainer":       trainer_name,
        "dataset":       dataset_name,
        "fold":          fold_num,
        "config":        config_name,
        "plans":         plans_name,
        "import":        "retroactive",
        "source_ckpt":   ckpt_path.name,
    }
    tags.update(extra_tags)

    # ── Build params ──────────────────────────────────────────────────────────
    init_args = ckpt.get("init_args", {})
    params = {
        "trainer_class":                trainer_name,
        "dataset":                       dataset_name,
        "fold":                          fold_num,
        "configuration":                 config_name,
        "plans":                         plans_name,
        "num_epochs_trained":            n_epochs,
    }
    # From plans.json
    config_params = extract_config_params(plans, config_name)
    params.update(config_params)

    # Dataset metadata
    if dataset_json:
        params["num_training_cases"] = dataset_json.get("numTraining", "?")
        params["file_ending"]        = dataset_json.get("file_ending", "?")
        params["labels"]             = str(list(dataset_json.get("labels", {}).keys()))

    print(f"  Dataset       : {dataset_name}")
    print(f"  Config        : {config_name}")
    print(f"  Plans         : {plans_name}")
    print(f"  Class names   : {class_names}")
    if "patch_size" in params:
        print(f"  Patch size    : {params['patch_size']}")

    if dry_run:
        print("\n  [DRY RUN] Would create MLflow run with:")
        print(f"    experiment : {experiment_name}")
        print(f"    run_name   : {run_name}")
        print(f"    tags       : {tags}")
        print(f"    params     : {params}")
        print(f"    metrics    : {list(log.keys())} × {n_epochs} epochs")
        print("  No data written to MLflow.")
        return

    # ── MLflow ────────────────────────────────────────────────────────────────
    import mlflow  # only import if not dry-run

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    rid_file = fold_dir / ".mlflow_run_id"

    # If a run_id sidecar already exists, warn and ask before overwriting
    if rid_file.exists():
        existing = rid_file.read_text().strip()
        print(f"\n  ⚠  A .mlflow_run_id already exists: {existing}")
        print("  This means the live MLflow integration already started a run here.")
        ans = input("  Overwrite with a fresh retroactive import? [y/N]: ").strip().lower()
        if ans != "y":
            print("  Skipping this fold.")
            return

    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        run_id = run.info.run_id
        print(f"\n  MLflow run ID  : {run_id}")
        print(f"  Logging params ...")
        mlflow.log_params(params)

        print(f"  Logging {n_epochs} epochs of metrics ...")
        for epoch in range(n_epochs):
            metrics = {}

            if epoch < len(log["train_losses"]):
                metrics["train_loss"] = float(np.round(log["train_losses"][epoch], 6))
            if epoch < len(log["val_losses"]):
                metrics["val_loss"] = float(np.round(log["val_losses"][epoch], 6))
            if epoch < len(log["mean_fg_dice"]):
                metrics["mean_fg_dice"] = float(np.round(log["mean_fg_dice"][epoch], 6))
            if epoch < len(log["ema_fg_dice"]):
                metrics["ema_fg_dice"] = float(np.round(log["ema_fg_dice"][epoch], 6))
            if epoch < len(log["lrs"]):
                metrics["lr"] = float(log["lrs"][epoch])

            # Per-class Dice
            if epoch < len(log["dice_per_class_or_region"]):
                for i, dice in enumerate(log["dice_per_class_or_region"][epoch]):
                    name = class_names[i] if i < len(class_names) else f"class_{i}"
                    metrics[f"dice_{name}"] = float(np.round(dice, 6))

            # Epoch duration
            if (epoch < len(log["epoch_end_timestamps"]) and
                    epoch < len(log["epoch_start_timestamps"])):
                metrics["epoch_duration_s"] = float(np.round(
                    log["epoch_end_timestamps"][epoch] - log["epoch_start_timestamps"][epoch], 2
                ))

            mlflow.log_metrics(metrics, step=epoch)

            if (epoch + 1) % 50 == 0:
                print(f"    ... epoch {epoch + 1}/{n_epochs} done")

        # Upload artifacts
        for artifact_name in ("progress.png", "debug.json"):
            p = fold_dir / artifact_name
            if p.exists():
                mlflow.log_artifact(str(p))
                print(f"  Uploaded artifact: {artifact_name}")
        for fname in ("plans.json", "dataset.json"):
            p = fold_dir.parent / fname
            if p.exists():
                mlflow.log_artifact(str(p))
                print(f"  Uploaded artifact: {fname}")

    # ── Write sidecar so live training continues this run ─────────────────────
    rid_file.write_text(run_id)
    print(f"\n  ✓ Written .mlflow_run_id → {rid_file}")
    print(f"  ✓ Import complete. Tracking URI: {tracking_uri}")
    print(f"  ✓ If this training resumes, it will continue run {run_id}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "fold_dir",
        help="Path to a fold_N directory (or trainer dir when --all-folds is set).",
    )
    parser.add_argument(
        "--tracking-uri", default=None,
        help="MLflow tracking URI. Default: file://<cwd>/experiments/mlruns",
    )
    parser.add_argument(
        "--experiment", default=None,
        help="MLflow experiment name. Default: dataset name parsed from path.",
    )
    parser.add_argument(
        "--run-name", default=None,
        help="MLflow run name. Default: auto-generated from fold dir.",
    )
    parser.add_argument(
        "--tags", default="{}", metavar="JSON",
        help='Extra tags as JSON, e.g. \'{"note": "baseline"}\'',
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print a summary of what would be logged without writing to MLflow.",
    )
    parser.add_argument(
        "--all-folds", action="store_true",
        help="Treat <fold_dir> as a trainer dir and import all fold_N subdirs.",
    )
    args = parser.parse_args()

    target = Path(args.fold_dir)
    if not target.exists():
        print(f"ERROR: Path does not exist: {target}", file=sys.stderr)
        sys.exit(1)

    # Resolve fold directories
    if args.all_folds:
        fold_dirs = sorted(target.glob("fold_*"))
        if not fold_dirs:
            print(f"ERROR: No fold_* directories found in {target}", file=sys.stderr)
            sys.exit(1)
    else:
        fold_dirs = [target]

    # Resolve tracking URI
    project_root = Path(__file__).resolve().parent.parent
    tracking_uri = args.tracking_uri or f"file://{project_root / 'experiments' / 'mlruns'}"

    # Parse extra tags
    try:
        extra_tags = json.loads(args.tags)
    except json.JSONDecodeError:
        print(f"ERROR: --tags is not valid JSON: {args.tags}", file=sys.stderr)
        sys.exit(1)

    for fold_dir in fold_dirs:
        _, plans_name, config_name = parse_path_components(fold_dir)
        dataset_name = fold_dir.parent.parent.name
        fold_num = parse_fold_number(fold_dir)
        trainer_name, _, _ = parse_path_components(fold_dir)

        experiment = args.experiment or dataset_name
        run_name   = args.run_name   or f"{trainer_name}__{plans_name}__fold{fold_num}"

        import_fold(
            fold_dir     = fold_dir,
            tracking_uri = tracking_uri,
            experiment_name = experiment,
            run_name     = run_name,
            extra_tags   = extra_tags,
            dry_run      = args.dry_run,
        )

    print("\nAll done.")


if __name__ == "__main__":
    main()
