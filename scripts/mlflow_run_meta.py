"""
mlflow_run_meta.py
==================
Shared definitions so that MLflow runs have ONE consistent schema, whether they
are produced by the live pipeline (training mixin + evaluate_and_upload.py) or
reconstructed by rebuild_mlflow_runs.py. Import from both to prevent drift.

Canonical schema
----------------
PARAMS  (static config / measured architecture; written once):
    trainer, plans, config, fold, dataset, checkpoint, architecture,
    encoder_stages, total_params_M, patch_size(+_z/_y/_x), initial_lr, pretrained
    (the live training mixin additionally logs nnU-Net-native params such as
     n_conv_per_stage_encoder, batch_size, spacing — those are kept as-is.)

METRICS (outcomes + per-epoch time series):
    eval aggregates  : test_*, trainval_*           (test + trainval ONLY)
    training curves  : train_loss, val_loss, mean_fg_dice, ema_fg_dice, lr,
                       dice_<class>, epoch_duration_s     (← live-trainer names)
    scalar outcomes  : best_epoch, total_training_hours

TAGS    (categorical / searchable):
    trainer, plans, config, fold, dataset, checkpoint,
    split_strategy, split_stratified, val_cases_n, val_cases_ids_known,
    extra_uninitialised_stage
"""

import json
import os
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Splits moved into the nnU-Net raw tree (commit 049c5190); honour $nnUNet_raw.
_NNUNET_RAW  = Path(os.environ.get(
    "nnUNet_raw", PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_raw"))
KFOLD_JSON   = _NNUNET_RAW / "metadata" / "splits" / "kfold_cv.json"

# Encoder stages of the pretrained backbone (Dataset999), measured.
PRETRAINED_STAGES = 6

# Foreground class id → name. MUST match the live trainer's dice_<class> naming
# (mlflow_mixin._class_names derives these from dataset.json label order).
CLASS_NAMES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}

# Only these eval subsets go to MLflow as metrics; the rest stay in JSON artifacts.
MLFLOW_EVAL_SUBSETS = ("test", "trainval")

# Per-epoch training-curve metric names — kept identical to mlflow_mixin.py.
CURVE_TRAIN_LOSS   = "train_loss"
CURVE_VAL_LOSS     = "val_loss"
CURVE_FG_DICE      = "mean_fg_dice"
CURVE_FG_DICE_EMA  = "ema_fg_dice"
CURVE_LR           = "lr"
CURVE_EPOCH_DUR    = "epoch_duration_s"


def measure_checkpoint(ckpt_path: Path) -> dict:
    """Measure architecture facts directly from checkpoint weights (ground truth)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    w = ck["network_weights"]
    enc = sorted({int(k.split(".")[k.split(".").index("stages") + 1])
                  for k in w if "encoder" in k.split(".") and "stages" in k.split(".")})
    plans = ck.get("init_args", {}).get("plans", {})
    cfg   = plans.get("configurations", {}).get("3d_fullres", {})
    log   = ck.get("logging", {})
    return {
        "n_stages":   len(enc),
        "params_M":   round(sum(v.numel() for v in w.values()) / 1e6, 1),
        "patch":      cfg.get("patch_size"),
        "best_epoch": ck.get("current_epoch"),
        "log":        log,
    }


def resolve_split_tags(fold_dir: Path, fold: str) -> dict:
    """
    Determine the validation split strategy from primary evidence:
      1. validation/ folder case IDs matched against the stratified k-fold (definitive)
      2. otherwise fall back to whether nnU-Net logged a random split (fold not in file)
    """
    strat_val = set(json.load(open(KFOLD_JSON)).get(str(fold), {}).get("val", []))
    vdir = fold_dir / "validation"
    val_ids = sorted(p.name.replace(".nii.gz", "") for p in vdir.glob("*.nii.gz")) if vdir.is_dir() else []

    if val_ids and strat_val and set(val_ids) == strat_val:
        return {"split_strategy": "stratified_kfold", "split_stratified": "true",
                "val_cases_n": str(len(val_ids)), "val_cases_ids_known": "true"}

    # Was a random split generated? (nnU-Net logs this when the fold is absent.)
    random_split = False
    for lg in fold_dir.glob("training_log_*.txt"):
        for line in open(lg, errors="ignore"):
            if "random (but seeded)" in line.lower():
                random_split = True
                break
        if random_split:
            break

    if random_split:
        return {"split_strategy": "nnunet_random_80_20", "split_stratified": "false",
                "val_cases_n": str(len(val_ids)) if val_ids else "unknown",
                "val_cases_ids_known": "true" if val_ids else "false"}
    if val_ids:
        return {"split_strategy": "legacy_split", "split_stratified": "false",
                "val_cases_n": str(len(val_ids)), "val_cases_ids_known": "true"}
    return {"split_strategy": "legacy_split", "split_stratified": "false",
            "val_cases_n": "unknown", "val_cases_ids_known": "false"}


def architecture_extra_tag(n_stages: int, pretrained: bool) -> str:
    """Whether the network has an encoder stage with no pretrained counterpart."""
    if not pretrained:
        return "N/A"
    return "true" if n_stages > PRETRAINED_STAGES else "false"


def flatten_eval(agg: dict, prefix: str) -> dict:
    """Flatten a saved eval-subset JSON to {metric: value}, matching to_mlflow_metrics."""
    import math
    _map = {"mean_dice": "dice", "mean_nsd5": "nsd5", "mean_hd95": "hd95",
            "mean_masd": "masd", "volume_rmse": "volrmse"}
    out = {f"{prefix}_n_cases": float(agg["n_cases"])}
    for key, short in _map.items():
        v = agg["foreground_mean"].get(key)
        if v is not None and not math.isnan(v):
            out[f"{prefix}_{short}_fg"] = float(v)
    for lbl_str, cm in agg["per_class"].items():
        cname = CLASS_NAMES.get(int(lbl_str), lbl_str)
        for key, short in _map.items():
            v = cm.get(key)
            if v is not None and not math.isnan(v):
                out[f"{prefix}_{short}_{cname}"] = float(v)
    return out
