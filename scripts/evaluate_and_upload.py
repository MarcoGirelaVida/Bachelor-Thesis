"""
evaluate_and_upload.py
======================
Comprehensive post-training evaluation across all relevant data subsets, with
automatic upload of every metric and artifact to the MLflow run that was
created during training.

Evaluation subsets
------------------
  test          28 held-out cases (data/raw/imagesTs + labelsTs)
                → PRIMARY, fully unbiased metric

  trainval      22 cases from kfold_cv.json fold-N val inside imagesTr
                → unbiased internal validation reference

  trainset      All 88 imagesTr cases
                → informational; 66 were seen during training (biased)

  trainset_difficulty_{easy,medium,difficult}
  trainset_type_{adc,adc_borderline,tne,other}
  trainset_phase_{portal,arterial,doble}
                → category analysis on all 88 cases (biased, but larger n)

  trainval_difficulty_* / trainval_type_* / trainval_phase_*
                → category analysis restricted to the unbiased validation fold
                  (fair numbers, but n can be very small for rare categories)

⚠️  Scientific note:
    trainset_* metrics include cases the model was trained on. Do NOT use them
    to report generalisation performance. Use test_* and trainval_* for that.
    trainset_*_n_cases is always logged so you can see the subset size.

Usage
-----
  python scripts/evaluate_and_upload.py \\
      --pred_test   experiments/nnunet/predictions/RUNTAG/test \\
      --pred_train  experiments/nnunet/predictions/RUNTAG/train \\
      --fold        0 \\
      --trainer     nnUNetTrainerDiceFocal \\
      --config      3d_fullres \\
      --plans       nnUNetPlans \\
      --checkpoint  checkpoint_best \\
      [--labels 1,2,3,4] \\
      [--no_upload]
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ── Project imports ───────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_panther_metrics import evaluate, CLASS_NAMES  # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────────────
# The `data/` folder was moved into the nnU-Net raw tree (commit 049c5190):
# splits now live under nnUNet_raw/metadata, and ground-truth labels are
# per-dataset at nnUNet_raw/<DATASET_NAME>/labelsT{s,r} (GT_TEST/GT_TRAIN are
# therefore derived inside main() once the dataset name is known).
NNUNET_RAW = Path(os.environ.get(
    "nnUNet_raw", PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_raw"))
SPLITS_DIR = NNUNET_RAW / "metadata" / "splits"
KFOLD_JSON = SPLITS_DIR / "kfold_cv.json"

CATEGORY_SPLIT_FILES = {
    "difficulty": SPLITS_DIR / "split_by_difficulty.json",
    "type":       SPLITS_DIR / "split_by_type.json",
    "phase":      SPLITS_DIR / "split_by_phase.json",
}

LABELS_DEFAULT = [1, 2, 3, 4]


# ── Aggregation helpers ───────────────────────────────────────────────────────

def aggregate_subset(per_case: dict, case_ids: list, labels: list) -> Optional[dict]:
    """
    Recompute aggregate metrics for an arbitrary subset of per-case results.

    Parameters
    ----------
    per_case   Output of evaluate()["per_case"]: {case_id: {label_str: metrics}}
    case_ids   The case IDs to include in this subset.
    labels     Integer labels to aggregate over.

    Returns
    -------
    dict with keys "n_cases", "per_class", "foreground_mean", or None if no
    cases from case_ids appear in per_case.
    """
    available = [c for c in case_ids if c in per_case]
    if not available:
        return None

    per_class: dict = {}
    for lbl in labels:
        if lbl == 0:
            continue
        lbl_str = str(lbl)

        dices, nsd5s, hd95s, masds = [], [], [], []
        gt_vols, pred_vols = [], []

        for case_id in available:
            m = per_case[case_id][lbl_str]
            if not math.isnan(m["dice"]):
                dices.append(m["dice"])
            if not math.isnan(m["nsd5"]):
                nsd5s.append(m["nsd5"])
            if not math.isnan(m["hd95"]):
                hd95s.append(m["hd95"])
            if not math.isnan(m["masd"]):
                masds.append(m["masd"])
            gt_vols.append(m["gt_volume"])
            pred_vols.append(m["pred_volume"])

        gt_arr   = np.array(gt_vols)
        pred_arr = np.array(pred_vols)
        vol_rmse = float(np.sqrt(np.mean((pred_arr - gt_arr) ** 2)))

        per_class[lbl_str] = {
            "mean_dice":   float(np.nanmean(dices))  if dices  else float("nan"),
            "mean_nsd5":   float(np.nanmean(nsd5s))  if nsd5s  else float("nan"),
            "mean_hd95":   float(np.nanmean(hd95s))  if hd95s  else float("nan"),
            "mean_masd":   float(np.nanmean(masds))  if masds  else float("nan"),
            "volume_rmse": vol_rmse,
            "n_cases":     len(available),
            "n_valid":     len(dices),
        }

    fg_labels = [str(l) for l in labels if l != 0]
    fg_mean = {
        "mean_dice":   float(np.nanmean([per_class[l]["mean_dice"]   for l in fg_labels])),
        "mean_nsd5":   float(np.nanmean([per_class[l]["mean_nsd5"]   for l in fg_labels])),
        "mean_hd95":   float(np.nanmean([per_class[l]["mean_hd95"]   for l in fg_labels])),
        "mean_masd":   float(np.nanmean([per_class[l]["mean_masd"]   for l in fg_labels])),
        "volume_rmse": float(np.nanmean([per_class[l]["volume_rmse"] for l in fg_labels])),
    }

    return {
        "n_cases":         len(available),
        "per_class":       per_class,
        "foreground_mean": fg_mean,
    }


def to_mlflow_metrics(agg: dict, prefix: str) -> dict:
    """
    Flatten an aggregate result dict to a plain {metric_name: float} dict
    suitable for mlflow.log_metrics().

    Metric name format: {prefix}_{metric}_{classname}
    Examples:
        test_dice_tumor
        test_hd95_tumor
        trainset_difficulty_easy_nsd5_pancreas
        trainval_n_cases
    """
    if agg is None:
        return {}

    result: dict = {}

    # Number of cases
    result[f"{prefix}_n_cases"] = float(agg["n_cases"])

    # Foreground mean
    fm = agg["foreground_mean"]
    _metric_map = {
        "mean_dice":   "dice",
        "mean_nsd5":   "nsd5",
        "mean_hd95":   "hd95",
        "mean_masd":   "masd",
        "volume_rmse": "volrmse",
    }
    for key, short in _metric_map.items():
        val = fm.get(key, float("nan"))
        if not math.isnan(float(val)):
            result[f"{prefix}_{short}_fg"] = float(val)

    # Per-class
    for lbl_str, class_m in agg["per_class"].items():
        lbl_int = int(lbl_str)
        cname   = CLASS_NAMES.get(lbl_int, lbl_str)
        for key, short in _metric_map.items():
            val = class_m.get(key, float("nan"))
            if not math.isnan(float(val)):
                result[f"{prefix}_{short}_{cname}"] = float(val)

    return result


def _safe_category_key(cat_name: str) -> str:
    """Convert a category display name to a safe metric prefix fragment."""
    return cat_name.lower().replace(" ", "_").replace("-", "_")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate nnU-Net predictions on all subsets and upload to MLflow."
    )
    parser.add_argument("--pred_test",  required=True,
                        help="Directory containing predictions on the held-out test set.")
    parser.add_argument("--pred_train", required=True,
                        help="Directory containing predictions on the full training set.")
    parser.add_argument("--fold",       type=int, default=0,
                        help="Fold used during training (to identify the val subset).")
    parser.add_argument("--trainer",    required=True,
                        help="nnUNet trainer class name.")
    parser.add_argument("--config",     default="3d_fullres",
                        help="nnUNet configuration identifier.")
    parser.add_argument("--plans",      default="nnUNetPlans",
                        help="nnUNet plans identifier.")
    parser.add_argument("--checkpoint", default="checkpoint_best",
                        help="Checkpoint name prefix (without .pth). Used to locate "
                             ".mlflow_run_id and for logging clarity.")
    parser.add_argument("--labels",     default="1,2,3,4",
                        help="Comma-separated foreground labels to evaluate.")
    parser.add_argument("--no_upload",  action="store_true",
                        help="Skip MLflow upload (dry-run mode).")
    parser.add_argument("--fresh_run",  action="store_true",
                        help="Create a new MLflow run instead of resuming from .mlflow_run_id.")
    parser.add_argument("--run_suffix", default="",
                        help="Optional discriminator appended to a fresh run's name and "
                             "logged as the 'run_suffix' tag. Used for inference-variant "
                             "evaluations (e.g. 'nott' = TTA disabled) so they get their "
                             "own run instead of overwriting the canonical one.")
    parser.add_argument("--dataset_name", default=None,
                        help="nnUNet dataset directory name (e.g. Dataset001_PancreasMultilabel). "
                             "Used to locate the fold directory for .mlflow_run_id.")
    args = parser.parse_args()

    pred_test_dir  = Path(args.pred_test).resolve()
    pred_train_dir = Path(args.pred_train).resolve()
    labels = [int(x) for x in args.labels.split(",")]

    for d, name in [(pred_test_dir, "--pred_test"), (pred_train_dir, "--pred_train")]:
        if not d.is_dir():
            print(f"[ERROR] {name} directory not found: {d}", file=sys.stderr)
            sys.exit(1)

    # Locate the nnU-Net fold directory (for .mlflow_run_id)
    if args.dataset_name:
        dataset_dir_name = args.dataset_name
    else:
        # Fallback: infer dataset directory from the predictions path
        # predictions/DATASET__TRAINER__.../ → strip everything after first __
        dataset_dir_name = pred_test_dir.parent.name.split("__")[0]
    fold_dir = (
        PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_results"
        / dataset_dir_name
        / f"{args.trainer}__{args.plans}__{args.config}"
        / f"fold_{args.fold}"
    )

    # Ground-truth labels live inside the dataset's raw folder (per-dataset since
    # the data-folder move); resolve them from the same dataset name as fold_dir.
    gt_test  = NNUNET_RAW / dataset_dir_name / "labelsTs"
    gt_train = NNUNET_RAW / dataset_dir_name / "labelsTr"
    for gt, name in [(gt_test, "labelsTs"), (gt_train, "labelsTr")]:
        if not gt.is_dir():
            print(f"[ERROR] Ground-truth {name} not found: {gt}", file=sys.stderr)
            sys.exit(1)

    # ── 1. Compute per-case metrics for both prediction sets ──────────────────
    print("\n[1/4] Computing metrics on held-out test set (28 cases)...")
    test_results = evaluate(pred_test_dir, gt_test, labels, verbose=False)
    print(f"      → {test_results['n_cases']} cases evaluated.")

    print("\n[2/4] Computing metrics on full training set (88 cases)...")
    train_results = evaluate(pred_train_dir, gt_train, labels, verbose=False)
    print(f"      → {train_results['n_cases']} cases evaluated.")

    # ── 2. Load fold and category assignments ─────────────────────────────────
    print("\n[3/4] Building evaluation subsets...")

    with open(KFOLD_JSON) as f:
        kfold = json.load(f)
    fold_val_cases   = kfold[str(args.fold)]["val"]    # 22 unbiased val cases
    fold_train_cases = kfold[str(args.fold)]["train"]  # 66 training cases (biased)

    category_splits: dict = {}
    for split_name, split_path in CATEGORY_SPLIT_FILES.items():
        with open(split_path) as f:
            category_splits[split_name] = json.load(f)

    # ── 3. Build all subsets ──────────────────────────────────────────────────
    # Each entry: {subset_key: {"agg": dict|None, "note": str, "full_results": dict (optional)}}
    subsets: dict = {}

    # ── Primary: held-out test set ────────────────────────────────────────────
    subsets["test"] = {
        "agg": aggregate_subset(test_results["per_case"],
                                list(test_results["per_case"].keys()), labels),
        "full_results": test_results,
        "note": "Held-out test set (28 cases). PRIMARY, fully unbiased.",
    }

    # ── Training set: overall ─────────────────────────────────────────────────
    subsets["trainset"] = {
        "agg": aggregate_subset(train_results["per_case"],
                                list(train_results["per_case"].keys()), labels),
        "full_results": train_results,
        "note": f"Full training set (88 cases). Includes 66 cases the model was "
                f"trained on (fold {args.fold} train) — biased.",
    }

    # ── Validation fold subset of training set ────────────────────────────────
    subsets["trainval"] = {
        "agg": aggregate_subset(train_results["per_case"], fold_val_cases, labels),
        "note": f"Fold {args.fold} validation subset (22 cases from imagesTr). Unbiased.",
    }

    # ── Category subsets ──────────────────────────────────────────────────────
    for split_name, split_data in category_splits.items():
        for cat_name, cat_cases in split_data.items():
            safe_cat = _safe_category_key(cat_name)

            # All cases in this category (from imagesTr, mostly biased)
            key = f"trainset_{split_name}_{safe_cat}"
            subsets[key] = {
                "agg": aggregate_subset(train_results["per_case"], cat_cases, labels),
                "note": (f"Training set filtered to {split_name}={cat_name} "
                         f"({len(cat_cases)} total cases, biased)."),
            }

            # Only the val-fold cases in this category (unbiased, small n)
            val_cat_cases = [c for c in cat_cases if c in fold_val_cases]
            key_val = f"trainval_{split_name}_{safe_cat}"
            subsets[key_val] = {
                "agg": aggregate_subset(train_results["per_case"], val_cat_cases, labels),
                "note": (f"Fold {args.fold} val filtered to {split_name}={cat_name} "
                         f"({len(val_cat_cases)} cases, unbiased)."),
            }

    # ── 4. Save JSON artifacts ────────────────────────────────────────────────
    # Artifacts go next to the prediction directories, under .../evaluations/
    eval_out_dir = pred_test_dir.parent / "evaluations"
    eval_out_dir.mkdir(parents=True, exist_ok=True)

    for subset_key, subset_data in subsets.items():
        agg = subset_data.get("agg")
        if agg is None:
            continue

        out: dict = {
            "subset":  subset_key,
            "note":    subset_data["note"],
            "n_cases": agg["n_cases"],
            "foreground_mean": agg["foreground_mean"],
            "per_class": agg["per_class"],
        }
        if "full_results" in subset_data:
            out["per_case"] = subset_data["full_results"]["per_case"]

        out_path = eval_out_dir / f"{subset_key}_metrics.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    # ── 4b. Export flat per-case CSV ─────────────────────────────────────────
    csv_rows = []
    for subset_tag, results in [("test", test_results), ("train", train_results)]:
        for case_id, class_metrics in results["per_case"].items():
            for lbl_str, m in class_metrics.items():
                lbl = int(lbl_str)
                csv_rows.append({
                    "case_id":          case_id,
                    "subset":           subset_tag,
                    "class_id":         lbl,
                    "class_name":       CLASS_NAMES.get(lbl, f"class_{lbl}"),
                    "dice":             m.get("dice"),
                    "nsd5":             m.get("nsd5"),
                    "masd":             m.get("masd"),
                    "hd95":             m.get("hd95"),
                    "gt_volume_mm3":    m.get("gt_volume"),
                    "pred_volume_mm3":  m.get("pred_volume"),
                    "volume_error_mm3": (m.get("pred_volume", 0) or 0) - (m.get("gt_volume", 0) or 0),
                })
    csv_df = pd.DataFrame(csv_rows)
    # Enrich with category metadata
    for split_name, split_data in category_splits.items():
        case_to_cat = {}
        for cat_name, cat_cases in split_data.items():
            for cid in cat_cases:
                case_to_cat[cid] = cat_name
        csv_df[split_name] = csv_df["case_id"].map(case_to_cat)
    csv_path = eval_out_dir / "per_case_metrics.csv"
    csv_df.to_csv(csv_path, index=False)
    print(f"\n  Per-case CSV saved: {csv_path} ({len(csv_df)} rows)")

    # ── 5. Print summary table ────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print(f" Evaluation Summary   checkpoint={args.checkpoint}   fold={args.fold}")
    print("=" * 78)
    print(f" {'Subset':<45} {'n':>4}  {'FG Dice':>8}  {'Tumor Dice':>10}")
    print(" " + "-" * 72)
    for subset_key, subset_data in subsets.items():
        agg = subset_data.get("agg")
        if agg is None or agg["n_cases"] == 0:
            continue
        fg_dice = agg["foreground_mean"].get("mean_dice", float("nan"))
        tumor_dice = agg["per_class"].get("2", {}).get("mean_dice", float("nan"))
        n = agg["n_cases"]
        bias = " [biased]" if subset_key.startswith("trainset") else ""
        print(f" {subset_key + bias:<45} {n:>4}  {fg_dice:>8.4f}  {tumor_dice:>10.4f}")
    print("=" * 78)

    if args.no_upload:
        print("\n[--no_upload] Skipping MLflow upload.")
        print(f"  Evaluation JSONs saved in: {eval_out_dir}")
        return

    # ── 6. Upload to MLflow ───────────────────────────────────────────────────
    try:
        import mlflow
    except ImportError:
        print("[ERROR] mlflow is not installed. Run: pixi add mlflow", file=sys.stderr)
        sys.exit(1)

    run_id_file = fold_dir / ".mlflow_run_id"
    mlflow_uri  = os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"file://{PROJECT_ROOT}/experiments/mlruns",
    )
    mlflow.set_tracking_uri(mlflow_uri)

    if args.fresh_run:
        exp_name = args.dataset_name or fold_dir.parents[1].name
        mlflow.set_experiment(exp_name)
        run_name = f"{args.trainer}__{args.plans}__{args.config}__fold{args.fold}"
        # Distinguish non-best checkpoints (e.g. final) so a fresh-run eval of the
        # final checkpoint is not name-identical to the best-checkpoint run.
        if args.checkpoint not in ("best", "checkpoint_best"):
            run_name += f"__{args.checkpoint}"
        if args.run_suffix:
            run_name += f"__{args.run_suffix}"
        ctx = mlflow.start_run(run_name=run_name)
        print(f"\n[4/4] Creating fresh MLflow run in experiment '{exp_name}'...")
    else:
        if not run_id_file.exists():
            print(
                f"\n[ERROR] .mlflow_run_id not found in:\n  {fold_dir}\n"
                "  Use --fresh_run to create a new run, or --no_upload to skip MLflow.",
                file=sys.stderr,
            )
            sys.exit(1)
        run_id = run_id_file.read_text().strip()
        ctx = mlflow.start_run(run_id=run_id)
        print(f"\n[4/4] Uploading to MLflow run {run_id}...")

    with ctx as active_run:
        # Only the two unbiased aggregate subsets go to MLflow as metrics — everything
        # else (trainset_*, per-category breakdowns) stays in the JSON artifacts.
        # See scripts/mlflow_run_meta.py for the canonical schema.
        from mlflow_run_meta import (MLFLOW_EVAL_SUBSETS, measure_checkpoint,
                                     resolve_split_tags, architecture_extra_tag)

        all_metrics: dict = {}
        for subset_key in MLFLOW_EVAL_SUBSETS:
            agg = subsets.get(subset_key, {}).get("agg")
            if agg is not None:
                all_metrics.update(to_mlflow_metrics(agg, prefix=subset_key))

        mlflow.log_metrics(all_metrics)
        print(f"  Logged {len(all_metrics)} metrics (test + trainval aggregates only).")

        # Categorical tags for filtering (overwritable, no conflict risk)
        tags = {
            "trainer":    args.trainer,
            "plans":      args.plans,
            "config":     args.config,
            "fold":       str(args.fold),
            "checkpoint": args.checkpoint,
            "dataset":    args.dataset_name or "",
        }
        if args.run_suffix:
            tags["run_suffix"] = args.run_suffix

        # Measured architecture + split provenance (the enrichment the rebuild added).
        # evaluate runs after training, so the checkpoint exists here.
        ckpt_path = fold_dir / f"{args.checkpoint}.pth"
        if ckpt_path.exists():
            meas = measure_checkpoint(ckpt_path)
            pretrained = "DiceFocal" not in args.trainer
            tags["extra_uninitialised_stage"] = architecture_extra_tag(meas["n_stages"], pretrained)
            # total_params_M is not logged by the training mixin → add it (param, immutable).
            try:
                mlflow.log_param("total_params_M", meas["params_M"])
                mlflow.log_param("encoder_stages", meas["n_stages"])
            except Exception:
                pass  # already logged on a previous evaluate of the same run
        tags.update(resolve_split_tags(fold_dir, args.fold))
        mlflow.set_tags(tags)

        # Upload all evaluation JSONs as artifacts (full per-category data lives here)
        mlflow.log_artifacts(str(eval_out_dir), artifact_path="eval")
        print(f"  Artifacts uploaded from {eval_out_dir}")

        # Adopt the fresh run as the fold's canonical run ONLY if the fold has no
        # pointer yet (the case --fresh_run was added for: training predating the
        # persistent-run-id mechanism). If a pointer already exists it belongs to the
        # real training run, and an inference-variant eval (final checkpoint, TTA off,
        # ...) must not hijack it — several such variants share one fold dir, so the
        # last one to finish would otherwise silently own the fold.
        if args.fresh_run:
            if run_id_file.exists():
                print(f"  .mlflow_run_id left untouched (fold already owned by "
                      f"{run_id_file.read_text().strip()})")
            else:
                run_id_file.write_text(active_run.info.run_id)
                print(f"  .mlflow_run_id updated: {run_id_file}")

    print(f"\n[OK] Done. MLflow run: {active_run.info.run_id}")
    print(f"     View with: pixi run mlflow ui --backend-store-uri {PROJECT_ROOT}/experiments/mlruns")


if __name__ == "__main__":
    main()
