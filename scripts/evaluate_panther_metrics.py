"""
evaluate_panther_metrics.py
===========================
Compute surface-distance metrics for every foreground class of a multi-class
segmentation, using the same metric suite as the official Panther challenge:

  Per class:
    - Volumetric Dice
    - Surface Dice at 5 mm tolerance  (NSD@5)
    - Mean Average Surface Distance   (MASD, mm)
    - 95th-percentile Hausdorff       (HD95, mm)
    - Volume RMSE                     (mm³, aggregated across cases)

Classes evaluated (by default all foreground):
    1 = pancreas  |  2 = tumor  |  3 = veins  |  4 = arteries

The script binarises each class independently before computing metrics, so it
is completely agnostic to the number of labels — just pass --labels if you
need a custom subset.

Usage:
    python scripts/evaluate_panther_metrics.py \\
        --pred_dir  experiments/nnunet/predictions/Dataset002_nnUNetTrainer1e3_fold3_best \\
        --gt_dir    data/raw/labelsTr \\
        --out       experiments/nnunet/evaluations/panther_metrics.json \\
        --verbose
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from surface_distance import metrics as sd_metrics

# ---------------------------------------------------------------------------
# Resolve project root for imports regardless of cwd
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CLASS_NAMES = {
    0: "background",
    1: "pancreas",
    2: "tumor",
    3: "veins",
    4: "arteries",
}
NSD_TOLERANCE_MM = 5.0


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_seg(path: Path):
    """Return (numpy int array [Z,Y,X], spacing tuple (x,y,z) in mm)."""
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.int32)
    spacing = img.GetSpacing()  # SimpleITK: (x, y, z) order
    return arr, spacing


def canonical_case_id(filename: str) -> str:
    """Case ID for matching: strip .nii.gz and an optional trailing _0000
    channel suffix. nnU-Net predictions are written as `<case>.nii.gz`, but some
    raw label folders carry the image-channel suffix (`<case>_0000.nii.gz`);
    canonicalising both sides lets them pair regardless of that inconsistency."""
    stem = filename.replace(".nii.gz", "")
    if stem.endswith("_0000"):
        stem = stem[: -len("_0000")]
    return stem


def resolve_case_path(directory: Path, case_id: str) -> Path:
    """Return the actual file in `directory` for a canonical `case_id`, tolerating
    the optional `_0000` suffix (see canonical_case_id). `case_id` is already
    canonical, so the on-disk file may be `<case_id>.nii.gz` OR `<case_id>_0000.nii.gz`."""
    for suffix in ["", "_0000"]:
        candidate = directory / f"{case_id}{suffix}.nii.gz"
        if candidate.exists():
            return candidate
    raise NotImplementedError


def discover_cases(pred_dir: Path, gt_dir: Path) -> list[str]:
    """Return sorted list of canonical case IDs present in both directories."""
    pred_ids = {canonical_case_id(f.name) for f in pred_dir.glob("*.nii.gz")}
    gt_ids   = {canonical_case_id(f.name) for f in gt_dir.glob("*.nii.gz")}
    matched  = sorted(pred_ids & gt_ids)
    return matched


# ---------------------------------------------------------------------------
# Per-case metric computation
# ---------------------------------------------------------------------------

def compute_case_metrics(
    mask_gt: np.ndarray,
    mask_pred: np.ndarray,
    spacing_mm: tuple,
) -> dict:
    """
    Given two boolean 3-D arrays and voxel spacing, return a dict of metrics.
    Handles the degenerate (all-zero / all-one) prediction case gracefully.
    """
    voxel_vol = float(np.prod(spacing_mm))  # mm³
    gt_volume   = float(np.sum(mask_gt)   * voxel_vol)
    pred_volume = float(np.sum(mask_pred) * voxel_vol)

    # Degenerate prediction → worst-case distances
    if np.all(mask_pred == 0) or np.all(mask_pred == 1):
        max_dist = float(np.linalg.norm(np.array(mask_gt.shape) * np.array(spacing_mm)))
        return {
            "dice":       0.0,
            "nsd5":       0.0,
            "hd95":       max_dist,
            "masd":       max_dist,
            "gt_volume":  gt_volume,
            "pred_volume": pred_volume,
        }

    # Also degenerate GT (class absent in this case)
    if np.all(mask_gt == 0):
        # If pred also empty → perfect; if pred non-empty → worst case
        if np.all(mask_pred == 0):
            return {
                "dice": float("nan"), "nsd5": float("nan"),
                "hd95": float("nan"), "masd": float("nan"),
                "gt_volume": 0.0,    "pred_volume": pred_volume,
            }
        else:
            max_dist = float(np.linalg.norm(np.array(mask_pred.shape) * np.array(spacing_mm)))
            return {
                "dice": 0.0, "nsd5": 0.0,
                "hd95": max_dist, "masd": max_dist,
                "gt_volume": 0.0, "pred_volume": pred_volume,
            }

    # Normal case: compute surface distances
    # surface_distance uses spacing in (z, y, x) order to match numpy axis order
    spacing_zyx = (spacing_mm[2], spacing_mm[1], spacing_mm[0])

    sd = sd_metrics.compute_surface_distances(mask_gt, mask_pred, spacing_mm=spacing_zyx)

    dice = sd_metrics.compute_dice_coefficient(mask_gt, mask_pred)
    nsd5 = sd_metrics.compute_surface_dice_at_tolerance(sd, tolerance_mm=NSD_TOLERANCE_MM)
    hd95 = sd_metrics.compute_robust_hausdorff(sd, percent=95)
    avg_gt2pred, avg_pred2gt = sd_metrics.compute_average_surface_distance(sd)
    masd = (avg_gt2pred + avg_pred2gt) / 2.0

    return {
        "dice":        float(dice),
        "nsd5":        float(nsd5),
        "hd95":        float(hd95),
        "masd":        float(masd),
        "gt_volume":   gt_volume,
        "pred_volume": pred_volume,
    }


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    pred_dir: Path,
    gt_dir:   Path,
    labels:   list[int],
    verbose:  bool = False,
) -> dict:
    """
    Returns:
        {
          "per_case": {
              "rtum001": {1: {...metrics...}, 2: {...}, ...},
              ...
          },
          "per_class": {
              1: {"mean_dice": ..., "mean_nsd5": ..., "mean_hd95": ...,
                  "mean_masd": ..., "volume_rmse": ...},
              ...
          },
          "foreground_mean": {same keys, averaged over all foreground classes},
        }
    """
    cases = discover_cases(pred_dir, gt_dir)
    if not cases:
        raise RuntimeError(
            f"No matching .nii.gz files found between\n"
            f"  pred: {pred_dir}\n"
            f"  gt:   {gt_dir}"
        )
    print(f"[INFO] {len(cases)} matched cases: {cases}")

    # per_case[case_id][label] = metrics dict
    per_case: dict[str, dict[int, dict]] = {}

    for case_id in cases:
        pred_arr, pred_spacing = load_seg(resolve_case_path(pred_dir, case_id))
        gt_arr,   gt_spacing   = load_seg(resolve_case_path(gt_dir,   case_id))

        if pred_arr.shape != gt_arr.shape:
            raise ValueError(
                f"[{case_id}] Shape mismatch: pred={pred_arr.shape}, gt={gt_arr.shape}"
            )
        if not np.allclose(pred_spacing, gt_spacing, atol=1e-4):
            raise ValueError(
                f"[{case_id}] Spacing mismatch: pred={pred_spacing}, gt={gt_spacing}"
            )

        per_case[case_id] = {}

        for lbl in labels:
            mask_gt   = (gt_arr   == lbl)
            mask_pred = (pred_arr == lbl)

            m = compute_case_metrics(mask_gt, mask_pred, pred_spacing)
            per_case[case_id][lbl] = m

            if verbose:
                cname = CLASS_NAMES.get(lbl, str(lbl))
                print(
                    f"  [{case_id}] {cname:<10} "
                    f"Dice={m['dice']:.4f}  NSD5={m['nsd5']:.4f}  "
                    f"MASD={m['masd']:.4f}  HD95={m['hd95']:.4f}  "
                    f"GT_vol={m['gt_volume']:.0f}mm³  Pred_vol={m['pred_volume']:.0f}mm³"
                )

    # Aggregate per class
    per_class: dict[int, dict] = {}
    for lbl in labels:
        dices  = [per_case[c][lbl]["dice"]        for c in cases if not np.isnan(per_case[c][lbl]["dice"])]
        nsd5s  = [per_case[c][lbl]["nsd5"]        for c in cases if not np.isnan(per_case[c][lbl]["nsd5"])]
        hd95s  = [per_case[c][lbl]["hd95"]        for c in cases if not np.isnan(per_case[c][lbl]["hd95"])]
        masds  = [per_case[c][lbl]["masd"]        for c in cases if not np.isnan(per_case[c][lbl]["masd"])]
        gt_vols   = np.array([per_case[c][lbl]["gt_volume"]   for c in cases])
        pred_vols = np.array([per_case[c][lbl]["pred_volume"] for c in cases])
        vol_rmse  = float(np.sqrt(np.mean((pred_vols - gt_vols) ** 2)))

        per_class[lbl] = {
            "mean_dice":    float(np.nanmean(dices))  if dices  else float("nan"),
            "mean_nsd5":    float(np.nanmean(nsd5s))  if nsd5s  else float("nan"),
            "mean_hd95":    float(np.nanmean(hd95s))  if hd95s  else float("nan"),
            "mean_masd":    float(np.nanmean(masds))  if masds  else float("nan"),
            "volume_rmse":  vol_rmse,
            "n_cases":      len(cases),
            "n_valid":      len(dices),
        }

    # Foreground mean (exclude background = 0)
    fg_labels = [l for l in labels if l != 0]
    fg_mean = {
        "mean_dice":   float(np.nanmean([per_class[l]["mean_dice"]   for l in fg_labels])),
        "mean_nsd5":   float(np.nanmean([per_class[l]["mean_nsd5"]   for l in fg_labels])),
        "mean_hd95":   float(np.nanmean([per_class[l]["mean_hd95"]   for l in fg_labels])),
        "mean_masd":   float(np.nanmean([per_class[l]["mean_masd"]   for l in fg_labels])),
        "volume_rmse": float(np.nanmean([per_class[l]["volume_rmse"] for l in fg_labels])),
    }

    # Serialise: convert int keys to str for JSON
    per_case_serial = {
        case: {str(lbl): m for lbl, m in class_metrics.items()}
        for case, class_metrics in per_case.items()
    }
    per_class_serial = {str(lbl): m for lbl, m in per_class.items()}

    return {
        "n_cases":       len(cases),
        "labels":        labels,
        "pred_dir":      str(pred_dir),
        "gt_dir":        str(gt_dir),
        "foreground_mean": fg_mean,
        "per_class":     per_class_serial,
        "per_case":      per_case_serial,
    }


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------

def print_results(results: dict) -> None:
    pred_name = Path(results["pred_dir"]).name
    labels    = results["labels"]
    per_class = results["per_class"]
    fg_mean   = results["foreground_mean"]

    print()
    print("=" * 72)
    print(f" Panther-style Metrics — {pred_name}")
    print(f" Cases: {results['n_cases']}   |   NSD tolerance: {NSD_TOLERANCE_MM} mm")
    print("=" * 72)
    header = f"  {'Class':<12} {'Dice':>7}  {'NSD@5':>7}  {'MASD':>9}  {'HD95':>9}  {'Vol RMSE':>11}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for lbl in labels:
        if lbl == 0:
            continue
        m = per_class[str(lbl)]
        cname = CLASS_NAMES.get(lbl, str(lbl))
        print(
            f"  {cname:<12} {m['mean_dice']:>7.4f}  {m['mean_nsd5']:>7.4f}  "
            f"{m['mean_masd']:>9.4f}  {m['mean_hd95']:>9.4f}  "
            f"{m['volume_rmse']:>11.1f}"
        )

    print("  " + "-" * (len(header) - 2))
    print(
        f"  {'FG mean':<12} {fg_mean['mean_dice']:>7.4f}  {fg_mean['mean_nsd5']:>7.4f}  "
        f"{fg_mean['mean_masd']:>9.4f}  {fg_mean['mean_hd95']:>9.4f}  "
        f"{fg_mean['volume_rmse']:>11.1f}"
    )
    print("=" * 72)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute Panther-style surface-distance metrics for all classes."
    )
    parser.add_argument("--pred_dir", required=True,
                        help="Folder with multi-class prediction .nii.gz files.")
    parser.add_argument("--gt_dir", required=True,
                        help="Folder with multi-class ground-truth .nii.gz files.")
    parser.add_argument("--out", default=None,
                        help="Output JSON path. Defaults to <pred_dir>/panther_metrics.json.")
    parser.add_argument("--labels", default="1,2,3,4",
                        help="Comma-separated class labels to evaluate. Default: 1,2,3,4")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-case per-class metrics.")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir).resolve()
    gt_dir   = Path(args.gt_dir).resolve()
    out_path = Path(args.out).resolve() if args.out else pred_dir / "panther_metrics.json"
    labels   = [int(x.strip()) for x in args.labels.split(",")]

    for d, name in [(pred_dir, "pred_dir"), (gt_dir, "gt_dir")]:
        if not d.is_dir():
            print(f"[ERROR] {name} not found: {d}", file=sys.stderr)
            sys.exit(1)

    print(f"[INFO] Evaluating labels: {labels} → "
          f"{[CLASS_NAMES.get(l, str(l)) for l in labels]}")
    print(f"[INFO] pred_dir : {pred_dir}")
    print(f"[INFO] gt_dir   : {gt_dir}")

    results = evaluate(pred_dir, gt_dir, labels, verbose=args.verbose)
    print_results(results)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Results saved → {out_path}")


if __name__ == "__main__":
    main()
