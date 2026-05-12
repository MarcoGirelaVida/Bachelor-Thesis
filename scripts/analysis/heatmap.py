"""
heatmap.py — 3D NIfTI error overlay rendering for segmentation evaluation.

Generates multi-panel figures showing TP/FP/FN regions overlaid on CT slices.
"""

from pathlib import Path

import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage


# ── I/O ──────────────────────────────────────────────────────────────────────

def load_nifti_array(path: str | Path) -> tuple[np.ndarray, tuple]:
    """Load a NIfTI file, return (array [Z,Y,X], spacing (x,y,z))."""
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    spacing = img.GetSpacing()  # (x, y, z)
    return arr, spacing


# ── Error masks ──────────────────────────────────────────────────────────────

def compute_error_masks(
    gt_arr: np.ndarray,
    pred_arr: np.ndarray,
    label: int,
) -> dict[str, np.ndarray]:
    """Compute TP, FP, FN binary masks for a given label."""
    gt_mask = (gt_arr == label)
    pred_mask = (pred_arr == label)
    return {
        "tp": gt_mask & pred_mask,
        "fp": (~gt_mask) & pred_mask,
        "fn": gt_mask & (~pred_mask),
    }


def find_max_error_slice(
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
    axis: int = 0,
) -> int:
    """Find the slice index with maximum FP+FN voxels along the given axis."""
    error = fp_mask.astype(int) + fn_mask.astype(int)
    sums = error.sum(axis=tuple(i for i in range(error.ndim) if i != axis))
    return int(np.argmax(sums))


def find_centroid_slice(mask: np.ndarray, axis: int = 0) -> int:
    """Find the slice through the centroid of a binary mask."""
    if not mask.any():
        return mask.shape[axis] // 2
    centroid = ndimage.center_of_mass(mask)
    return int(round(centroid[axis]))


# ── Contour extraction ───────────────────────────────────────────────────────

def _get_contour_mask(mask_2d: np.ndarray) -> np.ndarray:
    """Extract boundary voxels from a 2D binary mask."""
    if not mask_2d.any():
        return np.zeros_like(mask_2d, dtype=bool)
    eroded = ndimage.binary_erosion(mask_2d, iterations=1)
    return mask_2d & ~eroded


# ── Single slice rendering ───────────────────────────────────────────────────

def render_slice_overlay(
    ct_slice: np.ndarray,
    gt_mask_2d: np.ndarray,
    pred_mask_2d: np.ndarray,
    fp_2d: np.ndarray,
    fn_2d: np.ndarray,
    tp_2d: np.ndarray,
    hu_window: tuple[float, float] = (-150, 300),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Render a 2D CT slice with error overlays.

    Colors: TP=green(0.2), FP=red(0.3), FN=yellow(0.3),
            GT contour=lime, Pred contour=cyan.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    # CT background (windowed)
    ct_disp = np.clip(ct_slice, hu_window[0], hu_window[1])
    ax.imshow(ct_disp, cmap="gray", interpolation="bilinear")

    # TP overlay (green, subtle)
    if tp_2d.any():
        overlay = np.zeros((*tp_2d.shape, 4))
        overlay[tp_2d] = [0, 0.8, 0, 0.2]
        ax.imshow(overlay, interpolation="nearest")

    # FP overlay (red)
    if fp_2d.any():
        overlay = np.zeros((*fp_2d.shape, 4))
        overlay[fp_2d] = [1, 0, 0, 0.35]
        ax.imshow(overlay, interpolation="nearest")

    # FN overlay (yellow)
    if fn_2d.any():
        overlay = np.zeros((*fn_2d.shape, 4))
        overlay[fn_2d] = [1, 0.9, 0, 0.35]
        ax.imshow(overlay, interpolation="nearest")

    # GT contour (lime)
    gt_contour = _get_contour_mask(gt_mask_2d)
    if gt_contour.any():
        overlay = np.zeros((*gt_contour.shape, 4))
        overlay[gt_contour] = [0, 1, 0, 0.9]
        ax.imshow(overlay, interpolation="nearest")

    # Pred contour (cyan)
    pred_contour = _get_contour_mask(pred_mask_2d)
    if pred_contour.any():
        overlay = np.zeros((*pred_contour.shape, 4))
        overlay[pred_contour] = [0, 1, 1, 0.9]
        ax.imshow(overlay, interpolation="nearest")

    ax.axis("off")
    return ax


# ── 3-panel rendering ────────────────────────────────────────────────────────

def render_case_error_panel(
    case_id: str,
    ct_path: str | Path,
    gt_path: str | Path,
    pred_path: str | Path,
    label: int,
    class_name: str = "",
    output_dir: str | Path | None = None,
    hu_window: tuple[float, float] = (-150, 300),
    slice_mode: str = "max_error",
) -> plt.Figure:
    """
    Generate a 3-panel (axial, coronal, sagittal) error overlay figure.

    Parameters
    ----------
    slice_mode : "max_error" or "centroid"
        How to select the slice to display.

    Returns the matplotlib Figure.
    """
    ct_arr, _ = load_nifti_array(ct_path)
    gt_arr, _ = load_nifti_array(gt_path)
    pred_arr, _ = load_nifti_array(pred_path)

    masks = compute_error_masks(gt_arr, pred_arr, label)
    gt_mask = (gt_arr == label)
    pred_mask = (pred_arr == label)

    # Select slice indices
    axis_names = ["Axial", "Coronal", "Sagittal"]
    slice_indices = []
    for axis in range(3):
        if slice_mode == "max_error":
            idx = find_max_error_slice(masks["fp"], masks["fn"], axis=axis)
        else:
            idx = find_centroid_slice(gt_mask, axis=axis)
        slice_indices.append(idx)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for i, (axis, idx, name) in enumerate(zip(range(3), slice_indices, axis_names)):
        # Extract 2D slices along the given axis
        sl = [slice(None)] * 3
        sl[axis] = idx

        render_slice_overlay(
            ct_slice=ct_arr[tuple(sl)],
            gt_mask_2d=gt_mask[tuple(sl)],
            pred_mask_2d=pred_mask[tuple(sl)],
            fp_2d=masks["fp"][tuple(sl)],
            fn_2d=masks["fn"][tuple(sl)],
            tp_2d=masks["tp"][tuple(sl)],
            hu_window=hu_window,
            ax=axes[i],
        )
        axes[i].set_title(f"{name} (slice {idx})", fontsize=12)

    # Legend
    legend_elements = [
        Patch(facecolor=(0, 0.8, 0, 0.3), edgecolor="lime", label="TP (correct)"),
        Patch(facecolor=(1, 0, 0, 0.4), edgecolor="red", label="FP (over-seg)"),
        Patch(facecolor=(1, 0.9, 0, 0.4), edgecolor="orange", label="FN (under-seg)"),
        Patch(facecolor="none", edgecolor="lime", linewidth=2, label="GT contour"),
        Patch(facecolor="none", edgecolor="cyan", linewidth=2, label="Pred contour"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    label_name = class_name or f"label_{label}"
    fig.suptitle(f"{case_id} — {label_name}", fontsize=14, y=1.02)
    fig.tight_layout()

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{case_id}_{label_name}_panel.png"
        fig.savefig(out_path, bbox_inches="tight", dpi=150)

    return fig


def batch_render_error_panels(
    case_ids: list[str],
    ct_dir: str | Path,
    gt_dir: str | Path,
    pred_dir: str | Path,
    labels: list[int],
    class_names: dict[int, str] | None = None,
    output_dir: str | Path | None = None,
    hu_window: tuple[float, float] = (-150, 300),
) -> list[plt.Figure]:
    """Batch render error panels for multiple cases and labels."""
    if class_names is None:
        class_names = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}

    ct_dir, gt_dir, pred_dir = Path(ct_dir), Path(gt_dir), Path(pred_dir)
    figures = []

    for case_id in case_ids:
        ct_path = ct_dir / f"{case_id}.nii.gz"
        # Handle _0000 suffix for images
        if not ct_path.exists():
            ct_path = ct_dir / f"{case_id}_0000.nii.gz"
        gt_path = gt_dir / f"{case_id}.nii.gz"
        pred_path = pred_dir / f"{case_id}.nii.gz"

        if not all(p.exists() for p in [ct_path, gt_path, pred_path]):
            print(f"  [SKIP] {case_id}: missing files")
            continue

        for lbl in labels:
            fig = render_case_error_panel(
                case_id, ct_path, gt_path, pred_path, lbl,
                class_name=class_names.get(lbl, ""),
                output_dir=output_dir,
                hu_window=hu_window,
            )
            figures.append(fig)

    return figures
