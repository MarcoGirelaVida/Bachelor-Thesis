"""
Preprocessing pipeline: raw NIfTI → cropped, reoriented, resampled NumPy sub-volumes.

All spatial constants (target resolution, crop bounds) are explicit parameters —
nothing is hardcoded. The ``target_size`` (H×W) flows through every function
so changing the processing resolution only requires a config change.
"""
import os
import json
import numpy as np
import nibabel as nib

from scipy.ndimage import zoom
from nibabel.processing import resample_from_to
from nibabel.orientations import apply_orientation
from src.utils.data import save_npy
import src.data.transforms as transforms


# ── Low-level spatial helpers ─────────────────────────────────────────────────

def pad_volume(volume: np.ndarray, target_depth: int) -> np.ndarray:
    """Pad a (H, W, D) volume along the Z-axis to ``target_depth``."""
    current_depth = volume.shape[2]
    if current_depth >= target_depth:
        return volume
    pad = target_depth - current_depth
    pad_before = pad // 2
    pad_after = pad - pad_before
    return np.pad(volume, ((0, 0), (0, 0), (pad_before, pad_after)), mode="constant")


def resample_volume_spacing(
    image: "np.ndarray | nib.Nifti1Image",
    target_spacing: tuple,
    current_spacing: tuple | None = None,
) -> np.ndarray:
    """Resample a CT volume to ``target_spacing`` using trilinear interpolation."""
    if isinstance(image, nib.Nifti1Image):
        current_spacing = image.header.get_zooms()[:3]
        image = image.get_fdata().astype(np.float64)
    elif current_spacing is None:
        raise ValueError("current_spacing is required when image is a NumPy array.")
    zoom_factors = np.array(current_spacing) / np.array(target_spacing)
    return zoom(image, zoom_factors, order=1)


def resample_mask_spacing(
    mask: "np.ndarray | nib.Nifti1Image",
    target_spacing: tuple,
    current_spacing: tuple | None = None,
) -> np.ndarray:
    """Resample a segmentation mask to ``target_spacing`` using nearest-neighbour."""
    if isinstance(mask, nib.Nifti1Image):
        current_spacing = mask.header.get_zooms()[:3]
        mask = mask.get_fdata().astype(np.uint8)
    elif current_spacing is None:
        raise ValueError("current_spacing is required when mask is a NumPy array.")
    zoom_factors = np.array(current_spacing) / np.array(target_spacing)
    return zoom(mask, zoom_factors, order=0)


def update_affine(affine: np.ndarray, target_spacing: tuple) -> np.ndarray:
    """Update the diagonal of an affine matrix to reflect new voxel spacing."""
    new_affine = affine.copy()
    for i in range(3):
        sign = -1 if affine[i, i] < 0 else 1
        new_affine[i, i] = sign * target_spacing[i]
    return new_affine


def crop_or_pad_to_size(image: np.ndarray, target_size: tuple) -> np.ndarray:
    """
    Centre-crop or zero-pad a (H, W, D) volume to ``target_size`` (Ht, Wt).
    The depth axis (D) is never touched.
    """
    Hi, Wi, _ = image.shape
    Ht, Wt = target_size

    if Hi == Ht and Wi == Wt:
        return image

    if Hi > Ht or Wi > Wt:
        h_start = (Hi - Ht) // 2
        w_start = (Wi - Wt) // 2
        return image[h_start:h_start + Ht, w_start:w_start + Wt, :]

    pad_h_after = (Ht - Hi) // 2
    pad_h_before = (Ht - Hi) - pad_h_after
    pad_w_after = (Wt - Wi) // 2
    pad_w_before = (Wt - Wi) - pad_w_after
    return np.pad(
        image,
        ((pad_h_before, pad_h_after), (pad_w_before, pad_w_after), (0, 0)),
        mode="constant",
        constant_values=0,
    )


# ── Volume processing ─────────────────────────────────────────────────────────

def process_volume(
    image_path: str,
    label_path: str,
    patient_id: str,
    target_size: tuple,
    target_spacing: tuple | None = None,
    target_orientation: tuple = ("R", "P", "S"),
    rotation_axes: tuple = (0, 1),
    h_min: int = 0,
    h_max: int = 512,
    w_min: int = 0,
    w_max: int = 512,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Load, resample, reorient, rotate and crop a single patient volume.

    Parameters
    ----------
    target_size : tuple (H, W)
        Spatial resolution after resampling and padding/cropping.
    target_spacing : tuple or None
        If provided, resample to this voxel spacing before cropping.
    target_orientation : tuple of axis codes
        Desired NIfTI orientation (e.g. ``("R", "P", "S")``).
    rotation_axes, h_min, h_max, w_min, w_max
        ROI extraction parameters.

    Returns
    -------
    (image, masks, patient_id) — image and masks are (H, W, D) arrays.
    """
    reorient = transforms.Orientation(target_orientation)

    image_nii = nib.load(image_path)
    affine = image_nii.affine

    if target_spacing is not None:
        image = resample_volume_spacing(image_nii, target_spacing)
        image = crop_or_pad_to_size(image, target_size)
        affine = update_affine(affine, target_spacing)
        image, transform = reorient(image, affine)
    else:
        image, transform = reorient(image_nii)

    image = np.rot90(image, k=-1, axes=rotation_axes)
    image = image[h_min:h_max, w_min:w_max, :]

    if os.path.exists(label_path):
        mask_nii = nib.load(label_path)

        if mask_nii.shape[2] != image_nii.shape[2]:
            mask_nii = resample_from_to(mask_nii, image_nii, order=0)

        if target_spacing is not None:
            mask_data = resample_mask_spacing(mask_nii, target_spacing)
            mask_data = crop_or_pad_to_size(mask_data, target_size)
        else:
            mask_data = mask_nii.get_fdata()

        mask_data = mask_data.astype(np.uint8)
        mask_data = apply_orientation(mask_data, transform)
        mask_data = np.rot90(mask_data, k=-1, axes=rotation_axes)
        masks = mask_data[h_min:h_max, w_min:w_max, :]
    else:
        masks = np.zeros_like(image, dtype=np.uint8)

    return image, masks, patient_id


def process_patient_3d(
    image_path: str,
    label_path: str,
    patient_id: str,
    output_dir: str,
    target_size: tuple,
    target_spacing: tuple | None = None,
    subvolume_size: int = 64,
    subvolume_stride: int = 32,
    target_orientation: tuple = ("R", "P", "S"),
    rotation_axes: tuple = (0, 1),
    h_min: int = 0,
    h_max: int = 512,
    w_min: int = 0,
    w_max: int = 512,
) -> tuple[int, dict]:
    """
    Process one patient volume into overlapping 3D sub-volumes and save to disk.

    Parameters
    ----------
    target_size : tuple (H, W)
        Spatial resolution (passed through to ``process_volume``).
    subvolume_size : int
        Depth of each sub-volume in slices.
    subvolume_stride : int
        Stride between consecutive sub-volumes along the depth axis.

    Returns
    -------
    (n_subvolumes, metadata_dict)
    """
    image, masks, patient_id = process_volume(
        image_path=image_path,
        label_path=label_path,
        patient_id=patient_id,
        target_size=target_size,
        target_spacing=target_spacing,
        target_orientation=target_orientation,
        rotation_axes=rotation_axes,
        h_min=h_min, h_max=h_max,
        w_min=w_min, w_max=w_max,
    )

    num_slices = image.shape[2]

    padded = 0
    if num_slices < subvolume_size:
        print(f"⚠️  {patient_id}: fewer slices ({num_slices}) than subvolume_size ({subvolume_size}). Padding.")
        image = pad_volume(image, subvolume_size)
        masks = pad_volume(masks, subvolume_size)
        padded = subvolume_size - num_slices
        num_slices = subvolume_size

    # Transpose: (H, W, D) → (D, H, W)
    image = np.transpose(image, (2, 0, 1))
    masks = np.transpose(masks, (2, 0, 1))

    output_img_dir = os.path.join(output_dir, "images")
    output_mask_dir = os.path.join(output_dir, "masks")
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_mask_dir, exist_ok=True)

    metadata: dict = {}
    subvolume_idx = 0

    for start in range(0, num_slices - subvolume_size + 1, subvolume_stride):
        img_filename = f"image_{patient_id}_{subvolume_idx}.npy"
        mask_filename = f"mask_{patient_id}_{subvolume_idx}.npy"
        save_npy(image[start:start + subvolume_size], os.path.join(output_img_dir, img_filename))
        save_npy(masks[start:start + subvolume_size], os.path.join(output_mask_dir, mask_filename))
        metadata[img_filename] = {
            "patient_id": patient_id,
            "slices": [start, start + subvolume_size - 1],
            "mask_filename": mask_filename,
        }
        subvolume_idx += 1

    if padded > 0 and subvolume_idx > 0:
        last_key = f"image_{patient_id}_{subvolume_idx - 1}.npy"
        metadata[last_key]["padded"] = padded

    # Last sub-volume (handles non-divisible depths)
    if num_slices % subvolume_stride != 0:
        img_filename = f"image_{patient_id}_{subvolume_idx}.npy"
        mask_filename = f"mask_{patient_id}_{subvolume_idx}.npy"
        save_npy(image[-subvolume_size:], os.path.join(output_img_dir, img_filename))
        save_npy(masks[-subvolume_size:], os.path.join(output_mask_dir, mask_filename))
        metadata[img_filename] = {
            "patient_id": patient_id,
            "slices": [num_slices - subvolume_size, num_slices - 1],
            "mask_filename": mask_filename,
        }
        subvolume_idx += 1

    return subvolume_idx, metadata


def reverse_preprocess_mask(
    mask: np.ndarray,
    current_spacing: tuple,
    original_affine: np.ndarray,
    target_size: tuple,
    h_min: int = 0,
    h_max: int = 512,
    w_min: int = 0,
    w_max: int = 512,
    rotation_axes: tuple = (0, 1),
    orientation_transform=None,
    original_spacing: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Invert all preprocessing steps to map a predicted mask back to original space.

    Parameters
    ----------
    target_size : tuple (H, W)
        The spatial resolution used during preprocessing (no longer hardcoded).
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 3:
        raise ValueError("mask must be a 3D NumPy array.")

    # (D, H, W) → (H, W, D)
    mask = np.transpose(mask, (1, 2, 0))

    # Undo ROI crop: embed back into full target_size canvas
    H, W = target_size
    full_mask = np.zeros((H, W, mask.shape[2]), dtype=mask.dtype)
    full_mask[h_min:h_max, w_min:w_max, :] = mask
    mask = full_mask

    # Undo rotation
    mask = np.rot90(mask, k=1, axes=rotation_axes)

    # Undo reorientation
    if orientation_transform is not None:
        mask = apply_orientation(mask, orientation_transform)

    # Undo resampling
    if original_spacing is not None:
        inverse_zoom = np.array(original_spacing) / np.array(current_spacing)
        new_H = int(np.round(H * inverse_zoom[0]))
        new_W = int(np.round(W * inverse_zoom[1]))
        mask = crop_or_pad_to_size(mask, (new_H, new_W))
        mask = resample_mask_spacing(mask, original_spacing, current_spacing)
        mask_affine = original_affine.copy()
    else:
        mask = crop_or_pad_to_size(mask, target_size)
        mask_affine = update_affine(original_affine, current_spacing)

    return mask, mask_affine
