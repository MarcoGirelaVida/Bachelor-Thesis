"""
Low-level I/O helpers for NIfTI and NumPy files.
Used primarily by the preprocessing pipeline.
"""
import os
import json
import numpy as np
import nibabel as nib


def load_nifti(file_path: str):
    """
    Load a NIfTI file and return its data and affine matrix.

    Parameters
    ----------
    file_path : str

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (image_data, affine)
    """
    nifti = nib.load(file_path)
    return nifti.get_fdata().astype(np.float64), nifti.affine


def save_npy(array: np.ndarray, file_path: str) -> None:
    """Save a NumPy array to disk."""
    np.save(file_path, array)


def save_segmentation_mask(mask: np.ndarray, affine: np.ndarray, file_path: str) -> None:
    """
    Save a segmentation mask as a NIfTI file.

    Parameters
    ----------
    mask : np.ndarray
        Integer mask array (dtype will be cast to uint8).
    affine : np.ndarray
        Affine transformation matrix.
    file_path : str
        Must end with .nii or .nii.gz.
    """
    if not file_path.endswith((".nii", ".nii.gz")):
        raise ValueError("file_path must end with .nii or .nii.gz")
    nifti_mask = nib.Nifti1Image(mask.astype(np.uint8), affine=affine)
    nib.save(nifti_mask, file_path)


def get_patients_in_processed_folder(data_dir: str) -> list:
    """
    Return the list of unique patient IDs from a processed folder's metadata.json.

    Parameters
    ----------
    data_dir : str
        Path to the processed data directory (contains metadata.json).

    Returns
    -------
    list[str]
    """
    metadata_path = os.path.join(data_dir, "metadata.json")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    return list({v["patient_id"] for v in metadata.values()})


def get_original_info(raw_dir: str, patient_id: str):
    """
    Load original affine, spacing and orientation from a raw patient NIfTI.

    Parameters
    ----------
    raw_dir : str
        Path to data/raw/.
    patient_id : str
        E.g. "rtum6".

    Returns
    -------
    Tuple[np.ndarray, tuple, tuple]
        (affine, original_spacing, orientation_axcodes)
    """
    volume_path = os.path.join(raw_dir, patient_id, "SEQ", f"CTport-{patient_id}.nii")
    image_nii = nib.load(volume_path)
    affine = image_nii.affine.copy()
    spacing = image_nii.header.get_zooms()[:3]
    orientation = nib.aff2axcodes(image_nii.affine)
    return affine, spacing, orientation
