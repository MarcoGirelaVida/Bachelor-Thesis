"""
Data transforms for 3D CT segmentation training.

All transforms operate on (image: np.ndarray, mask: np.ndarray) tuples
and return the same. The image gains a channel dim (C=1) via ToTensor.

Active pipeline (configured via YAML ``transforms`` list):
    ApplyWindow → Normalize → ToTensor

Dropped since original refactor (kept in git history if needed):
    Resize, CropBorders, CropROI, Orientation — belonged to the
    preprocessing script, not the training pipeline.
"""
import numpy as np
import torch


# ── Standalone functions (used by the transform classes below) ────────────────

def apply_window(image: np.ndarray, window_level: float, window_width: float) -> np.ndarray:
    """
    Apply a Hounsfield Unit window to a CT image, mapping the specified
    intensity range to [0, 1] and clipping everything outside.

    Parameters
    ----------
    window_level : float
        Centre of the window (e.g. 50 HU for soft tissue).
    window_width : float
        Full width of the window (e.g. 400 HU).
    """
    window_min = window_level - window_width / 2
    window_max = window_level + window_width / 2
    return (np.clip(image, window_min, window_max) - window_min) / (window_max - window_min)


def normalize(image: np.ndarray) -> np.ndarray:
    """Min-max normalize image to [0, 1]. Returns as-is if constant."""
    lo, hi = image.min(), image.max()
    if lo == hi:
        return image
    return (image - lo) / (hi - lo)


# ── Transform classes ─────────────────────────────────────────────────────────

class ApplyWindow:
    """Apply a HU window to the image (2D or 3D). Mask is passed through."""

    def __init__(self, window_level: float = 50, window_width: float = 400):
        self.window_level = window_level
        self.window_width = window_width

    def __call__(self, image: np.ndarray, mask: np.ndarray):
        return apply_window(image, self.window_level, self.window_width), mask


class Normalize:
    """Min-max normalize the image to [0, 1]. Mask is passed through."""

    def __call__(self, image: np.ndarray, mask: np.ndarray):
        return normalize(image), mask


class ToTensor:
    """
    Convert (image, mask) NumPy arrays to PyTorch tensors.

    image : (D, H, W)  →  (1, D, H, W) float32
    mask  : (D, H, W)  →  (D, H, W)    int64
    """

    def __call__(self, image: np.ndarray, mask: np.ndarray):
        return (
            torch.from_numpy(image).float().unsqueeze(0),
            torch.from_numpy(mask).long(),
        )


class Compose:
    """Apply a sequence of (image, mask) → (image, mask) transforms."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


# ── Transform registry & factory ─────────────────────────────────────────────

_TRANSFORMS = {
    "ApplyWindow": ApplyWindow,
    "Normalize": Normalize,
    "ToTensor": ToTensor,
}


def build_transforms_from_config(config: list | None) -> Compose | None:
    """
    Build a Compose pipeline from a YAML transforms list.

    Parameters
    ----------
    config : list of {name: params} dicts, or None.

    Returns
    -------
    Compose or None if config is None.
    """
    if config is None:
        return None

    transforms_list = []
    for entry in config:
        name, params = next(iter(entry.items()))
        cls = _TRANSFORMS.get(name)
        if cls is None:
            print(f"⚠️  Unknown transform: '{name}' — skipping.")
            continue
        transforms_list.append(cls(**(params or {})))

    return Compose(transforms_list)
