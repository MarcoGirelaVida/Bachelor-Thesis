import os
import torch
import numpy as np

from torch.utils.data import Dataset


class PancreasDataset3D(Dataset):
    """
    Dataset for 3D abdominal CT sub-volume segmentation.

    Loads preprocessed NumPy sub-volumes from disk (or pre-loads all into RAM).
    Applies transforms then augmentations on each ``__getitem__`` call.

    Parameters
    ----------
    data_dir : str
        Directory containing ``images/`` and ``masks/`` sub-folders.
    images : list[str]
        Image filenames (e.g. ``["image_p01_0.npy", ...]``).
    masks : list[str]
        Corresponding mask filenames.
    transforms : Callable or None
        Pipeline applied to every sample (train + val). Must accept
        ``(np.ndarray, np.ndarray)`` and return ``(Tensor, Tensor)``.
        Pass ``None`` to skip (useful for debugging raw data).
    augmentations : Callable or None
        Additional stochastic augmentations, applied after ``transforms``
        during training only (pass ``None`` for validation).
    load_into_memory : bool
        If True (default), pre-loads all arrays into RAM at init time,
        trading startup latency for zero-disk-I/O during training.
    """

    def __init__(
        self,
        data_dir: str,
        images: list,
        masks: list,
        transforms=None,
        augmentations=None,
        load_into_memory: bool = True,
    ):
        self.data_dir = data_dir
        self.images = images
        self.masks = masks
        self.transforms = transforms
        self.augmentations = augmentations
        self.load_into_memory = load_into_memory

        if transforms is None:
            import warnings
            warnings.warn(
                "PancreasDataset3D: no transforms configured. "
                "Images will be raw NumPy arrays (no windowing, no tensor conversion). "
                "This is fine for inspection but will break the DataLoader.",
                stacklevel=2,
            )

        print(f"Dataset: {len(self.images)} samples | in-memory={self.load_into_memory}")

        self._image_cache: list = []
        self._mask_cache: list = []
        if self.load_into_memory:
            self._preload()

    def _preload(self) -> None:
        """Load all .npy files into RAM to avoid disk I/O during training."""
        images_dir = os.path.join(self.data_dir, "images")
        masks_dir = os.path.join(self.data_dir, "masks")
        for img_name, mask_name in zip(self.images, self.masks):
            self._image_cache.append(np.load(os.path.join(images_dir, img_name)))
            self._mask_cache.append(np.load(os.path.join(masks_dir, mask_name)))

    def __len__(self) -> int:
        return len(self.images)

    def get_patient_id(self, idx: int) -> str:
        """Extract patient ID from filename, e.g. 'image_p01_3.npy' → 'p01'."""
        return self.images[idx].split("_")[1]

    def __getitem__(self, idx: int):
        if self.load_into_memory:
            image = self._image_cache[idx].copy()
            mask = self._mask_cache[idx].copy()
        else:
            image = np.load(os.path.join(self.data_dir, "images", self.images[idx]))
            mask = np.load(os.path.join(self.data_dir, "masks", self.masks[idx]))

        if self.transforms:
            image, mask = self.transforms(image, mask)

        if self.augmentations:
            image, mask = self.augmentations(image, mask)

        return image, mask, self.get_patient_id(idx)
