import os
import torch
import numpy as np

from torch.utils.data import Dataset
from src.data.transforms import standard_transforms


class PancreasDataset3D(Dataset):
    """
    Dataset class for 3D abdominal CT sub-volumes segmentation.
    This class expects the processed Numpy arrays to be loaded into memory.

    Parameters
    ----------
    data_dir : str
        Directory containing the processed 3D data (`images` and `masks`).
    images : list
        List of image filenames.
    masks : list
        List of mask filenames.
    transforms : Optional[Callable], default=None
        Transformations to apply to both images and masks.
    augmentations : Optional[Callable], default=None
        Data augmentations for 3D tasks.
    load_into_memory : bool, optional
        If True, loads all images and masks into RAM during initialization.
        Default is True.
    """
    def __init__(self, data_dir, images, masks, transforms=standard_transforms, augmentations=None, load_into_memory=True):
        self.data_dir = data_dir
        self.images = images
        self.masks = masks
        self.transforms = transforms
        self.augmentations = augmentations
        self.load_into_memory = load_into_memory
        print(f"Loading {len(self.images)} images into memory: {self.load_into_memory}")

        self.image_data = []
        self.mask_data = []

        if self.load_into_memory:
            self._pre_load_data()

    def _pre_load_data(self):
        """Loads all `.npy` files into lists to avoid disk I/O during training."""
        images_dir = os.path.join(self.data_dir, "images")
        masks_dir = os.path.join(self.data_dir, "masks")

        for img_name, mask_name in zip(self.images, self.masks):
            img_path = os.path.join(images_dir, img_name)
            mask_path = os.path.join(masks_dir, mask_name)

            self.image_data.append(np.load(img_path))
            self.mask_data.append(np.load(mask_path))

    def __len__(self):
        return len(self.images)
    
    def get_patient_id(self, idx):
        # image_1.npy -> 1
        # image_1_0.npy -> 1
        return self.images[idx].split("_")[1]

    def __getitem__(self, idx):
        if self.load_into_memory:
            # Copy is made to avoid modifying the original array
            image = self.image_data[idx].copy()
            mask = self.mask_data[idx].copy()
        else:
            img_path = os.path.join(self.data_dir, "images", self.images[idx])
            mask_path = os.path.join(self.data_dir, "masks", self.masks[idx])

            image = np.load(img_path)
            mask = np.load(mask_path)
            
        if self.transforms:
            image, mask = self.transforms(image, mask)
        
        if self.augmentations:
            image, mask = self.augmentations(image, mask)

        return image, mask, self.get_patient_id(idx)
