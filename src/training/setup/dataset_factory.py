import os
from src.data.dataset3d import PancreasDataset3D
from src.data.split_manager import SplitManager

def get_dataset(config, split_manager, split_type: str, transforms=None, augment=None, fold_idx: int = None):
    """
    Create a PancreasDataset3D Dataset instance based on the configuration.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    split_manager : SplitManager
        SplitManager instance to load the data split.
    split_type : str
        Type of the split ("train", "val", "test").
    transforms : Callable, optional
        Transformations to apply.
    augment : Callable, optional
        Data augmentation pipeline.
    fold_idx : int, optional
        Index of the partition when using cross-validation.
    
    Returns
    -------
    PancreasDataset3D
        Dataset instance.
    """
    processed_dir = config["data"]["processed_dir"]

    # Load splits
    split_manager.load_split_patients(
        processed_dir=processed_dir, split_type=split_type, fold_idx=fold_idx
    )
    images, masks = split_manager.get_split_files(split_type=split_type)

    if not images or not masks:
        raise ValueError(f"No samples found for split '{split_type}' in directory {processed_dir}")

    # Build and return PancreasDataset3D
    dataset = PancreasDataset3D(
        data_dir=processed_dir,
        images=images,
        masks=masks,
        transforms=transforms,
        augmentations=augment,
        load_into_memory=config["training"].get("load_into_memory", True)
    )

    return dataset
