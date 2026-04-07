from src.data.transforms import build_transforms_from_config
from src.data.augmentation_3d import build_3d_augmentations_from_config

def get_transforms(config):
    """
    Get data transformations pipeline.

    Parameters
    ----------
    config : dict
        Configuration dictionary. Expects "transforms" key.

    Returns
    -------
    Callable
        Transformations composed pipeline.
    """
    transforms_config = config.get("transforms", None)
    return build_transforms_from_config(transforms_config)

def get_augment(config):
    """
    Get data augmentation pipeline.

    Parameters
    ----------
    config : dict
        Configuration dictionary. Expects "augmentations" key.

    Returns
    -------
    Callable
        Data augmentation composed pipeline.
    """
    augment_config = config.get("augmentations", None)
    return build_3d_augmentations_from_config(augment_config)
