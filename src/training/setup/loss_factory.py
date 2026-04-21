import torch.nn as nn

from src.losses.dice import DiceFocalLoss, DiceCELoss, MulticlassDiceLoss
from src.losses.focal import FocalLoss

_LOSS_FUNCTIONS = {
    "DiceFocalLoss": DiceFocalLoss,
    "DiceCELoss": DiceCELoss,
    "MulticlassDiceLoss": MulticlassDiceLoss,
    "FocalLoss": FocalLoss,
    "CrossEntropyLoss": nn.CrossEntropyLoss,
}


def get_loss_fn(config):
    """
    Instantiate a loss function from the training config section.

    Reads ``config["loss_function"]`` (name) and ``config["loss_params"]``
    (keyword arguments forwarded to the constructor).

    Parameters
    ----------
    config : dict
        ``config["training"]`` sub-dict from the experiment YAML.

    Returns
    -------
    torch.nn.Module
    """
    loss_name = config.get("loss_function", "DiceFocalLoss")

    if loss_name not in _LOSS_FUNCTIONS:
        raise ValueError(
            f"Unknown loss function: '{loss_name}'. "
            f"Available: {list(_LOSS_FUNCTIONS.keys())}"
        )

    loss_params = config.get("loss_params", {})
    return _LOSS_FUNCTIONS[loss_name](**loss_params)
