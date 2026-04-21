"""
Model factory — instantiate segmentation models from YAML config.

All models share the same config keys:
    type         : "unet3d" | "attention_unet"
    in_channels  : int   (default 1)
    out_channels : int   (default 5)
    channels     : list  (default [32, 64, 128, 256, 320])
    strides      : list  (default [2, 2, 2, 2])
    dropout      : float (default 0.1)

UNet-only extra key:
    num_res_units : int  (default 2)
"""
from monai.networks.nets import UNet, AttentionUnet

_MODELS = {
    "unet3d": UNet,
    "attention_unet": AttentionUnet,
}


def get_model(config: dict):
    """
    Instantiate a 3D segmentation model from the ``model`` config section.

    Parameters
    ----------
    config : dict
        The ``config["model"]`` sub-dict from the experiment YAML.

    Returns
    -------
    torch.nn.Module
        Model instance with a ``.name`` attribute set to the model type string.
    """
    model_type = config.get("type", "unet3d").lower()

    if model_type not in _MODELS:
        raise ValueError(
            f"Unknown model type: '{model_type}'. Available: {list(_MODELS.keys())}"
        )

    channels = tuple(config.get("channels", (32, 64, 128, 256, 320)))
    strides  = tuple(config.get("strides",  (2, 2, 2, 2)))

    kwargs = dict(
        spatial_dims=3,
        in_channels=config.get("in_channels", 1),
        out_channels=config.get("out_channels", 5),
        channels=channels,
        strides=strides,
        dropout=config.get("dropout", 0.1),
    )

    if model_type == "unet3d":
        kwargs["num_res_units"] = config.get("num_res_units", 2)

    model = _MODELS[model_type](**kwargs)
    model.name = model_type
    return model
