from monai.networks.nets import UNet
from src.models.attention_unet import build_attention_unet

_MODELS = {
    "unet": UNet,
    "unet3d": UNet,  # It's the same class because MONAI asks for the spatial_dims parameter inside.
    "attention_unet": build_attention_unet
}

def get_model(config):
    """
    Get the model according to the configuration.
    It expects config["model"] section.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    
    Returns
    -------
    torch.nn.Module
        Model instance.
    """
    model_type = config.get("type", "unet3d").lower()

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(_MODELS.keys())}")

    if model_type == "attention_unet":
        model = build_attention_unet(
            in_channels=config.get("in_channels", 1),
            out_channels=config.get("out_channels", 5),
            channels=tuple(config.get("channels", (32, 64, 128, 256, 320))),
            strides=tuple(config.get("strides", (2, 2, 2, 2))),
            dropout=config.get("dropout", 0.1)
        )
    else:
        # standard unet via monai
        spatial_dims = 3 if model_type == "unet3d" else 2
        
        base_channels = config.get("base_channels", 32)
        channels = [
            base_channels, 
            base_channels*2, 
            base_channels*4, 
            base_channels*8, 
            base_channels*16
        ]
        strides = [2, 2, 2, 2]
            
        model = UNet(
            spatial_dims=spatial_dims,
            in_channels=config.get("in_channels", 1),
            out_channels=config.get("out_channels", 5),
            channels=channels,
            strides=strides,
            num_res_units=config.get("num_res_units", 2),
            dropout=config.get("dropout_rate", 0.1)
        )

    model.name = model_type
    return model
