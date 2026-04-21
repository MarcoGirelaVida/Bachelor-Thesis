# src/models/attention_unet.py has been removed.
# AttentionUnet is now imported directly from MONAI in the model factory:
#
#   from monai.networks.nets import AttentionUnet
#
# Use get_model() from src.training.setup instead of importing this module.
raise ImportError(
    "src.models.attention_unet has been removed. "
    "Use get_model() from src.training.setup, or import AttentionUnet directly "
    "from monai.networks.nets."
)
