"""
Attention U-Net 3D architecture, imported from MONAI.
"""

from monai.networks.nets import AttentionUnet

def build_attention_unet(
    in_channels: int = 1,
    out_channels: int = 5,
    channels: tuple = (32, 64, 128, 256, 320),
    strides: tuple = (2, 2, 2, 2),
    dropout: float = 0.1,
) -> AttentionUnet:
    """
    Attention U-Net 3D via MONAI.
    channels=(32,64,128,256,320) -> 4 levels of downsampling.
    Titan RTX 24GB: batch_size=2 with subvolumes 64x256x256 approx.
    """
    return AttentionUnet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        dropout=dropout,
    )
