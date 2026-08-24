"""Multi-window CT input: expand the single normalised CT channel into several
fixed HU windows immediately before the first convolution.

Motivation (measured on the ds004 fingerprint).  ``CTNormalization`` clips the
foreground to ``[p0.5, p99.5] = [-37, 409] HU`` and z-scores by
``(mean 130.62, std 75.26)``.  That is a 446 HU wide window, so the ~20-40 HU that
separates enhancing pancreatic parenchyma from hypodense PDAC occupies only about
0.4 sigma of the input range.  Narrowing the window amplifies exactly that
contrast -- but classes 3/4 (veins, arteries) are contrast-filled and live in the
high-HU range, which a pancreas-optimal window would saturate.  Supplying both as
separate input channels resolves the conflict instead of trading one off against
the other: the network learns per-region which window to believe.

Key enabling property: ``CTNormalization`` is a *clip followed by an affine map*,
so HU is exactly recoverable from the preprocessed tensor anywhere inside the clip
range (verified on ds004 rtum001: recovered min/max = -37.0 / 409.0 HU, matching
the fingerprint percentiles to the digit).  The re-windowing can therefore be done
inside the network at run time and **no re-preprocessing is required** -- the
existing ``nnUNetPlans_3d_fullres_median`` data is reused unchanged, and inference
still consumes ordinary single-channel CT.

Doing the windowing after augmentation (rather than baking three channels into the
dataset) is also the more defensible choice: nnU-Net's intensity augmentations
perturb the raw normalised image, and the windows are then derived from the
perturbed value exactly as they would be at test time.  Pre-baked channels would
let gamma/brightness augmentation drive the three channels out of the mutually
consistent relationship that inference guarantees.

Channel layout (order matters -- see ``load_pretrained_weights``):
    ch0 = identity, i.e. the input the pretrained model was trained on
    ch1 = soft-tissue window, pancreas/tumour discrimination
    ch2 = vessel window, keeps contrast-filled arteries/veins separable

Because ch0 is the identity, a pretrained 1-channel checkpoint transfers exactly:
``load_pretrained_weights`` copies its first-conv kernel onto ch0 and **zeroes**
ch1/ch2, so at step 0 the network is numerically identical to the pretrained model
and the new channels are learned from zero.  There is no input distribution shock,
which is why an aggressive LR warm-up is not needed here.
"""

from typing import Sequence, Tuple

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.lr_schedule.nnUNetTrainer_finetuning import (
    nnUNetTrainer1e3_250e,
)
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)

# How many standard deviations wide we consider a window to be when rescaling it.
# The stock ds004 setup spans (409 - -37) / 75.26 = 5.93 normalised units, so 6
# keeps every channel on the same footing as the identity channel and leaves the
# first conv's weight scale meaningful across channels.
_WINDOW_SPAN_SIGMA = 6.0


def _multiwindow_pre_hook(mean: float, std: float,
                          windows: Sequence[Tuple[float, float]]):
    """Build a forward-pre-hook that maps [B,1,...] -> [B,1+len(windows),...].

    Implemented as a hook rather than a wrapper module on purpose: hooks carry no
    parameters and add no prefix to ``state_dict`` keys, so the network's keys stay
    byte-identical to a stock ResEnc-L.  That keeps ``load_pretrained_weights``
    matching (every key but the first conv), keeps ``network.decoder`` reachable
    for the deep-supervision toggling the trainer does, and means a checkpoint from
    this trainer is structurally a normal nnU-Net checkpoint.
    """

    def hook(module: nn.Module, args):
        x = args[0]
        # Guard: only fire on genuine single-channel input.  Protects against
        # double application (e.g. if a caller pre-expands) and against the dummy
        # forward passes used for graph export.
        if x.ndim < 3 or x.shape[1] != 1:
            return None
        hu = x.float() * std + mean
        chans = [x]
        for lo, hi in windows:
            centre = 0.5 * (lo + hi)
            scale = (hi - lo) / _WINDOW_SPAN_SIGMA
            chans.append(((hu.clamp(lo, hi) - centre) / scale).to(x.dtype))
        return (torch.cat(chans, dim=1),) + tuple(args[1:])

    return hook


class nnUNetTrainer1e3_250e_MultiWindow(nnUNetTrainer1e3_250e):
    """Winning ds004 recipe (plain aug, PolyLR, 1e-3, 250 epochs) on ResEncLMedian,
    with the CT input expanded to identity + soft-tissue + vessel windows.

    Windows are in Hounsfield units.  The defaults target portal-venous pancreas:
    enhancing parenchyma sits around 100-120 HU and PDAC is hypodense at roughly
    60-80 HU, so [0, 200] centres the discriminative band and gives it
    200/6 = 33.3 HU per unit against the stock 75.26 -- about 2.3x the contrast.
    [100, 409] keeps a dedicated high-HU channel for the vessel classes.
    """

    windows: Tuple[Tuple[float, float], ...] = ((0.0, 200.0), (100.0, 409.0))

    @classmethod
    def build_network_architecture(cls,
                                   plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        assert num_input_channels == 1, (
            f"{cls.__name__} expands a single CT channel into HU windows; the dataset "
            f"reports {num_input_channels} input channels, which this trainer cannot handle."
        )
        n_in = 1 + len(cls.windows)
        network = nnUNetTrainer1e3_250e.build_network_architecture(
            plans_manager, configuration_manager, n_in,
            num_output_channels, enable_deep_supervision)

        props = plans_manager.plans["foreground_intensity_properties_per_channel"]["0"]
        mean, std = float(props["mean"]), float(props["std"])
        network.register_forward_pre_hook(_multiwindow_pre_hook(mean, std, cls.windows))
        # Tells load_pretrained_weights to transplant a 1-channel checkpoint's stem
        # onto ch0 and zero the added channels, instead of skipping the stem outright.
        network._nnunet_expand_input_from_1ch = True
        # Same dataset, same label set: keep the trained segmentation head too.
        network._nnunet_same_task_continuation = True
        print(f"[MultiWindow] input 1 -> {n_in} channels | identity + "
              f"{[tuple(w) for w in cls.windows]} HU | CTNorm inverse (mean={mean:.2f}, std={std:.2f})")
        return network


class nnUNetTrainer1e3_250e_MultiWindowSoft(nnUNetTrainer1e3_250e_MultiWindow):
    """Ablation: soft-tissue window only (identity + one extra channel).  Isolates
    whether the gain comes from the pancreas window alone or needs the vessel one."""

    windows: Tuple[Tuple[float, float], ...] = ((0.0, 200.0),)


class nnUNetTrainer1e3_250e_ContCtrl(nnUNetTrainer1e3_250e):
    """Control arm for the multi-window experiment: byte-identical to
    ``nnUNetTrainer1e3_250e``, existing only to claim a *separate* results directory.

    The multi-window runs start from the Median fold-k ``checkpoint_final`` and train
    another 250 epochs, so comparing them against the 250-epoch base would confound
    "multi-window input" with "500 epochs instead of 250".  This trainer continues the
    base recipe for the same extra 250 epochs on the same single channel, isolating the
    windowing.  A distinct class name is required because ``train.sh`` resumes with
    ``--c`` whenever the target fold directory already holds a checkpoint -- pointing the
    original trainer at its own checkpoint would resume the finished run instead of
    starting the control, and would also write into the base model's MLflow run.
    """

    @classmethod
    def build_network_architecture(cls,
                                   plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        network = nnUNetTrainer1e3_250e.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels,
            num_output_channels, enable_deep_supervision)
        # Must match the multi-window arms exactly, or "kept vs re-randomised stem and
        # output head" becomes a second difference between control and treatment.
        network._nnunet_same_task_continuation = True
        return network
