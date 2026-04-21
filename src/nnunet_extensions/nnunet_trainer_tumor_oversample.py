"""
src/nnunet_extensions/nnunet_trainer_tumor_oversample.py
=========================================================
Custom nnUNetv2 trainer that restricts foreground oversampling to the tumor
class (label index 2) only.

Motivation
----------
nnUNet's default oversampling guarantees that 33% of patches in every batch
contain at least one foreground voxel — selected uniformly at random from all
foreground classes (pancreas, tumor, veins, arteries).  With 5 classes and
overwhelmingly abundant pancreas/vein/artery labels, the tumor class (smallest,
most imbalanced) is still frequently missed during the "forced foreground" quota.

Strategy
--------
We subclass nnUNetTrainer and override ``get_dataloaders`` to inject a custom
nnUNetDataLoader subclass.  The subclass overrides ``get_bbox`` so that
whenever force_fg=True it exclusively picks a patch centred on a class-2
(tumor) voxel.

If a given training case has NO tumor voxels (e.g., post-resection scans),
the loader gracefully falls back to any foreground class (identical to the
default behaviour for that case only).

How nnUNetv2 handles oversampling
-----------------------------------
Inside nnUNetDataLoader.generate_train_batch():
    force_fg = self.get_do_oversample(j)         # True for last 33% of batch
    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])

get_bbox(), when force_fg=True, randomly picks from eligible_classes_or_regions
(all classes with at least one voxel in that case).

Our override:  when force_fg=True, filter eligible_classes to {2} if class 2
is present; otherwise fall back to all eligible classes.

This is purely a sampling change — network architecture and loss are unaffected.
"""

from __future__ import annotations

from typing import List, Tuple, Union

import numpy as np
import torch

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# Label index for the tumor class in our dataset.json
TUMOR_LABEL: int = 2


class TumorOversampledDataLoader(nnUNetDataLoader):
    """
    nnUNetDataLoader subclass that restricts force-fg patches to tumor (class 2).

    All other behaviour (probabilistic oversampling flag, padding, augmentation
    pipeline) is inherited unchanged.
    """

    def get_bbox(
        self,
        data_shape: np.ndarray,
        force_fg: bool,
        class_locations: Union[dict, None],
        overwrite_class: Union[int, Tuple[int, ...]] = None,
        verbose: bool = False,
    ):
        """
        If force_fg is True AND class 2 has annotated voxels in this case,
        restrict eligible_classes to {TUMOR_LABEL} before calling the parent.
        Otherwise fall back to the standard behaviour.
        """
        if (
            force_fg
            and class_locations is not None
            and TUMOR_LABEL in class_locations
            and len(class_locations[TUMOR_LABEL]) > 0
        ):
            # Force the parent to centre the patch on a tumor voxel by
            # passing overwrite_class=TUMOR_LABEL
            return super().get_bbox(
                data_shape,
                force_fg=True,
                class_locations=class_locations,
                overwrite_class=TUMOR_LABEL,
                verbose=verbose,
            )

        # No tumor voxels in this case, or not forcing fg → standard behaviour
        return super().get_bbox(
            data_shape,
            force_fg=force_fg,
            class_locations=class_locations,
            overwrite_class=overwrite_class,
            verbose=verbose,
        )


class nnUNetTrainerTumorOversample(nnUNetTrainer):
    """
    nnUNetTrainer variant that forces every "oversampled" patch to be centred
    on a tumor (class 2) voxel rather than any foreground voxel.

    This makes the 33% foreground quota exclusively serve the hardest class,
    significantly increasing the number of gradient steps the network takes on
    tumor-containing patches per epoch.

    Usage (via nnUNetv2 CLI)
    -------------------------
        nnUNetv2_train 2 3d_lowres 0 -tr nnUNetTrainerTumorOversample --npz

    Note: PYTHONPATH must include the project root so that
    src.nnunet_extensions is importable.
    """

    def get_dataloaders(self):
        """
        Identical to the parent implementation except we swap nnUNetDataLoader
        for TumorOversampledDataLoader for the training dataloader.
        The validation dataloader is unchanged (no oversampling there).
        """
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            deep_supervision_scales,
            mirror_axes,
            do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        # ── Training: tumour-aware oversampling ───────────────────────────────
        dl_tr = TumorOversampledDataLoader(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            self.configuration_manager.patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )
        # ── Validation: standard dataloader (no oversampling needed) ──────────
        dl_val = nnUNetDataLoader(
            dataset_val,
            self.batch_size,
            self.configuration_manager.patch_size,
            self.configuration_manager.patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )

        from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
        from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
        from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val   = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )

        _ = next(mt_gen_train)
        _ = next(mt_gen_val)

        self.print_to_log_file(
            f"[TumorOversample] Oversampling restricted to class {TUMOR_LABEL} (tumor). "
            f"oversample_foreground_percent={self.oversample_foreground_percent:.2f}"
        )
        return mt_gen_train, mt_gen_val
