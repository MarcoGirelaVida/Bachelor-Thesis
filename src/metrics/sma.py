"""
Segmentation metrics accumulator using MONAI's metric classes.

Public interface
----------------
    acc = SegmentationMetricsAccumulator(include_background=False)
    acc.reset()
    for batch in val_loader:
        acc.update(y_pred, y_true)        # call once per batch
    metrics = acc.aggregate()             # returns a flat dict

``aggregate()`` returns keys like:
    dice_class_1, dice_class_2, ..., dice   (mean over foreground classes)
    iou_class_1,  iou_class_2,  ..., iou
    hd95_class_1, ...                       (only if compute_hausdorff=True)
"""
import logging

import torch
from monai.metrics import DiceMetric, MeanIoU, HausdorffDistanceMetric
from monai.networks.utils import one_hot

_logger = logging.getLogger(__name__)


class SegmentationMetricsAccumulator:
    """
    Accumulate per-batch segmentation metrics and aggregate at epoch end.

    Parameters
    ----------
    include_background : bool
        Whether to include class 0 (background) in the metrics.
        Default False — background is trivially easy and skews results.
    compute_hausdorff : bool
        Whether to compute the Hausdorff distance. Computationally expensive;
        disabled by default. Enable only at test time.
    hausdorff_percentile : float
        Percentile for HD (e.g. 95 for HD95). Default 95.
    """

    def __init__(
        self,
        include_background: bool = False,
        compute_hausdorff: bool = False,
        hausdorff_percentile: float = 95,
    ):
        self.include_background = include_background
        self.compute_hausdorff = compute_hausdorff
        self.hausdorff_percentile = hausdorff_percentile

        self.dice_metric = DiceMetric(
            include_background=include_background,
            reduction="mean_batch",
            get_not_nans=True,
        )
        self.iou_metric = MeanIoU(
            include_background=include_background,
            reduction="mean_batch",
            get_not_nans=True,
        )
        if compute_hausdorff:
            self.hd_metric = HausdorffDistanceMetric(
                include_background=include_background,
                percentile=hausdorff_percentile,
                reduction="mean_batch",
                get_not_nans=True,
            )

    def reset(self) -> None:
        """Clear accumulated state. Call at the start of each epoch."""
        self.dice_metric.reset()
        self.iou_metric.reset()
        if self.compute_hausdorff:
            self.hd_metric.reset()

    @staticmethod
    def _to_onehot(
        y_pred: torch.Tensor, y_true: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convert logits + integer label map to one-hot tensors.

        Parameters
        ----------
        y_pred : torch.Tensor  (B, C, ...)  — raw logits
        y_true : torch.Tensor  (B, ...)     — integer label map

        Returns
        -------
        y_pred_oh, y_true_oh : both (B, C, ...) float one-hot tensors
        """
        n_classes = y_pred.shape[1]
        y_pred_oh = one_hot(y_pred.argmax(dim=1, keepdim=True), num_classes=n_classes)
        y_true_oh = one_hot(y_true.unsqueeze(1).long(), num_classes=n_classes)
        return y_pred_oh, y_true_oh

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor, spacing=None) -> None:
        """
        Accumulate metrics for one batch.

        Parameters
        ----------
        y_pred : torch.Tensor  (B, C, D, H, W)  raw logits
        y_true : torch.Tensor  (B, D, H, W)      integer label map
        spacing : ignored (kept for API compatibility with old code)
        """
        y_pred_oh, y_true_oh = self._to_onehot(y_pred, y_true)
        self.dice_metric(y_pred_oh, y_true_oh)
        self.iou_metric(y_pred_oh, y_true_oh)
        if self.compute_hausdorff:
            self.hd_metric(y_pred_oh, y_true_oh)

    def aggregate(self) -> dict:
        """
        Aggregate metrics across all accumulated batches.

        Returns
        -------
        dict
            Flat dict with per-class and mean metrics. Class indices match
            the original label map (i.e. class 1 = pancreas, 2 = tumor, …).
            When include_background=False, class 0 keys are absent.
        """
        dice_vals, _ = self.dice_metric.aggregate()   # (C,) or (C-1,)
        iou_vals, _ = self.iou_metric.aggregate()

        # MONAI returns C-1 values when include_background=False
        start_class = 0 if self.include_background else 1

        metrics: dict = {}
        for i, class_idx in enumerate(range(start_class, start_class + len(dice_vals))):
            metrics[f"dice_class_{class_idx}"] = dice_vals[i].item()
            metrics[f"iou_class_{class_idx}"] = iou_vals[i].item()

        metrics["dice"] = torch.nanmean(dice_vals).item()
        metrics["iou"] = torch.nanmean(iou_vals).item()

        if self.compute_hausdorff:
            hd_vals, _ = self.hd_metric.aggregate()
            hd_key = f"hd{int(self.hausdorff_percentile)}"
            for i, class_idx in enumerate(range(start_class, start_class + len(hd_vals))):
                metrics[f"{hd_key}_class_{class_idx}"] = hd_vals[i].item()
            metrics[hd_key] = torch.nanmean(hd_vals).item()

        return metrics
