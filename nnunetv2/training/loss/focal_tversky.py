from typing import Callable

import torch
from torch import nn

from nnunetv2.utilities.ddp_allgather import AllGatherGrad


class FocalTverskyLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False,
                 do_bg: bool = False, smooth: float = 1e-5, ddp: bool = True,
                 alpha: float = 0.5, beta: float = 0.5, gamma: float = 1.0):
        """Focal-Tversky loss for small / imbalanced foreground (e.g. PDAC tumor).

        The Tversky index generalises Dice via asymmetric weighting of the two error
        types:  T = TP / (TP + alpha*FP + beta*FN).
          - alpha = beta = 0.5   -> Dice (errors weighted equally)
          - alpha > beta         -> punish FALSE POSITIVES harder (curb spurious islands)
          - beta  > alpha        -> punish FALSE NEGATIVES harder (recover missed volume)
        The focal exponent gamma (>1) concentrates the loss on hard, low-overlap classes
        by raising (1 - T) to a power, so easy cases contribute little gradient.

        Interface mirrors MemoryEfficientSoftDiceLoss: `x` is raw logits (b, c, ...),
        `y` is a label map (b, 1, ...) or one-hot (b, c, ...). do_bg=False drops the
        background channel so the score is driven by the foreground classes.
        """
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.batch_dice = batch_dice
        self.do_bg = do_bg
        self.smooth = smooth
        self.ddp = ddp
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))
            if x.shape == y.shape:
                # already one-hot
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)
            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

        # must be OUTSIDE no_grad so gradients flow through the prediction
        if not self.do_bg:
            x = x[:, 1:]
        y_onehot = y_onehot.float()

        # soft per-(batch, class) confusion counts
        if loss_mask is None:
            tp = (x * y_onehot).sum(axes)
            fp = (x * (1 - y_onehot)).sum(axes)
            fn = ((1 - x) * y_onehot).sum(axes)
        else:
            tp = (x * y_onehot * loss_mask).sum(axes)
            fp = (x * (1 - y_onehot) * loss_mask).sum(axes)
            fn = ((1 - x) * y_onehot * loss_mask).sum(axes)

        if self.batch_dice:
            if self.ddp:
                tp = AllGatherGrad.apply(tp).sum(0)
                fp = AllGatherGrad.apply(fp).sum(0)
                fn = AllGatherGrad.apply(fn).sum(0)
            tp = tp.sum(0)
            fp = fp.sum(0)
            fn = fn.sum(0)

        # Tversky index per class. smooth in both num & denom keeps an absent class
        # (tp=fp=fn=0) at tversky≈1 -> ~0 loss instead of a 0/0 NaN.
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)

        # Focal-Tversky: gamma>1 raises (1 - tversky) to a power, concentrating the
        # gradient on hard, low-overlap classes/cases. gamma=1 recovers plain Tversky.
        ft = (1 - tversky).clamp_min(0) ** self.gamma

        # Reduce over the remaining (batch,) class dims. This is the loss to MINIMISE
        # (no negation, unlike the Dice loss which returns -dice).
        return ft.mean()
