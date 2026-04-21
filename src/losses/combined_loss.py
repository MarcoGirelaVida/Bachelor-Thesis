# This module has been removed.
# CombinedLoss was broken (forward() returned a tuple, not a scalar) and
# was superseded by DiceCELoss in src/losses/dice.py.
# Use DiceCELoss instead.
raise ImportError(
    "CombinedLoss has been removed. Use DiceCELoss from src.losses.dice instead."
)
