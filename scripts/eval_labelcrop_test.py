"""
eval_labelcrop_test.py
======================
Evaluate the DS003 model's predictions on the label-cropped test set
(predictions vs label-cropped GT, identical space) and print the result
side-by-side with the original full-image DS003 test metrics.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from evaluate_panther_metrics import evaluate, CLASS_NAMES  # noqa

PRED = PROJECT_ROOT / "experiments" / "nnunet" / "labelcrop_test" / "predictions"
GT   = PROJECT_ROOT / "experiments" / "nnunet" / "labelcrop_test" / "labels"

# Full-image DS003 test result (from the clean MLflow run), for comparison
FULL = {"pancreas": 0.8116, "tumor": 0.5675, "veins": 0.6895, "arteries": 0.7127}

res = evaluate(PRED, GT, [1, 2, 3, 4], verbose=False)
pc = res["per_case"]

print(f"\nEvaluated {res['n_cases']} cases (label-cropped test set)\n")
print(f"{'Class':<10} {'full-img':>9} {'labelcrop':>10} {'Δ':>8}")
print("-" * 40)
import numpy as np
for lbl in [1, 2, 3, 4]:
    name = CLASS_NAMES[lbl]
    dices = [pc[c][str(lbl)]["dice"] for c in pc if not np.isnan(pc[c][str(lbl)]["dice"])]
    crop_dice = float(np.mean(dices)) if dices else float("nan")
    full_dice = FULL[name]
    delta = crop_dice - full_dice
    arrow = "↑" if delta > 0.005 else ("↓" if delta < -0.005 else "≈")
    print(f"{name:<10} {full_dice:>9.4f} {crop_dice:>10.4f} {delta:>+7.4f} {arrow}")
