"""Per-case ISO-vs-Median analysis for the anisotropy-gated router hypothesis.
Uses the already-computed 4-fold ensembles (best version of each model). No retraining.
"""
import sys
from pathlib import Path
import numpy as np, SimpleITK as sitk

ROOT = Path("/mnt/homeGPU/mgirela/TFG")
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_and_upload import evaluate, aggregate_subset, NNUNET_RAW  # noqa

DATASET = "Dataset004_PancreasMultilabelCropped2"
GT   = NNUNET_RAW / DATASET / "labelsTs"
IMTS = NNUNET_RAW / DATASET / "imagesTs"
LABELS = [1, 2, 3, 4]
ENS = ROOT / "experiments/nnunet/predictions/ENSEMBLE"
ISO = ENS / "winner_iso4/test"
MED = ENS / "runner_median4/test"

def aniso(case):
    img = sitk.ReadImage(str(IMTS / f"{case}_0000.nii.gz"))
    sx, sy, sz = img.GetSpacing()
    return sz / ((sx + sy) / 2)

iso = evaluate(ISO, GT, LABELS, verbose=False)["per_case"]
med = evaluate(MED, GT, LABELS, verbose=False)["per_case"]
cases = sorted(iso.keys())

def dice(pc, c): return pc[c]["2"]["dice"]
def hd95(pc, c): return pc[c]["2"]["hd95"]

rows = []
for c in cases:
    rows.append((c, aniso(c), dice(iso, c), hd95(iso, c), dice(med, c), hd95(med, c)))
rows.sort(key=lambda r: r[1])

print(f"{'case':<9}{'aniso':>6} | {'ISO_d':>6}{'ISO_hd':>7} | {'MED_d':>6}{'MED_hd':>7} | winner(dice)")
print("-" * 70)
iso_wins = med_wins = 0
for c, a, idc, ihd, mdc, mhd in rows:
    w = "ISO" if idc > mdc + 1e-6 else ("MED" if mdc > idc + 1e-6 else "tie")
    if w == "ISO": iso_wins += 1
    elif w == "MED": med_wins += 1
    flag = "  <== anisotropic" if a >= 1.5 else ""
    print(f"{c:<9}{a:>6.2f} | {idc:>6.3f}{ihd:>7.2f} | {mdc:>6.3f}{mhd:>7.2f} | {w}{flag}")
print(f"\nper-case dice winners: ISO={iso_wins}  MED={med_wins}  (of {len(rows)})")

# correlation: does anisotropy predict (MED_dice - ISO_dice)?
a_arr = np.array([r[1] for r in rows])
diff  = np.array([r[4] - r[2] for r in rows])   # +ve => Median better
r = np.corrcoef(a_arr, diff)[0, 1]
print(f"corr(anisotropy, MED_dice - ISO_dice) = {r:+.3f}   (>0 supports the router)")

# split view
def mean_dice(pc, cs):
    return aggregate_subset(pc, cs, LABELS)["per_class"]["2"]["mean_dice"], \
           aggregate_subset(pc, cs, LABELS)["per_class"]["2"]["mean_hd95"]
aniso_cases = [r[0] for r in rows if r[1] >= 1.5]
iso_cases   = [r[0] for r in rows if r[1] < 1.5]
print(f"\nANISOTROPIC subset ({len(aniso_cases)} cases): ISO {mean_dice(iso,aniso_cases)}  MED {mean_dice(med,aniso_cases)}")
print(f"ISOTROPIC-ish subset ({len(iso_cases)} cases): ISO {mean_dice(iso,iso_cases)}  MED {mean_dice(med,iso_cases)}")

# ---- simulate routers vs baselines (aggregate tumor over ALL 28) ----
def gated(thresh):
    picked = {}
    for c, a, idc, ihd, mdc, mhd in rows:
        src = iso if a <= thresh else med
        picked[c] = src[c]
    agg = aggregate_subset(picked, cases, LABELS)["per_class"]["2"]
    return agg["mean_dice"], agg["mean_hd95"], agg["mean_masd"]

def oracle():
    picked = {c: (iso[c] if dice(iso,c) >= dice(med,c) else med[c]) for c in cases}
    agg = aggregate_subset(picked, cases, LABELS)["per_class"]["2"]
    return agg["mean_dice"], agg["mean_hd95"], agg["mean_masd"]

print("\n==== aggregate tumor over all 28 (Dice / HD95 / MASD) ====")
allm = aggregate_subset(med, cases, LABELS)["per_class"]["2"]
alli = aggregate_subset(iso, cases, LABELS)["per_class"]["2"]
print(f"  ISO-only ensemble : {alli['mean_dice']:.4f} / {alli['mean_hd95']:.3f} / {alli['mean_masd']:.3f}")
print(f"  MED-only ensemble : {allm['mean_dice']:.4f} / {allm['mean_hd95']:.3f} / {allm['mean_masd']:.3f}")
for t in [1.15, 1.2, 1.3, 1.5]:
    d,h,m = gated(t)
    print(f"  gated @aniso<= {t:<4}: {d:.4f} / {h:.3f} / {m:.3f}   (ISO for {sum(1 for r in rows if r[1]<=t)} cases)")
d,h,m = oracle()
print(f"  ORACLE (per-case best): {d:.4f} / {h:.3f} / {m:.3f}")
print("\nDONE")
