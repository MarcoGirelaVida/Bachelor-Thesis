"""
postproc_grid_ablation.py
=========================
Sweep a GRID of connected-component postprocessing configurations on the winning
ds004 fine-tune recipe (fold 0) and log each as a run in the independent MLflow
experiment `Dataset004_PostprocCC_Ablation`.

nnU-Net's automatic `determine_postprocessing` only tries two strategies (largest
whole-foreground, largest per-label). Here we drive nnU-Net's OWN function,
`remove_all_but_largest_component_from_segmentation`, directly — it accepts an int
(one label), a tuple (a MERGED region: union of labels, keep largest component of
the union), or a list of those (chained in order). So this stays 100% within
nnU-Net; we only choose the configurations.

Configs (each = an ordered chain of largest-component ops):
  none                    baseline, no postproc
  lcc_tumor               keep largest tumor {2}                         (current default)
  lcc_pancreas            keep largest pancreas {1}
  lcc_perlabel            keep largest of each label 1,2,3,4 separately  (nnU-Net auto style)
  lcc_panctumor_region    keep largest component of (pancreas UNION tumor) — anatomically
                          motivated: drops tumor islands not attached to the pancreas,
                          even when the island is bigger than the true tumor
  lcc_panctumor_then_tum  (pancreas UNION tumor) region, THEN keep largest tumor
  lcc_allfg_region        keep largest component of the whole foreground union

Protocol: apply each config to the 88 train predictions AND the 28 test predictions,
evaluate with the pipeline's PANTHER evaluate() (dice/nsd5/hd95/masd/volrmse), select
on train (guard: no per-class Dice regression vs baseline; rank survivors by tumor HD95),
report test. trainval_* (22 unbiased val cases) and test_* are logged per run.

Run backgrounded (slow: PANTHER surface distances × 7 configs × 116 cases):
    export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
    bin/pixi run python scripts/postproc_grid_ablation.py > <log> 2>&1
Add --no_upload for a dry run.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_and_upload import (  # noqa: E402
    evaluate, aggregate_subset, to_mlflow_metrics, KFOLD_JSON, NNUNET_RAW,
)
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO  # noqa: E402
from nnunetv2.postprocessing.remove_connected_components import (  # noqa: E402
    remove_all_but_largest_component_from_segmentation as _lcc,
    load_postprocess_save,
)

DATASET  = "Dataset004_PancreasMultilabelCropped2"
TRAINER  = "nnUNetTrainer1e3_250e_DA5_polylrlin"
PLANS    = "ResEncLISO"
CONFIG   = "3d_fullres"
FOLD     = 0
LABELS   = [1, 2, 3, 4]
EXP_NAME = "Dataset004_PostprocCC_Ablation"
RUN_TAG  = "DS4__nnUNetTrainer1e3_250e_DA5_polylrlin__ResEncLISO__3d_fullres__f0__best"
BASE     = PROJECT_ROOT / "experiments" / "nnunet" / "predictions" / RUN_TAG
SCRATCH  = Path("/tmp/claude-10620/-mnt-homeGPU-mgirela-TFG/"
                "5bb33217-f476-4840-9805-6625b9f018e3/scratchpad/pp_grid")

GT_TEST  = NNUNET_RAW / DATASET / "labelsTs"
GT_TRAIN = NNUNET_RAW / DATASET / "labelsTr"

# Each config: ordered list of kwargs dicts for _lcc (empty list = no postproc).
CONFIGS = {
    "none":                   [],
    "lcc_tumor":              [{"labels_or_regions": 2}],
    "lcc_pancreas":           [{"labels_or_regions": 1}],
    "lcc_perlabel":           [{"labels_or_regions": 1}, {"labels_or_regions": 2},
                               {"labels_or_regions": 3}, {"labels_or_regions": 4}],
    "lcc_panctumor_region":   [{"labels_or_regions": (1, 2)}],
    "lcc_panctumor_then_tum": [{"labels_or_regions": (1, 2)}, {"labels_or_regions": 2}],
    "lcc_allfg_region":       [{"labels_or_regions": (1, 2, 3, 4)}],
}


def apply_config(src_dir: Path, dst_dir: Path, kwargs_chain: list):
    """Apply a chain of largest-component ops (nnU-Net's own fn) to every case."""
    rw = SimpleITKIO()
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.glob("*.nii.gz")):
        if not kwargs_chain:                      # baseline: straight copy
            shutil.copy(f, dst_dir / f.name)
        else:
            load_postprocess_save(str(f), str(dst_dir / f.name), rw,
                                  [_lcc] * len(kwargs_chain), kwargs_chain)


def eval_config(name: str, kwargs_chain: list, val_cases: list):
    if name == "none":
        test_dir, train_dir = BASE / "test", BASE / "train"
    else:
        test_dir, train_dir = SCRATCH / name / "test", SCRATCH / name / "train"
        apply_config(BASE / "test",  test_dir,  kwargs_chain)
        apply_config(BASE / "train", train_dir, kwargs_chain)
    test_res  = evaluate(test_dir,  GT_TEST,  LABELS, verbose=False)
    train_res = evaluate(train_dir, GT_TRAIN, LABELS, verbose=False)
    test_agg     = aggregate_subset(test_res["per_case"],
                                    list(test_res["per_case"].keys()), LABELS)
    trainval_agg = aggregate_subset(train_res["per_case"], val_cases, LABELS)
    trainset_agg = aggregate_subset(train_res["per_case"],
                                    list(train_res["per_case"].keys()), LABELS)
    metrics = {}
    metrics.update(to_mlflow_metrics(test_agg,     prefix="test"))
    metrics.update(to_mlflow_metrics(trainval_agg, prefix="trainval"))
    return {"metrics": metrics, "test": test_agg,
            "trainval": trainval_agg, "trainset": trainset_agg}


def per_class(agg, lbl, key):
    return agg["per_class"].get(str(lbl), {}).get(key, float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_upload", action="store_true")
    args = ap.parse_args()

    val_cases = json.load(open(KFOLD_JSON))[str(FOLD)]["val"]

    res = {}
    for name, chain in CONFIGS.items():
        print(f"\n[eval] {name}  chain={chain}", flush=True)
        res[name] = eval_config(name, chain, val_cases)

    # ── selection: guard on no per-class Dice regression (trainset, n=88 = decisive),
    #    then rank survivors by lowest tumor HD95 (the metric FP islands inflate) ──
    base_ts = res["none"]["trainset"]
    survivors = []
    for name in CONFIGS:
        if name == "none":
            continue
        ts = res[name]["trainset"]
        regressed = any(
            per_class(ts, l, "mean_dice") < per_class(base_ts, l, "mean_dice") - 1e-4
            for l in LABELS
        )
        tag = "REGRESSES" if regressed else "ok"
        if not regressed:
            survivors.append(name)
        print(f"   guard {name:<24} -> {tag}", flush=True)
    survivors.sort(key=lambda n: per_class(res[n]["trainset"], 2, "mean_hd95"))
    winner = survivors[0] if survivors else "none"

    # ── report table (TEST, tumor) ──
    print("\n" + "=" * 92)
    print(" Postproc grid — TEST (n=28) tumor | selection guarded+ranked on trainset (n=88)")
    print("=" * 92)
    print(f" {'config':<24} {'Dice':>7} {'HD95':>8} {'MASD':>7} {'NSD5':>7}   "
          f"{'panc.Dice':>9} {'sel(trainHD95)':>14}")
    for name in CONFIGS:
        t = res[name]["test"]
        star = "  <== WINNER" if name == winner else ""
        print(f" {name:<24} "
              f"{per_class(t,2,'mean_dice'):>7.4f} {per_class(t,2,'mean_hd95'):>8.3f} "
              f"{per_class(t,2,'mean_masd'):>7.3f} {per_class(t,2,'mean_nsd5'):>7.4f}   "
              f"{per_class(t,1,'mean_dice'):>9.4f} "
              f"{per_class(res[name]['trainset'],2,'mean_hd95'):>14.3f}{star}")
    print("=" * 92)
    print(f" Guard-surviving configs (train, no Dice regression): {survivors}")
    print(f" Selected winner (min train tumor HD95 among survivors): {winner}")

    if args.no_upload:
        print("\n[--no_upload] nothing logged.")
        return

    import mlflow
    mlflow.set_tracking_uri(os.environ.get(
        "MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT}/experiments/mlruns"))
    mlflow.set_experiment(EXP_NAME)

    for name, chain in CONFIGS.items():
        if name in ("none", "lcc_tumor"):
            continue                       # already logged as baseline_no_pp / largest_cc_pp
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({
                "postproc":         "none" if not chain else "remove_all_but_largest_component",
                "pp_chain":         json.dumps([k["labels_or_regions"] for k in chain]),
                "pp_determined_on": "trainset88_guard_then_tumorHD95",
                "is_selected_winner": str(name == winner),
                "base_run":         "ds004_ft_iso_da5_polylrlin_fold0 (winner)",
                "trainer": TRAINER, "plans": PLANS, "config": CONFIG,
                "fold": FOLD, "checkpoint": "checkpoint_best", "dataset": DATASET,
            })
            mlflow.log_metrics(res[name]["metrics"])
            mlflow.set_tags({
                "analysis": "postproc_cc_ablation", "postproc_config": name,
                "dataset": DATASET, "fold": str(FOLD),
            })
            print(f"[mlflow] '{name}' -> {run.info.run_id} "
                  f"({len(res[name]['metrics'])} metrics)", flush=True)
    print(f"\n[OK] grid logged to experiment '{EXP_NAME}'")


if __name__ == "__main__":
    main()
