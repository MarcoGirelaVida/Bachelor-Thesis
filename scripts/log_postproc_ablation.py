"""
log_postproc_ablation.py
========================
Log an INDEPENDENT MLflow experiment comparing the winning ds004 fine-tune recipe
WITH vs WITHOUT nnU-Net's largest-connected-component postprocessing.

The postprocessing is nnU-Net's built-in "remove all but the largest component",
determined by `nnUNetv2_determine_postprocessing` on the winner's fold-0 validation
set: it was selected ONLY for the tumor label (label 2) — it hurt pancreas/veins/
arteries and those were left untouched. The resulting postprocessing.pkl was applied
to the test (28) and full-train (88) prediction folders (…/test_pp, …/train_pp).

This script does NOT retrain or re-infer. It only (re)computes PANTHER metrics on the
raw vs postprocessed predictions and logs two runs into one new experiment so the
effect can be read off directly — especially HD95, which false-positive islands inflate.

Metrics are produced by the SAME evaluate()/to_mlflow_metrics() as the main pipeline
(scripts/evaluate_and_upload.py + scripts/mlflow_run_meta.py), so names/definitions
match every other run (test_* and trainval_* aggregates only).

Run (repo first on PYTHONPATH, inside pixi):
    export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
    bin/pixi run python scripts/log_postproc_ablation.py
Add --no_upload for a dry run (prints the table, logs nothing).
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_and_upload import (  # noqa: E402
    evaluate, aggregate_subset, to_mlflow_metrics, KFOLD_JSON, NNUNET_RAW,
)

# ── Fixed context: the winning recipe, fold 0 ─────────────────────────────────
DATASET   = "Dataset004_PancreasMultilabelCropped2"
TRAINER   = "nnUNetTrainer1e3_250e_DA5_polylrlin"
PLANS     = "ResEncLISO"
CONFIG    = "3d_fullres"
FOLD      = 0
LABELS    = [1, 2, 3, 4]
EXP_NAME  = "Dataset004_PostprocCC_Ablation"
RUN_TAG   = "DS4__nnUNetTrainer1e3_250e_DA5_polylrlin__ResEncLISO__3d_fullres__f0__best"
BASE      = PROJECT_ROOT / "experiments" / "nnunet" / "predictions" / RUN_TAG

GT_TEST   = NNUNET_RAW / DATASET / "labelsTs"
GT_TRAIN  = NNUNET_RAW / DATASET / "labelsTr"

# The two conditions. Each points at a (test, train) prediction-folder pair.
CONDITIONS = {
    "baseline_no_pp": {
        "test":  BASE / "test",
        "train": BASE / "train",
        "postproc": "none",
    },
    "largest_cc_pp": {
        "test":  BASE / "test_pp",
        "train": BASE / "train_pp",
        "postproc": "remove_all_but_largest_component",
    },
}


def compute(test_dir: Path, train_dir: Path, val_cases: list):
    """Return (mlflow_metrics, test_agg, trainval_agg) for one prediction pair."""
    test_res  = evaluate(test_dir,  GT_TEST,  LABELS, verbose=False)
    train_res = evaluate(train_dir, GT_TRAIN, LABELS, verbose=False)
    test_agg     = aggregate_subset(test_res["per_case"],
                                    list(test_res["per_case"].keys()), LABELS)
    trainval_agg = aggregate_subset(train_res["per_case"], val_cases, LABELS)
    metrics = {}
    metrics.update(to_mlflow_metrics(test_agg,     prefix="test"))
    metrics.update(to_mlflow_metrics(trainval_agg, prefix="trainval"))
    return metrics, test_agg, trainval_agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_upload", action="store_true",
                    help="Compute + print only; do not touch MLflow.")
    args = ap.parse_args()

    for name, cfg in CONDITIONS.items():
        for key in ("test", "train"):
            if not cfg[key].is_dir():
                sys.exit(f"[ERROR] missing prediction folder for '{name}': {cfg[key]}")

    val_cases = json.load(open(KFOLD_JSON))[str(FOLD)]["val"]

    computed = {}
    for name, cfg in CONDITIONS.items():
        print(f"\n[eval] {name}  (test={cfg['test'].name}, train={cfg['train'].name})")
        metrics, test_agg, trainval_agg = compute(cfg["test"], cfg["train"], val_cases)
        computed[name] = {"metrics": metrics, "test": test_agg, "trainval": trainval_agg}

    # ── before/after console summary (tumor is the class of interest) ──────────
    def g(agg, lbl, key):
        return agg["per_class"].get(str(lbl), {}).get(key, float("nan"))
    b, a = computed["baseline_no_pp"], computed["largest_cc_pp"]
    print("\n" + "=" * 78)
    print(" Postproc CC ablation — tumor (label 2), before → after")
    print("=" * 78)
    for subset in ("test", "trainval"):
        for metric, disp in (("mean_dice", "Dice"), ("mean_hd95", "HD95"),
                             ("mean_nsd5", "NSD5"), ("mean_masd", "MASD")):
            bv, av = g(b[subset], 2, metric), g(a[subset], 2, metric)
            print(f" {subset:<9} tumor {disp:<5} {bv:>9.4f} → {av:>9.4f}  "
                  f"(Δ {av - bv:+.4f})")
    print("=" * 78)

    if args.no_upload:
        print("\n[--no_upload] nothing logged to MLflow.")
        return

    import mlflow
    mlflow.set_tracking_uri(os.environ.get(
        "MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT}/experiments/mlruns"))
    mlflow.set_experiment(EXP_NAME)

    for name, cfg in CONDITIONS.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({
                "postproc":         cfg["postproc"],
                "pp_labels":        "tumor(2)" if cfg["postproc"] != "none" else "none",
                "pp_determined_on": "fold0_validation" if cfg["postproc"] != "none" else "n/a",
                "base_run":         "ds004_ft_iso_da5_polylrlin_fold0 (winner)",
                "trainer":          TRAINER,
                "plans":            PLANS,
                "config":           CONFIG,
                "fold":             FOLD,
                "checkpoint":       "checkpoint_best",
                "dataset":          DATASET,
            })
            mlflow.log_metrics(computed[name]["metrics"])
            mlflow.set_tags({
                "analysis":  "postproc_cc_ablation",
                "postproc":  cfg["postproc"],
                "dataset":   DATASET,
                "fold":      str(FOLD),
            })
            print(f"[mlflow] '{name}' → run {run.info.run_id} "
                  f"({len(computed[name]['metrics'])} metrics)")

    print(f"\n[OK] Experiment '{EXP_NAME}' written to "
          f"{PROJECT_ROOT}/experiments/mlruns")


if __name__ == "__main__":
    main()
