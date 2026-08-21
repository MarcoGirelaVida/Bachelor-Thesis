"""
evaluate_ensemble.py
====================
Evaluate an ENSEMBLE prediction folder on the held-out test set and (optionally)
log it to MLflow as a first-class run, using the SAME metric names/schema as
scripts/evaluate_and_upload.py so ensembles are directly comparable to the
single-fold runs in the MLflow UI.

An ensemble has no fold and no training curves, so only the `test_*` metric
family is produced. Runs are tagged `model_kind=ensemble` (single-fold runs get
`model_kind=single_fold` via scripts/tag_model_kind.py) so the UI can filter
`tags.model_kind = 'ensemble'`.

Usage
-----
  python scripts/evaluate_ensemble.py \\
      --pred      experiments/nnunet/predictions/ENSEMBLE/median_plain_f01/test \\
      --run_name  ENSEMBLE_median_plain_f01 \\
      --members   0,1 \\
      --trainer   nnUNetTrainer1e3_250e --plans ResEncLMedian \\
      [--dataset_name Dataset004_PancreasMultilabelCropped2] \\
      [--no_upload]
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_and_upload import aggregate_subset, to_mlflow_metrics  # noqa: E402
from evaluate_panther_metrics import evaluate  # noqa: E402

NNUNET_RAW = Path(os.environ.get(
    "nnUNet_raw", PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_raw"))
MLFLOW_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT / 'experiments' / 'mlruns'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="Ensemble prediction dir (test set).")
    p.add_argument("--run_name", required=True, help="MLflow run name.")
    p.add_argument("--members", required=True,
                   help="Comma-separated fold ids that were ensembled, e.g. 0,1")
    p.add_argument("--trainer", required=True)
    p.add_argument("--plans", required=True)
    p.add_argument("--config", default="3d_fullres")
    p.add_argument("--checkpoint", default="checkpoint_best")
    p.add_argument("--dataset_name", default="Dataset004_PancreasMultilabelCropped2")
    p.add_argument("--labels", default="1,2,3,4")
    p.add_argument("--no_upload", action="store_true")
    args = p.parse_args()

    pred_dir = Path(args.pred).resolve()
    gt_test = NNUNET_RAW / args.dataset_name / "labelsTs"
    labels = [int(x) for x in args.labels.split(",")]
    for d, name in [(pred_dir, "--pred"), (gt_test, "labelsTs")]:
        if not d.is_dir():
            sys.exit(f"[ERROR] {name} not found: {d}")

    print(f"[1/3] Evaluating {pred_dir} against {gt_test} ...")
    res = evaluate(pred_dir, gt_test, labels, verbose=False)
    agg = aggregate_subset(res["per_case"], list(res["per_case"].keys()), labels)
    metrics = to_mlflow_metrics(agg, "test")

    members = [int(x) for x in args.members.split(",")]
    out = {
        "subset": "test",
        "note": (f"Softmax-averaged ensemble of folds {members} "
                 f"({args.trainer} / {args.plans}). Held-out test set, unbiased."),
        "n_cases": agg["n_cases"],
        "ensemble_members": members,
        "foreground_mean": agg["foreground_mean"],
        "per_class": agg["per_class"],
        "per_case": res["per_case"],
    }
    eval_dir = pred_dir.parent / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    json_path = eval_dir / "test_metrics.json"
    json_path.write_text(json.dumps(out, indent=2))
    print(f"[2/3] Saved {json_path}")

    fm = agg["foreground_mean"]
    print(f"\n  n_cases={agg['n_cases']}  fg: dice={fm['mean_dice']:.4f} "
          f"nsd5={fm['mean_nsd5']:.4f} hd95={fm['mean_hd95']:.3f} masd={fm['mean_masd']:.3f}")
    for lbl in sorted(agg["per_class"], key=int):
        c = agg["per_class"][lbl]
        print(f"  label {lbl}: dice={c['mean_dice']:.4f} nsd5={c['mean_nsd5']:.4f} "
              f"hd95={c['mean_hd95']:.3f} masd={c['mean_masd']:.3f}")

    if args.no_upload:
        print("\n[3/3] --no_upload set, skipping MLflow.")
        return

    import mlflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(args.dataset_name)

    # Idempotent: reuse the run with this name if it already exists.
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(args.dataset_name)
    existing = client.search_runs(
        [exp.experiment_id], filter_string=f"tags.mlflow.runName = '{args.run_name}'",
        max_results=1)
    run_id = existing[0].info.run_id if existing else None

    params = {
        "trainer": args.trainer, "plans": args.plans, "config": args.config,
        "fold": "ensemble", "dataset": args.dataset_name,
        "checkpoint": args.checkpoint,
        "ensemble_members": ",".join(str(m) for m in members),
        "ensemble_n_members": len(members),
        "ensemble_method": "mean_softmax",
    }
    tags = dict(params)
    tags["model_kind"] = "ensemble"

    with mlflow.start_run(run_id=run_id, run_name=args.run_name):
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(json_path), artifact_path="evaluations")
    print(f"[3/3] Uploaded to MLflow run '{args.run_name}' "
          f"({'updated' if run_id else 'created'}).")


if __name__ == "__main__":
    main()
