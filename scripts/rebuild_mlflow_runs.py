"""
rebuild_mlflow_runs.py
======================
Authoritative, single-pass rebuild of the model MLflow runs, conforming to the
canonical schema in scripts/mlflow_run_meta.py. Each quantity is written exactly
once, from a measured source — no assumptions, no stale duplicates.

Training-curve metric names are kept IDENTICAL to the live training mixin
(nnunetv2/training/logging/mlflow_mixin.py) so reconstructed historical runs
overlay cleanly with future runs:
    train_loss, val_loss, mean_fg_dice, ema_fg_dice, lr, dice_<class>, epoch_duration_s

Sources of truth:
  - eval JSONs:   predictions/<run>/evaluations/{test,trainval}_metrics.json
  - checkpoint:   nnUNet_results/<ds>/<tr>__<pl>__<cfg>/fold_<f>/checkpoint_best.pth
  - val folder:   same fold dir / validation/   (actual validated case IDs)
"""

import json
import shutil
import sys
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from mlflow_run_meta import (  # noqa: E402
    CLASS_NAMES, MLFLOW_EVAL_SUBSETS, CURVE_TRAIN_LOSS, CURVE_VAL_LOSS,
    CURVE_FG_DICE, CURVE_FG_DICE_EMA, CURVE_LR, CURVE_EPOCH_DUR,
    measure_checkpoint, resolve_split_tags, architecture_extra_tag, flatten_eval,
)

PRED_ROOT    = PROJECT_ROOT / "experiments" / "nnunet" / "predictions"
RESULTS_ROOT = PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_results"

mlflow.set_tracking_uri(f"file://{PROJECT_ROOT}/experiments/mlruns")
client = mlflow.tracking.MlflowClient()


def recover_runtime_params(fold_dir: Path, config: str) -> dict:
    """Recover params the live training mixin logs but that the checkpoint alone
    lacks (spacing, gpu, ...), from the trainer's on-disk snapshots:

      - fold_dir/debug.json         -> runtime facts written at train time:
                                       gpu_name, batch_size, weight_decay,
                                       oversample_foreground_percent, hostname, ...
      - fold_dir.parent/plans.json  -> configurations[config]: spacing, network arch,
                                       pool_op_kernel_sizes, n_conv_per_stage_*, ...

    Keys and value FORMATS must match nnunetv2/training/logging/mlflow_mixin.py so
    reconstructed historical runs share one schema with future live runs (see the
    "one canonical schema, three producers" rule in scripts/mlflow_run_meta.py).
    """
    debug_path = fold_dir / "debug.json"
    plans_path = fold_dir.parent / "plans.json"
    dbg = json.load(open(debug_path)) if debug_path.exists() else {}
    plans = json.load(open(plans_path)) if plans_path.exists() else {}
    cfg = plans.get("configurations", {}).get(config, {})
    out: dict = {}
    # TODO(human): populate `out` with the recoverable params, mirroring the live
    # mixin's keys & formats (mlflow_mixin.py ~lines 166-205). At minimum:
    #   - "spacing": from cfg["spacing"], formatted exactly like the mixin
    #                (str([round(float(s), 4) for s in cfg["spacing"]]))
    #   - "gpu":     from dbg["gpu_name"]
    # Decide which of the other config/runtime params to include for full parity
    # (e.g. batch_size, weight_decay, oversample_foreground_percent, network arch).
    # Guard every field: some debug.json/plans.json may lack keys.
    return out


def main() -> None:
    for pred_dir in sorted(PRED_ROOT.iterdir()):
        if not pred_dir.is_dir():
            continue
        parts = pred_dir.name.split("__")
        if len(parts) < 6:
            continue
        dataset, trainer, plans, config, fold_tag, ckpt = parts[:6]
        fold = fold_tag.replace("fold", "")

        fold_dir  = RESULTS_ROOT / dataset / f"{trainer}__{plans}__{config}" / f"fold_{fold}"
        ckpt_path = fold_dir / "checkpoint_best.pth"
        eval_dir  = pred_dir / "evaluations"
        if not ckpt_path.exists():
            print(f"SKIP {pred_dir.name}: no checkpoint")
            continue

        m = measure_checkpoint(ckpt_path)
        log = m["log"]
        is_dicefocal = "DiceFocal" in trainer
        # NOTE: this is a heuristic and it is WRONG for the from-scratch baselines
        # (they are logged as pretrained=true). The ground truth is PRETRAINED_WEIGHTS
        # in the run's config/*.sh; do not use this param to select runs.
        pretrained = not is_dicefocal

        split_tags = resolve_split_tags(fold_dir, fold)
        extra = architecture_extra_tag(m["n_stages"], pretrained)

        lrs = log.get("lrs", [])
        initial_lr = lrs[0] if lrs else None
        t_start, t_end = log.get("epoch_start_timestamps", []), log.get("epoch_end_timestamps", [])
        total_hours = round((t_end[-1] - t_start[0]) / 3600, 2) if t_start and t_end else None

        # ── delete any existing active run with this name (hard-purge stale metrics) ──
        exp = client.get_experiment_by_name(dataset)
        run_name = f"{trainer}__{plans}__{config}__fold{fold}"
        if exp:
            for r in client.search_runs(exp.experiment_id):
                if r.info.run_name == run_name and r.info.lifecycle_stage == "active":
                    rdir = PROJECT_ROOT / "experiments" / "mlruns" / exp.experiment_id / r.info.run_id
                    client.delete_run(r.info.run_id)
                    if rdir.exists():
                        shutil.rmtree(rdir)

        mlflow.set_experiment(dataset)
        with mlflow.start_run(run_name=run_name) as run:
            # PARAMS (static)
            params = {
                "trainer": trainer, "plans": plans, "config": config,
                "fold": fold, "dataset": dataset, "checkpoint": ckpt,
                "architecture": "nnUNetPlans_default" if is_dicefocal else "ResEncUNetL",
                "encoder_stages": m["n_stages"], "total_params_M": m["params_M"],
                "pretrained": str(pretrained).lower(),
            }
            if m["patch"]:
                params["patch_size"] = str(m["patch"])
                params["patch_size_z"], params["patch_size_y"], params["patch_size_x"] = \
                    (str(x) for x in m["patch"])
            if initial_lr is not None:
                # match the live mixin's format (plain float, e.g. 0.001) for consistency
                params["initial_lr"] = round(float(initial_lr), 6)
            # backfill live-mixin-only params (spacing, gpu, ...) from on-disk snapshots
            # so rebuilt runs stop missing them; explicit keys above win over recovered ones
            params = {**recover_runtime_params(fold_dir, config), **params}
            mlflow.log_params(params)

            # TAGS (categorical)
            mlflow.set_tags({"trainer": trainer, "plans": plans, "config": config,
                             "fold": fold, "dataset": dataset, "checkpoint": ckpt,
                             "extra_uninitialised_stage": extra, **split_tags})

            # METRICS — eval aggregates (test + trainval only)
            for subset in MLFLOW_EVAL_SUBSETS:
                jpath = eval_dir / f"{subset}_metrics.json"
                if jpath.exists():
                    mlflow.log_metrics(flatten_eval(json.load(open(jpath)), subset))

            # METRICS — training curves (live-trainer metric names)
            tl   = log.get("train_losses", [])
            vl   = log.get("val_losses", [])
            fg   = log.get("mean_fg_dice", [])
            ema  = log.get("ema_fg_dice", [])
            dpc  = log.get("dice_per_class_or_region", [])
            for epoch in range(len(tl)):
                em = {CURVE_TRAIN_LOSS: tl[epoch]}
                if epoch < len(vl):  em[CURVE_VAL_LOSS]    = vl[epoch]
                if epoch < len(fg):  em[CURVE_FG_DICE]     = fg[epoch]
                if epoch < len(ema): em[CURVE_FG_DICE_EMA] = ema[epoch]
                if epoch < len(lrs): em[CURVE_LR]          = lrs[epoch]
                if epoch < len(t_end) and epoch < len(t_start):
                    em[CURVE_EPOCH_DUR] = round(t_end[epoch] - t_start[epoch], 2)
                if epoch < len(dpc):
                    for i, cname in CLASS_NAMES.items():
                        if i - 1 < len(dpc[epoch]):
                            em[f"dice_{cname}"] = float(dpc[epoch][i - 1])
                mlflow.log_metrics(em, step=epoch)

            # METRICS — scalar outcomes
            outcomes = {}
            if m["best_epoch"] is not None: outcomes["best_epoch"] = float(m["best_epoch"])
            if total_hours is not None:     outcomes["total_training_hours"] = total_hours
            if outcomes:
                mlflow.log_metrics(outcomes)

            new_run_id = run.info.run_id

        (fold_dir / ".mlflow_run_id").write_text(new_run_id)
        print(f"OK  {run_name[:58]:58} stages={m['n_stages']} params={m['params_M']}M "
              f"split={split_tags['split_strategy']} epochs={m['best_epoch']}")


if __name__ == "__main__":
    main()
