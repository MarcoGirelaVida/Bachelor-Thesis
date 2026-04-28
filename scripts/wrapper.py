"""
scripts/wrapper.py
==================
MLflow + Telegram wrapper for nnUNetv2_train.

This script is intentionally thin: it parses arguments, delegates all
domain logic to the ``tracking`` package, and returns the nnUNet exit code.

Usage
-----
    python scripts/wrapper.py \\
        --dataset 2 \\
        --dataset-name Dataset002_PancreasMultilabelCropped \\
        --config  3d_lowres \\
        --fold    0 \\
        --trainer nnUNetTrainerDiceFocal \\
        --experiment-name "nnunet_cascade_cropped" \\
        --run-name "dicefocal_lowres_fold0" \\
        [--continue] [--notify] [--dry-run]

Environment variables (set by Slurm scripts):
    nnUNet_raw, nnUNet_preprocessed, nnUNet_results
    MLFLOW_TRACKING_URI  (optional, defaults to experiments/mlruns)
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlflow

from tracking.config import RunConfig
from tracking.poller import start_poller
from tracking.artifacts import log_training_artifacts, log_validation_summary
from tracking.notifier import Notifier
from tracking.nnunet import read_training_log

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLflow + Telegram wrapper for nnUNetv2_train")
    p.add_argument("--dataset",         type=int, required=True,  help="Dataset ID (e.g. 2)")
    p.add_argument("--dataset-name",    type=str, required=True,  help="nnUNet dataset folder name")
    p.add_argument("--config",          type=str, required=True,  help="3d_lowres | 3d_fullres | 3d_cascade_fullres")
    p.add_argument("--fold",            type=int, default=0,      help="Cross-validation fold (default: 0)")
    p.add_argument("--trainer",         type=str, default="nnUNetTrainer")
    p.add_argument("--experiment-name", type=str, required=True)
    p.add_argument("--run-name",        type=str, required=True)
    p.add_argument("--continue",        dest="resume", action="store_true", help="Resume from checkpoint")
    p.add_argument("--npz",             action="store_true", default=True,  help="Save soft predictions")
    p.add_argument("--notify",          action="store_true", help="Send Telegram notifications")
    p.add_argument("--dry-run",         action="store_true", help="Verify config without training")
    p.add_argument("--mlflow-uri",      type=str, default=None)
    p.add_argument("--num-gpus",        type=int, default=2)
    return p.parse_args()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_notifier(args: argparse.Namespace, experiment_id: str | None) -> Notifier | None:
    if not args.notify:
        return None
    try:
        notifier = Notifier(
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            config_path=PROJECT_ROOT / "configs" / "bot_config.json",
            mlflow_client=mlflow.MlflowClient(),
            mlflow_experiment_id=experiment_id,
        )
        log.info("Telegram notifier initialised.")
        return notifier
    except Exception as exc:
        log.warning(f"Telegram notifier unavailable: {exc}")
        return None


def _run_nnunet(cfg: RunConfig, resume: bool) -> int:
    cmd = cfg.cmd + (["--c"] if resume else [])
    log.info(f"Launching: {' '.join(cmd)}")
    try:
        return subprocess.run(cmd, check=True).returncode
    except subprocess.CalledProcessError as exc:
        log.error(f"nnUNetv2_train failed (exit {exc.returncode})")
        return exc.returncode
    except KeyboardInterrupt:
        log.info("Interrupted.")
        return 130


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cfg  = RunConfig.from_args(args, PROJECT_ROOT)

    if args.dry_run:
        log.info("=== DRY RUN ===")
        for k, v in vars(cfg).items():
            log.info(f"  {k:20s}: {v}")
        return

    mlflow.set_tracking_uri(cfg.mlflow_uri)
    experiment  = mlflow.set_experiment(cfg.experiment_name)
    notifier    = _build_notifier(args, experiment.experiment_id)
    resume_id   = cfg.state_file.read_text().strip() if (args.resume and cfg.state_file.exists()) else None

    with mlflow.start_run(run_id=resume_id, run_name=cfg.run_name) as run:
        cfg.output_folder.mkdir(parents=True, exist_ok=True)
        cfg.state_file.write_text(run.info.run_id)
        cfg.log_to_mlflow()
        mlflow.set_tag("resumed", str(args.resume))

        if notifier:
            notifier.send_start_message({
                "experiment":    cfg.experiment_name,
                "description":   f"nnUNet {cfg.config_name} — {cfg.trainer}",
                "config":        cfg.config_name,
                "model_type":    cfg.trainer,
                "epochs":        1000,
                "batch_size":    "auto (nnUNet planner)",
                "learning_rate": "1e-2 (poly LR decay)",
                "loss_function": cfg.trainer,
                "start_time":    __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

        stop_event = threading.Event()
        poller     = start_poller(run.info.run_id, cfg.output_folder, stop_event, notifier=notifier)

        start_time = time.time()
        exit_code  = _run_nnunet(cfg, args.resume)
        elapsed    = time.time() - start_time

        stop_event.set()
        poller.join(timeout=10)

        log_training_artifacts(run.info.run_id, cfg.output_folder)
        log_validation_summary(run.info.run_id, cfg.output_folder)

        mlflow.set_tag("status", "COMPLETED" if exit_code == 0 else f"FAILED({exit_code})")
        mlflow.log_metric("wall_time_hours", elapsed / 3600)

        if notifier:
            final = read_training_log(cfg.output_folder)
            last  = final[-1] if final else None
            notifier.send_end_message({
                "epochs":           1000,
                "completed_epochs": (last.epoch + 1) if last else "?",
                "training_time":    elapsed,
                "val_loss":         last.val_loss if last else 0.0,
                "best_model": {
                    "epoch":   last.epoch if last else "?",
                    "loss":    last.val_loss if last else 0.0,
                    "metrics": {f"dice_class_{i}": last.dice_per_class.get(n, float("nan"))
                                for i, n in {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}.items()}
                    if last else {},
                },
            })

    log.info(f"Done. MLflow run: {run.info.run_id}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
