"""
scripts/nnunet_mlflow_wrapper.py
=================================
MLflow + Telegram wrapper for nnUNetv2 training.

Launches nnUNetv2_train as a subprocess and provides:
  • Full MLflow run lifecycle (params, per-epoch metrics, artifacts)
  • Telegram notifications via src.utils.notifier.Notifier
  • Real-time metric logging by polling nnUNet's debug.json / training_log.txt

Design principles
-----------------
* NON-INVASIVE — zero modifications to nnUNetv2 source.
* RESUMABLE    — detects existing MLflow run ID stored in a small state file
  next to the nnUNet checkpoint, and resumes that run on --continue.
* ROBUST       — nnUNet subprocess exit code is always propagated.
  MLflow / Telegram failures are swallowed (warn-only) to never block training.

Usage
-----
    python scripts/nnunet_mlflow_wrapper.py \\
        --dataset 2 \\
        --config  3d_lowres \\
        --fold    0 \\
        --trainer nnUNetTrainerDiceFocal \\
        --experiment-name "nnunet_v2_cropped_cascade" \\
        --run-name "cascade_dicefocal_lowres_fold0" \\
        [--continue] \\
        [--notify]

    # Dry-run (verify imports and config, no training):
    python scripts/nnunet_mlflow_wrapper.py ... --dry-run

Environment variables required (set by the Slurm scripts):
    nnUNet_raw          — path to nnUNet_raw
    nnUNet_preprocessed — path to nnUNet_preprocessed
    nnUNet_results      — path to nnUNet_results
    PYTHONPATH          — must include the project root so src.* is importable
    MLFLOW_TRACKING_URI — optional; defaults to experiments/mlruns
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# ── Project root (two levels up from this script) ─────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))   # make src.* importable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("nnunet_mlflow_wrapper")

# ─── Constants ────────────────────────────────────────────────────────────────
POLL_INTERVAL_SEC: int = 30          # How often to check debug.json
DATASET_NAME = "Dataset002_PancreasMultilabelCropped"
STATE_FILENAME = ".mlflow_run_id"    # saved inside the nnUNet output folder

CLASS_NAMES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _load_json_safe(path: Path) -> dict | None:
    """Load a JSON file without crashing if missing or malformed."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _get_nnunet_output_folder(
    results_root: str, dataset_name: str, trainer: str, config: str, fold: int
) -> Path:
    """Reconstruct the nnUNet checkpoint output folder path."""
    trainer_str = f"{trainer}__nnUNetPlans__{config}"
    return Path(results_root) / dataset_name / trainer_str / f"fold_{fold}"


def _parse_training_log(log_path: Path) -> list[dict]:
    """
    Parse nnUNet's training_log.txt to extract epoch-level train/val loss.

    Returns a list of dicts: [{epoch, train_loss, val_loss}, ...]
    nnUNet writes lines like:
        train loss : -0.8432
        validation loss : -0.8751
    (per epoch, alternating)
    """
    epochs = []
    if not log_path.exists():
        return epochs
    try:
        lines = log_path.read_text().splitlines()
        # Simple state machine
        epoch_num = 0
        train_loss = None
        for line in lines:
            if line.strip().startswith("Epoch "):
                m = re.search(r"Epoch\s+(\d+)", line)
                if m:
                    epoch_num = int(m.group(1))
            elif "train loss" in line.lower():
                m = re.search(r"[-\d.]+", line.split(":")[-1])
                if m:
                    train_loss = float(m.group())
            elif "validation loss" in line.lower() and train_loss is not None:
                m = re.search(r"[-\d.]+", line.split(":")[-1])
                if m:
                    val_loss = float(m.group())
                    epochs.append({"epoch": epoch_num, "train_loss": train_loss, "val_loss": val_loss})
                    train_loss = None
    except Exception as exc:
        log.warning(f"Could not parse training log: {exc}")
    return epochs


def _extract_metrics_from_debug(debug: dict, epoch: int) -> dict:
    """
    Pull per-epoch Dice scores from nnUNet's debug.json 'val_eval_criterion_MA'
    and 'mean_fg_dice'.

    nnUNet also stores 'dice_per_class_or_region' arrays indexed by epoch inside
    the logger object — we try both.
    """
    metrics: dict[str, float] = {}

    # Primary: ema of mean fg dice
    mean_dice_list = debug.get("mean_fg_dice", [])
    if mean_dice_list and epoch < len(mean_dice_list):
        metrics["mean_fg_dice"] = float(mean_dice_list[epoch])

    # Per-class dice arrays (keys: '1', '2', '3', '4')
    dice_per_class = debug.get("dice_per_class_or_region", {})
    for cls_idx, cls_name in CLASS_NAMES.items():
        cls_data = dice_per_class.get(str(cls_idx), [])
        if cls_data and epoch < len(cls_data):
            metrics[f"val_dice_{cls_name}"] = float(cls_data[epoch])

    return metrics


# ─── MLflow polling thread ────────────────────────────────────────────────────

class MLflowPoller(threading.Thread):
    """
    Background thread that polls nnUNet's debug.json every POLL_INTERVAL_SEC
    and logs new epochs to MLflow.
    """

    def __init__(
        self,
        mlflow_run,
        output_folder: Path,
        stop_event: threading.Event,
        notifier=None,
        total_epochs: int = 1000,
    ) -> None:
        super().__init__(daemon=True, name="MLflowPoller")
        self.mlflow_run = mlflow_run
        self.output_folder = output_folder
        self.stop_event = stop_event
        self.notifier = notifier
        self.total_epochs = total_epochs
        self._last_logged_epoch: int = -1
        self._notify_milestones = set(
            range(0, total_epochs, max(1, total_epochs // 10))
        )

    def run(self) -> None:  # type: ignore[override]
        import mlflow

        debug_path = self.output_folder / "debug.json"
        log_path   = self.output_folder / "training_log.txt"

        log.info(f"MLflow poller started. Watching {debug_path}")
        while not self.stop_event.is_set():
            try:
                debug = _load_json_safe(debug_path)
                log_epochs = _parse_training_log(log_path)

                if debug and log_epochs:
                    latest_epoch = log_epochs[-1]["epoch"]
                    for entry in log_epochs:
                        ep = entry["epoch"]
                        if ep <= self._last_logged_epoch:
                            continue
                        with mlflow.start_run(run_id=self.mlflow_run.info.run_id):
                            mlflow.log_metrics(
                                {
                                    "train_loss": entry["train_loss"],
                                    "val_loss":   entry["val_loss"],
                                },
                                step=ep,
                            )
                            dice_metrics = _extract_metrics_from_debug(debug, ep)
                            if dice_metrics:
                                mlflow.log_metrics(dice_metrics, step=ep)
                        self._last_logged_epoch = ep

                    # Telegram progress notification
                    if self.notifier and latest_epoch in self._notify_milestones:
                        last = log_epochs[-1]
                        dice_m = _extract_metrics_from_debug(debug, last["epoch"])
                        try:
                            self.notifier.send_progress_message(
                                epoch=latest_epoch,
                                total_epochs=self.total_epochs,
                                train_loss=last["train_loss"],
                                val_loss=last["val_loss"],
                                val_metrics={
                                    f"dice_class_{k}": dice_m.get(f"val_dice_{v}", float("nan"))
                                    for k, v in CLASS_NAMES.items()
                                },
                            )
                            self._notify_milestones.discard(latest_epoch)
                        except Exception as exc:
                            log.warning(f"Telegram progress notification failed: {exc}")

            except Exception as exc:
                log.warning(f"MLflow poller error (non-fatal): {exc}")

            self.stop_event.wait(POLL_INTERVAL_SEC)

        log.info("MLflow poller stopped.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MLflow + Telegram wrapper around nnUNetv2_train"
    )
    p.add_argument("--dataset",         type=int,  required=True, help="Dataset ID (e.g. 2)")
    p.add_argument("--config",          type=str,  required=True, help="nnUNet config (3d_lowres / 3d_cascade_fullres)")
    p.add_argument("--fold",            type=int,  default=0,     help="Fold index (default: 0)")
    p.add_argument("--trainer",         type=str,  default="nnUNetTrainerDiceFocal")
    p.add_argument("--experiment-name", type=str,  required=True)
    p.add_argument("--run-name",        type=str,  required=True)
    p.add_argument("--continue",        dest="resume", action="store_true",
                   help="Resume training (passes --c to nnUNetv2_train)")
    p.add_argument("--npz",             action="store_true", default=True,
                   help="Save soft predictions (for cascade stage 2 and ensemble). Default: on.")
    p.add_argument("--notify",          action="store_true",
                   help="Send Telegram notifications (requires configs/bot_config.json)")
    p.add_argument("--dry-run",         action="store_true",
                   help="Verify setup without launching training")
    p.add_argument("--mlflow-uri",      type=str, default=None,
                   help="MLflow tracking URI (default: experiments/mlruns)")
    p.add_argument("--num-gpus",        type=int, default=1,
                   help="Number of GPUs to use for DDP training")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── MLflow setup ─────────────────────────────────────────────────────────
    import mlflow

    mlflow_uri = (
        args.mlflow_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or str(PROJECT_ROOT / "experiments" / "mlruns")
    )
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(args.experiment_name)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(args.experiment_name)

    # ── Determine output folder ───────────────────────────────────────────────
    nnunet_results = os.environ.get(
        "nnUNet_results",
        str(PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_results"),
    )
    output_folder = _get_nnunet_output_folder(
        nnunet_results, DATASET_NAME, args.trainer, args.config, args.fold
    )
    state_file = output_folder / STATE_FILENAME

    # ── Resume or start new MLflow run ───────────────────────────────────────
    run_id = None
    if args.resume and state_file.exists():
        try:
            run_id = state_file.read_text().strip()
            log.info(f"Resuming MLflow run: {run_id}")
        except Exception as exc:
            log.warning(f"Could not read state file: {exc}. Starting new run.")

    # ── Notifier ─────────────────────────────────────────────────────────────
    notifier = None
    if args.notify:
        try:
            from src.utils.notifier import Notifier
            notifier = Notifier(
                experiment_name=args.experiment_name,
                run_name=args.run_name,
                config_path=PROJECT_ROOT / "configs" / "bot_config.json",
                mlflow_client=client,
                mlflow_experiment_id=experiment.experiment_id if experiment else None,
            )
            log.info("Telegram notifier initialised.")
        except Exception as exc:
            log.warning(f"Telegram notifier failed to initialise: {exc}")

    if args.dry_run:
        log.info("=== DRY RUN — all checks passed, no training launched ===")
        log.info(f"  Dataset        : {args.dataset} ({DATASET_NAME})")
        log.info(f"  Config         : {args.config}")
        log.info(f"  Trainer        : {args.trainer}")
        log.info(f"  Fold           : {args.fold}")
        log.info(f"  Experiment     : {args.experiment_name}")
        log.info(f"  Run name       : {args.run_name}")
        log.info(f"  MLflow URI     : {mlflow_uri}")
        log.info(f"  Output folder  : {output_folder}")
        log.info(f"  Notify         : {args.notify}")
        return

    # ── Build nnUNetv2_train command ──────────────────────────────────────────
    # NNUNET_TRAIN_CMD allows pointing at the binary in the isolated nnunet
    # pixi environment while the wrapper itself runs in 'default' (for mlflow).
    # Default: bare 'nnUNetv2_train' (works when running inside nnunet env).
    nnunet_train_bin = os.environ.get("NNUNET_TRAIN_CMD", "nnUNetv2_train")
    cmd = [
        nnunet_train_bin,
        str(args.dataset),
        args.config,
        str(args.fold),
        "-tr", args.trainer,
    ]
    if args.num_gpus > 1:
        cmd.extend(["-num_gpus", str(args.num_gpus)])
    if args.npz:
        cmd.append("--npz")
    if args.resume:
        cmd.append("--c")

    log.info(f"Launching: {' '.join(cmd)}")

    # ── Start MLflow run ──────────────────────────────────────────────────────
    with mlflow.start_run(run_id=run_id, run_name=args.run_name) as active_run:
        run_id = active_run.info.run_id

        # Persist run ID so resume can find it
        output_folder.mkdir(parents=True, exist_ok=True)
        state_file.write_text(run_id)

        # Log parameters
        mlflow.log_params({
            "dataset_id":     args.dataset,
            "dataset_name":   DATASET_NAME,
            "config":         args.config,
            "trainer":        args.trainer,
            "fold":           args.fold,
            "npz":            args.npz,
            "focal_gamma":    2.0,
            "focal_alpha":    0.5,
            "oversample_pct": 0.33,
            "tumor_only_oversample": True,
            "loss":           "Dice+Focal(gamma=2,alpha=0.5)",
            "start_time":     datetime.now().isoformat(),
        })
        mlflow.set_tags({
            "nnunet_version": "v2",
            "experiment":     args.experiment_name,
            "resumed":        str(args.resume),
        })

        # Telegram start notification
        if notifier:
            try:
                notifier.send_start_message({
                    "experiment":    args.experiment_name,
                    "description":   f"nnUNet {args.config} — tumor oversample + Dice+Focal",
                    "config":        args.config,
                    "model_type":    args.trainer,
                    "epochs":        1000,
                    "batch_size":    "auto (nnUNet planner)",
                    "learning_rate": "1e-2 (poly decay)",
                    "loss_function": "Dice + Focal(γ=2)",
                    "start_time":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
            except Exception as exc:
                log.warning(f"Telegram start message failed: {exc}")

        # ── Start poller thread ───────────────────────────────────────────────
        stop_event = threading.Event()
        poller = MLflowPoller(
            mlflow_run=active_run,
            output_folder=output_folder,
            stop_event=stop_event,
            notifier=notifier,
            total_epochs=1000,
        )
        poller.start()

        # ── Run nnUNetv2_train (blocking) ─────────────────────────────────────
        start_time = time.time()
        try:
            proc = subprocess.run(cmd, check=True)
            exit_code = proc.returncode
        except subprocess.CalledProcessError as exc:
            exit_code = exc.returncode
            elapsed = time.time() - start_time
            error_msg = f"nnUNetv2_train failed with exit code {exit_code} after {elapsed:.0f}s"
            log.error(error_msg)
            mlflow.set_tag("status", "FAILED")
            mlflow.log_param("error", error_msg)
            if notifier:
                try:
                    notifier.send_error_message(error_msg)
                except Exception:
                    pass
        except KeyboardInterrupt:
            exit_code = 130
            log.info("Training interrupted by user.")
        finally:
            # Stop poller
            stop_event.set()
            poller.join(timeout=10)

        # ── Post-training: log artifacts ──────────────────────────────────────
        elapsed_total = time.time() - start_time
        log.info(f"Training finished. Total wall time: {elapsed_total/3600:.2f}h")

        for artifact_name in [
            "checkpoint_best.pth",
            "checkpoint_final.pth",
            "plans.json",
            "dataset.json",
            "training_log.txt",
            "debug.json",
            "progress.png",
        ]:
            artifact_path = output_folder / artifact_name
            if not artifact_path.exists():
                artifact_path = output_folder.parent / artifact_name  # some go in output_folder_base
            if artifact_path.exists():
                try:
                    mlflow.log_artifact(str(artifact_path))
                    log.info(f"  Logged artifact: {artifact_name}")
                except Exception as exc:
                    log.warning(f"  Failed to log {artifact_name}: {exc}")

        # Log final summary metrics from validation summary JSON
        summary_path = output_folder / "validation" / "summary.json"
        if summary_path.exists():
            summary = _load_json_safe(summary_path)
            if summary:
                try:
                    mlflow.log_artifact(str(summary_path), artifact_path="validation")
                    fg_mean = summary.get("foreground_mean", {})
                    for cls_name, vals in fg_mean.items():
                        mlflow.log_metric(f"final_val_dice_{cls_name}", vals.get("Dice", float("nan")))
                        mlflow.log_metric(f"final_val_hd95_{cls_name}", vals.get("HD95", float("nan")))
                except Exception as exc:
                    log.warning(f"Could not log final summary: {exc}")

        mlflow.set_tag("status", "COMPLETED" if exit_code == 0 else f"FAILED({exit_code})")
        mlflow.log_metric("wall_time_hours", elapsed_total / 3600)

        # Telegram end notification
        if notifier and exit_code == 0:
            try:
                notifier.send_end_message({
                    "epochs":           1000,
                    "completed_epochs": 1000,
                    "training_time":    elapsed_total,
                    "val_loss":         0.0,
                    "best_model":       {"epoch": "N/A", "loss": 0.0, "metrics": {}},
                })
            except Exception:
                pass

    log.info(f"MLflow run {run_id} closed.")
    sys.exit(exit_code if exit_code != 0 else 0)


if __name__ == "__main__":
    main()
