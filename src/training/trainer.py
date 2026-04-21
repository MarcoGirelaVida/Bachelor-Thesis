"""
Trainer for 3D segmentation models.

Responsibilities
----------------
* Runs the train / validation loop with early stopping and checkpointing.
* Owns the MLflow run lifecycle: starts a run at the beginning of ``train()``,
  logs hyperparameters once, and logs per-epoch metrics at every step.
* Optionally sends Telegram notifications via a ``Notifier`` instance.

MLflow run anatomy
------------------
* ``mlflow.log_params``  — full flattened config (dot-separated keys)
* ``mlflow.log_metric``  — per-epoch: ``train_loss``, ``val_loss``,
  ``val/dice``, ``val/dice_pancreas``, ``val/dice_tumor``,
  ``val/dice_veins``, ``val/dice_arteries``
* ``mlflow.log_artifact`` — best checkpoint ``.pth`` at end of training
"""

import json
import logging
import os
import time
from datetime import datetime

import mlflow
import torch
from tqdm import tqdm

from src.metrics.sma import SegmentationMetricsAccumulator
from src.training.callbacks import ModelCheckpoint, EarlyStopping

_logger = logging.getLogger(__name__)

# Maps class index → human-readable name for console + MLflow metric keys.
_CLASS_LABELS: dict[int, str] = {
    1: "Pancreas",
    2: "Tumor",
    3: "Arteries",
    4: "Veins",
}


# ── Config flattening ─────────────────────────────────────────────────────────

def _flatten_dict(d: dict, prefix: str = "") -> dict:
    """
    Recursively flatten a nested dict to dot-separated keys.
    Non-scalar values are cast to str. None values are dropped
    (MLflow rejects them).

    Example: {"model": {"type": "unet3d"}} → {"model.type": "unet3d"}
    """
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=key))
        elif v is not None:
            out[key] = v if isinstance(v, (int, float, bool)) else str(v)
    return out


# ── Trainer ───────────────────────────────────────────────────────────────────

class Trainer:
    """
    Trainer class for 3D segmentation models.

    Parameters
    ----------
    model : torch.nn.Module
    train_loader : DataLoader
    val_loader : DataLoader
    criterion : callable
        Loss function (scalar output).
    optimizer : torch.optim.Optimizer
    device : str or torch.device
    epochs : int
        Number of training epochs for this run.
    experiment_dir : str
        Directory for checkpoints and the JSONL metrics log.
    patience : int
        Early-stopping patience in epochs (default 10).
    scheduler : LRScheduler or None
    notifier : Notifier or None
        Telegram notifier. None → no notifications.
    config : dict or None
        Full experiment config (for MLflow param logging).
    mlflow_run_name : str or None
        Display name for the MLflow run.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs,
        experiment_dir,
        patience=10,
        log_file="metrics.jsonl",
        scheduler=None,
        notifier=None,
        config: dict | None = None,
        mlflow_run_name: str | None = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.epochs = epochs
        self.experiment_dir = experiment_dir
        self.start_epoch = 1

        self.notifier = notifier
        self.config = config or {}
        self.mlflow_run_name = mlflow_run_name or os.path.basename(experiment_dir)

        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        self.checkpoint = ModelCheckpoint(checkpoint_dir, save_best_only=True)
        self.early_stopping = EarlyStopping(patience=patience, verbose=True)

        self.log_file = os.path.join(experiment_dir, log_file)

        self.val_metrics = SegmentationMetricsAccumulator(include_background=False)

        if hasattr(self.criterion, "arch"):
            self.criterion.arch = self.model.name

    # ── Logging helpers ───────────────────────────────────────────────────────

    def _log_metrics(
        self, epoch: int, train_loss: float, val_loss: float, metrics: dict
    ) -> None:
        """Print per-epoch metrics for all foreground classes."""
        class_parts = "  ".join(
            f"Dice {label}: {metrics.get(f'dice_class_{idx}', float('nan')):.4f}"
            for idx, label in _CLASS_LABELS.items()
        )
        print(
            f"Epoch {epoch}/{self.start_epoch + self.epochs - 1} — "
            f"Train Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}  {class_parts}"
        )

    def _append_history(self, epoch_data: dict) -> None:
        """Append one epoch record to the JSONL history file (O(1) per epoch)."""
        with open(self.log_file, "a") as f:
            f.write(json.dumps(epoch_data) + "\n")

    # ── MLflow helpers ────────────────────────────────────────────────────────

    def _mlflow_params(self) -> dict:
        """Flatten the full config into dot-separated MLflow params."""
        return _flatten_dict(self.config)

    def _mlflow_epoch_metrics(
        self, train_loss: float, val_loss: float, val_metrics: dict
    ) -> dict:
        """Build the per-epoch metric dict for MLflow."""
        m: dict = {"train_loss": train_loss, "val_loss": val_loss}
        if "dice" in val_metrics:
            m["val/dice"] = val_metrics["dice"]
        for idx, label in _CLASS_LABELS.items():
            key = f"dice_class_{idx}"
            if key in val_metrics:
                m[f"val/dice_{label.lower()}"] = val_metrics[key]
        return m

    def _log_config_artifact(self) -> None:
        """Log the full config dict as a JSON artifact in MLflow."""
        if self.config:
            try:
                mlflow.log_dict(self.config, "config.json")
            except Exception as exc:
                _logger.warning("Failed to log config.json to MLflow: %s", exc)

    def _log_data_snapshots(self) -> None:
        """Extract a mid-depth slice from the first batch and log to MLflow."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def _plot_and_log(loader, name):
            if not loader:
                return
            try:
                batch = next(iter(loader))
                images, masks = (batch[0], batch[1]) if isinstance(batch, (list, tuple)) \
                    else (batch["image"], batch["mask"])
                if images.ndim != 5:
                    return
                img = images[0, 0].cpu().numpy()
                mask = masks[0].cpu().numpy()
                if mask.ndim == 4:
                    mask = mask.argmax(axis=0)
                d_mid = img.shape[0] // 2
                fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                axes[0].imshow(img[d_mid], cmap="gray")
                axes[0].set_title(f"CT Image ({name})")
                axes[0].axis("off")
                axes[1].imshow(mask[d_mid], cmap="tab10", interpolation="nearest", vmin=0, vmax=5)
                axes[1].set_title(f"Mask ({name})")
                axes[1].axis("off")
                mlflow.log_figure(fig, f"snapshots/{name}_batch_slice.png")
                plt.close(fig)
            except Exception as exc:
                _logger.warning("Failed to log data snapshot for '%s': %s", name, exc)

        print("📸 Capturing data snapshots...")
        _plot_and_log(self.train_loader, "train")
        _plot_and_log(self.val_loader, "val")

    # ── Notifier summary helpers ──────────────────────────────────────────────

    def _start_summary(self, start_time: str) -> dict:
        training_cfg = self.config.get("training", {})
        data_cfg = self.config.get("data", {})
        model_cfg = self.config.get("model", {})
        return {
            "experiment": self.mlflow_run_name,
            "description": self.config.get("description", ""),
            "config": self.config.get("name", ""),
            "model_type": model_cfg.get("type", "unknown"),
            "epochs": self.epochs,
            "batch_size": data_cfg.get("batch_size", "N/A"),
            "learning_rate": training_cfg.get("learning_rate", "N/A"),
            "loss_function": training_cfg.get("loss_function", "N/A"),
            "start_time": start_time,
        }

    def _end_summary(
        self,
        completed_epochs: int,
        train_loss: float,
        val_loss: float,
        training_time: float,
    ) -> dict:
        return {
            "epochs": self.epochs,
            "completed_epochs": completed_epochs,
            "training_time": training_time,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_model": {
                "epoch": self.checkpoint.best_epoch,
                "loss": self.checkpoint.best_loss,
                "metrics": self.checkpoint.best_metrics,
            },
        }

    # ── Epoch loops ───────────────────────────────────────────────────────────

    def train_epoch(self) -> float:
        """Run one training epoch. Returns average loss over the dataset."""
        self.model.train()
        epoch_loss = 0.0

        pbar = tqdm(self.train_loader, desc="\tTraining", leave=False)
        for images, masks, _ in pbar:
            images, masks = images.to(self.device), masks.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item() * images.size(0)
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        return epoch_loss / len(self.train_loader.dataset)

    def validate_epoch(self) -> tuple[float, dict]:
        """Run one validation epoch. Returns (avg_loss, metrics_dict)."""
        self.model.eval()
        self.val_metrics.reset()
        epoch_loss = 0.0

        pbar = tqdm(self.val_loader, desc="\tValidation", leave=False)
        with torch.no_grad():
            for images, masks, _ in pbar:
                images, masks = images.to(self.device), masks.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                self.val_metrics.update(outputs, masks)
                epoch_loss += loss.item() * images.size(0)
                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        metrics = self.val_metrics.aggregate()
        return epoch_loss / len(self.val_loader.dataset), metrics

    # ── Main training loop ────────────────────────────────────────────────────

    def train(self) -> None:
        """
        Run the full training loop wrapped in an MLflow run.

        Fires Telegram notifications at start, every ~10% of epochs,
        on error, and at completion.
        """
        print("🚀 Starting training...")

        start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        wall_start = time.time()

        last_train_loss = float("nan")
        last_val_loss = float("nan")
        completed_epochs = 0
        notify_interval = max(1, self.epochs // 10)

        with mlflow.start_run(run_name=self.mlflow_run_name):
            params = self._mlflow_params()
            if params:
                mlflow.log_params(params)

            self._log_config_artifact()
            self._log_data_snapshots()

            # Export ONNX architecture for Netron
            try:
                print("🧠 Exporting model architecture to ONNX...")
                dummy_input = next(iter(self.train_loader))[0][0:1].to(self.device)
                onnx_path = os.path.join(self.experiment_dir, "model_architecture.onnx")
                with torch.no_grad():
                    torch.onnx.export(
                        self.model, dummy_input, onnx_path,
                        export_params=True, opset_version=14,
                        do_constant_folding=True,
                        input_names=["input"], output_names=["output"],
                    )
                mlflow.log_artifact(onnx_path, artifact_path="architecture")
            except Exception as exc:
                _logger.warning("Failed to export ONNX architecture: %s", exc)

            if self.notifier:
                try:
                    self.notifier.send_start_message(self._start_summary(start_ts))
                except Exception as exc:
                    _logger.warning("Notifier start message failed: %s", exc)

            try:
                for epoch in range(self.start_epoch, self.start_epoch + self.epochs):
                    train_loss = self.train_epoch()
                    val_loss, val_metrics = self.validate_epoch()

                    last_train_loss = train_loss
                    last_val_loss = val_loss
                    completed_epochs = epoch - self.start_epoch + 1

                    self._log_metrics(epoch, train_loss, val_loss, val_metrics)

                    mlflow.log_metrics(
                        self._mlflow_epoch_metrics(train_loss, val_loss, val_metrics),
                        step=epoch,
                    )

                    # JSONL history — O(1) append, not O(N²) rewrite
                    self._append_history({
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        **val_metrics,
                    })

                    self.checkpoint(val_loss, self.model, self.optimizer, epoch, val_metrics)
                    self.early_stopping(val_loss)

                    if self.scheduler:
                        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            self.scheduler.step(val_loss)
                        else:
                            self.scheduler.step()

                    if self.notifier and completed_epochs % notify_interval == 0:
                        try:
                            self.notifier.send_progress_message(
                                epoch=epoch,
                                total_epochs=self.start_epoch + self.epochs - 1,
                                train_loss=train_loss,
                                val_loss=val_loss,
                                val_metrics=val_metrics,
                            )
                        except Exception as exc:
                            _logger.warning("Notifier progress message failed: %s", exc)

                    if self.early_stopping.early_stop:
                        print("⛔ Early stopping triggered.")
                        break

            except Exception as exc:
                if self.notifier:
                    try:
                        self.notifier.send_error_message(str(exc), epoch=completed_epochs or None)
                    except Exception:
                        pass
                raise

            total_time = time.time() - wall_start
            print(
                f"🎉 Training complete. Best Val Loss: {self.checkpoint.best_loss:.4f} "
                f"(epoch {self.checkpoint.best_epoch})."
            )

            best_ckpt = self.checkpoint.best_path
            if best_ckpt and os.path.exists(best_ckpt):
                mlflow.log_artifact(best_ckpt, artifact_path="checkpoints")

            mlflow.log_metrics({
                "best/val_loss": self.checkpoint.best_loss,
                "best/epoch": float(self.checkpoint.best_epoch),
            })
            if self.checkpoint.best_metrics:
                for k, v in self.checkpoint.best_metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"best/{k}", v)

            if self.notifier:
                try:
                    self.notifier.send_end_message(self._end_summary(
                        completed_epochs=completed_epochs,
                        train_loss=last_train_loss,
                        val_loss=last_val_loss,
                        training_time=total_time,
                    ))
                except Exception as exc:
                    _logger.warning("Notifier end message failed: %s", exc)
