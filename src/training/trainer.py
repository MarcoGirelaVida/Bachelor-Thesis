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
* ``mlflow.log_params``  — all hyperparameters (model arch, LR, loss, …)
* ``mlflow.log_metric``  — per-epoch: ``train_loss``, ``val_loss``,
  ``val/dice``, ``val/dice_pancreas``, ``val/dice_tumor``,
  ``val/dice_veins``, ``val/dice_arteries``
* ``mlflow.log_artifact`` — best checkpoint ``.pth`` file at the end of training
"""

import json
import os
import time
from datetime import datetime

import mlflow
import torch
from tqdm import tqdm

from src.metrics.sma import SegmentationMetricsAccumulator
from src.training.callbacks import ModelCheckpoint, EarlyStopping

# ── Label map (mirrors src/utils/notifier.py) ───────────────────────────────
# Maps class index → human-readable name for console + MLflow metric keys.
_CLASS_LABELS: dict[int, str] = {
    1: "Pancreas",
    2: "Tumor",
    3: "Arteries",
    4: "Veins",
}


class Trainer:
    """
    Trainer class for deep learning models.

    Parameters
    ----------
    model : torch.nn.Module
        The neural network model.
    train_loader : torch.utils.data.DataLoader
        DataLoader for training data.
    val_loader : torch.utils.data.DataLoader
        DataLoader for validation data.
    criterion : callable
        Loss function to optimise.
    optimizer : torch.optim.Optimizer
        Optimiser used for training.
    device : str or torch.device
        Device on which to run training (``"cpu"`` or ``"cuda"``).
    epochs : int
        Total number of training epochs.
    experiment_dir : str
        Directory where checkpoints and the JSON metrics log will be saved.
    patience : int, optional
        Early-stopping patience in epochs, by default 10.
    log_file : str, optional
        Filename for the JSON metrics log, by default ``"metrics.json"``.
    scheduler : torch.optim.lr_scheduler._LRScheduler, optional
        Learning-rate scheduler, by default None.
    notifier : src.utils.notifier.Notifier, optional
        Telegram notifier. If None, no notifications are sent.
    config : dict, optional
        Full config dictionary (as returned by ``load_config``). Used to
        populate MLflow parameter logging and notifier start messages.
    mlflow_run_name : str, optional
        Display name for the MLflow run. Defaults to ``experiment_dir`` basename.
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
        log_file="metrics.json",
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

        # Optional integrations
        self.notifier = notifier
        self.config = config or {}
        self.mlflow_run_name = mlflow_run_name or os.path.basename(experiment_dir)

        # Checkpoints and EarlyStopping
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        self.checkpoint = ModelCheckpoint(checkpoint_dir, save_best_only=True)
        self.early_stopping = EarlyStopping(patience=patience, verbose=True)

        self.log_file = os.path.join(experiment_dir, log_file)
        self.history = self._load_history()

        self.val_metrics = SegmentationMetricsAccumulator(
            zero_division="nan", include_background=False
        )

        # Set model architecture on criterion if supported
        if hasattr(self.criterion, "arch"):
            self.criterion.arch = self.model.name

    # ── History helpers ──────────────────────────────────────────────────────

    def _load_history(self) -> list:
        """Load JSON metrics history if the file exists."""
        if os.path.exists(self.log_file):
            with open(self.log_file, "r") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return []
        return []

    def _save_history(self) -> None:
        """Persist metrics history to a JSON file."""
        with open(self.log_file, "w") as f:
            json.dump(self.history, f, indent=4)

    # ── Logging helpers ──────────────────────────────────────────────────────

    def _log(self, message: str) -> None:
        print(message)

    def _log_metrics(
        self, epoch: int, train_loss: float, val_loss: float, metrics: dict
    ) -> None:
        """Print per-epoch metrics for all non-background classes."""
        class_parts = "  ".join(
            f"Dice {label}: {metrics.get(f'dice_class_{idx}', float('nan')):.4f}"
            for idx, label in _CLASS_LABELS.items()
        )
        self._log(
            f"Epoch {epoch}/{self.start_epoch + self.epochs - 1} — "
            f"Train Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}  "
            f"{class_parts}"
        )

    # ── MLflow helpers ───────────────────────────────────────────────────────

    def _mlflow_params(self) -> dict:
        """Extract a flat dict of hyperparameters for MLflow param logging."""
        params: dict = {}
        model_cfg = self.config.get("model", {})
        params["model_type"] = model_cfg.get("type", "unknown")
        params["model_in_channels"] = model_cfg.get("in_channels")
        params["model_out_channels"] = model_cfg.get("out_channels")
        if model_cfg.get("channels"):
            params["model_channels"] = str(model_cfg.get("channels"))
        if model_cfg.get("strides"):
            params["model_strides"] = str(model_cfg.get("strides"))

        training_cfg = self.config.get("training", {})
        params["learning_rate"] = training_cfg.get("learning_rate")
        params["weight_decay"] = training_cfg.get("weight_decay")
        params["loss_function"] = training_cfg.get("loss_function")
        params["num_epochs"] = training_cfg.get("num_epochs", self.epochs)
        params["patience"] = training_cfg.get("patience")

        data_cfg = self.config.get("data", {})
        params["batch_size"] = data_cfg.get("batch_size")
        params["num_classes"] = data_cfg.get("num_classes")
        params["input_size"] = str(data_cfg.get("input_size"))

        # Strip None values — MLflow rejects them
        return {k: v for k, v in params.items() if v is not None}

    def _mlflow_epoch_metrics(
        self,
        train_loss: float,
        val_loss: float,
        val_metrics: dict,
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

    # ── Notifier summary helpers ─────────────────────────────────────────────

    def _start_summary(self, start_time: str) -> dict:
        """Build the summary dict expected by ``Notifier.send_start_message``."""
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
        """Build the summary dict expected by ``Notifier.send_end_message``."""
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

    # ── Epoch loops ──────────────────────────────────────────────────────────

    def train_epoch(self) -> float:
        """Run a single training epoch and return the average loss."""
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
        """Run a single validation epoch and return (avg_loss, metrics)."""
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

    # ── Main training loop ───────────────────────────────────────────────────

    def train(self) -> None:
        """
        Start the training loop.

        Wraps the entire loop in an MLflow run and fires Telegram notifications
        at the start, every 10% of epochs, on error, and at the end.
        """
        self._log("🚀 Starting training...")

        start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        wall_start = time.time()

        # Track last valid epoch losses for the end/error summary
        last_train_loss = float("nan")
        last_val_loss = float("nan")
        last_val_metrics: dict = {}
        completed_epochs = 0
        notify_interval = max(1, self.epochs // 10)

        with mlflow.start_run(run_name=self.mlflow_run_name):
            # Log hyperparameters once at run start
            params = self._mlflow_params()
            if params:
                mlflow.log_params(params)

            # Export ONNX architecture for Netron
            try:
                self._log("🧠 Exporting model architecture to ONNX for Netron visualization...")
                dummy_images, _, _ = next(iter(self.train_loader))
                dummy_input = dummy_images[0:1].to(self.device)  # BS=1
                
                onnx_path = os.path.join(self.experiment_dir, "model_architecture.onnx")
                with torch.no_grad():
                    torch.onnx.export(
                        self.model,
                        dummy_input,
                        onnx_path,
                        export_params=True,
                        opset_version=14,
                        do_constant_folding=True,
                        input_names=["input"],
                        output_names=["output"],
                    )
                mlflow.log_artifact(onnx_path, artifact_path="architecture")
            except Exception as exc:
                logger_warn(f"Failed to export ONNX architecture: {exc}")

            # Telegram start notification
            if self.notifier:
                try:
                    self.notifier.send_start_message(self._start_summary(start_ts))
                except Exception as exc:
                    logger_warn(f"Notifier start message failed: {exc}")

            try:
                for epoch in range(self.start_epoch, self.start_epoch + self.epochs):
                    # ── Train & validate ──────────────────────────────────
                    train_loss = self.train_epoch()
                    val_loss, val_metrics = self.validate_epoch()

                    last_train_loss = train_loss
                    last_val_loss = val_loss
                    last_val_metrics = val_metrics
                    completed_epochs = epoch - self.start_epoch + 1

                    # ── Console log ───────────────────────────────────────
                    self._log_metrics(epoch, train_loss, val_loss, val_metrics)

                    # ── MLflow metric logging ─────────────────────────────
                    mlflow.log_metrics(
                        self._mlflow_epoch_metrics(train_loss, val_loss, val_metrics),
                        step=epoch,
                    )

                    # ── JSON history (backup) ─────────────────────────────
                    epoch_data = {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    }
                    epoch_data.update(val_metrics)
                    self.history.append(epoch_data)
                    self._save_history()

                    # ── Checkpoint / early stopping ───────────────────────
                    self.checkpoint(val_loss, self.model, self.optimizer, epoch, val_metrics)
                    self.early_stopping(val_loss)

                    # ── LR scheduler ─────────────────────────────────────
                    if self.scheduler:
                        if isinstance(
                            self.scheduler,
                            torch.optim.lr_scheduler.ReduceLROnPlateau,
                        ):
                            self.scheduler.step(val_loss)
                        else:
                            self.scheduler.step()

                    # ── Telegram progress (every ~10%) ────────────────────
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
                            logger_warn(f"Notifier progress message failed: {exc}")

                    if self.early_stopping.early_stop:
                        self._log("⛔ Early stopping triggered.")
                        break

            except Exception as exc:
                # ── Telegram error notification ───────────────────────────
                if self.notifier:
                    try:
                        self.notifier.send_error_message(
                            str(exc), epoch=completed_epochs or None
                        )
                    except Exception:
                        pass
                raise

            # ── Post-training ─────────────────────────────────────────────
            total_time = time.time() - wall_start
            self._log(
                f"🎉 Training completed. Best Val Loss: {self.checkpoint.best_loss:.4f} "
                f"(epoch {self.checkpoint.best_epoch})."
            )

            # Log best checkpoint as MLflow artifact
            best_ckpt = self.checkpoint.best_path
            if best_ckpt and os.path.exists(best_ckpt):
                mlflow.log_artifact(best_ckpt, artifact_path="checkpoints")

            # Log summary metrics
            mlflow.log_metrics(
                {
                    "best/val_loss": self.checkpoint.best_loss,
                    "best/epoch": float(self.checkpoint.best_epoch),
                }
            )
            if self.checkpoint.best_metrics:
                for k, v in self.checkpoint.best_metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"best/{k}", v)

            # ── Telegram end notification ─────────────────────────────────
            if self.notifier:
                try:
                    self.notifier.send_end_message(
                        self._end_summary(
                            completed_epochs=completed_epochs,
                            train_loss=last_train_loss,
                            val_loss=last_val_loss,
                            training_time=total_time,
                        )
                    )
                except Exception as exc:
                    logger_warn(f"Notifier end message failed: {exc}")


def logger_warn(msg: str) -> None:
    """Thin wrapper so trainer does not import logging at module level."""
    import logging
    logging.getLogger(__name__).warning(msg)
