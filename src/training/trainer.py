import json
import os
import torch
from tqdm import tqdm
from src.metrics.sma import SegmentationMetricsAccumulator
from src.training.callbacks import ModelCheckpoint, EarlyStopping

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
        Loss function to optimize.
    optimizer : torch.optim.Optimizer
        Optimizer used for training.
    device : str or torch.device
        Device on which to run the training ("cpu" or "cuda").
    epochs : int
        Total number of training epochs.
    experiment_dir : str
        Directory where results and checkpoints will be saved.
    log_file : str, optional
        Filename for the JSON log containing metrics, by default "metrics.json".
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

        # Checkpoints and EarlyStopping
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        self.checkpoint = ModelCheckpoint(checkpoint_dir, save_best_only=True)
        self.early_stopping = EarlyStopping(patience=patience, verbose=True)

        self.log_file = os.path.join(experiment_dir, log_file)
        self.history = self._load_history()

        self.val_metrics = SegmentationMetricsAccumulator(
            zero_division="nan", include_background=False
        )

        # Set model architecture on criterion
        if hasattr(self.criterion, "arch"):
            self.criterion.arch = self.model.name

    def _load_history(self):
        """Loads execution history if the file exists."""
        if os.path.exists(self.log_file):
            with open(self.log_file, "r") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return []
        return []

    def _save_history(self):
        """Saves execution history to a JSON file."""
        with open(self.log_file, "w") as f:
            json.dump(self.history, f, indent=4)

    def _log(self, message):
        print(message)

    def _log_metrics(self, epoch, train_loss, val_loss, metrics):
        """Calculates and logs metrics for the epoch."""
        dice_class_1 = metrics.get('dice_class_1', 0)
        dice_class_2 = metrics.get('dice_class_2', 0)
        
        self._log(
            f"Epoch {epoch}/{self.epochs} - "
            f"Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - "
            f"Dice Pancreas: {dice_class_1:.4f} - Dice Tumor: {dice_class_2:.4f}"
        )   

    def train_epoch(self):
        """Runs a single training epoch."""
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
            pbar.set_postfix({"Loss": loss.item()})

        return epoch_loss / len(self.train_loader.dataset)

    def validate_epoch(self):
        """Runs a single validation epoch."""
        self.model.eval()
        self.val_metrics.reset()
        epoch_loss = 0.0

        pbar = tqdm(self.val_loader, desc="\tValidation", leave=False)
        with torch.no_grad():
            for images, masks, _ in pbar:
                images, masks = images.to(self.device), masks.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                # Batch metrics
                _ = self.val_metrics.update(outputs, masks)

                epoch_loss += loss.item() * images.size(0)
                pbar.set_postfix({"Loss": loss.item()})

        metrics = self.val_metrics.aggregate()
        return epoch_loss / len(self.val_loader.dataset), metrics

    def train(self):
        """Starts the training process."""
        self._log("🚀 Starting training...")
        
        for epoch in range(self.start_epoch, self.start_epoch + self.epochs):
            # Training phase
            train_loss = self.train_epoch()

            # Validation phase
            val_loss, val_metrics = self.validate_epoch()

            # Log metrics
            self._log_metrics(epoch, train_loss, val_loss, val_metrics)

            # Execution history
            epoch_data = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
            # Append validation metrics
            epoch_data.update(val_metrics)
            self.history.append(epoch_data)
            self._save_history()

            # Checkpoints / Early Stopping
            self.checkpoint(val_loss, self.model, self.optimizer, epoch)
            self.early_stopping(val_loss)

            # Scheduler step
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:    
                    self.scheduler.step()

            if self.early_stopping.early_stop:
                self._log("⛔ Early stopping triggered.")
                break

        print(f"🎉 Training completed. Better Loss: {self.checkpoint.best_loss:.4f}.")
