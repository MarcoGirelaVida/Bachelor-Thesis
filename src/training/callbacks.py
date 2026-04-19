import os
from src.utils.checkpoints import save_checkpoint


class ModelCheckpoint:
    """
    Saves the model whenever validation loss improves.

    Attributes
    ----------
    best_loss : float
        Best validation loss seen so far.
    best_epoch : int
        Epoch at which ``best_loss`` was achieved.
    best_metrics : dict
        Validation metrics dict from the best epoch.
    best_path : str or None
        Absolute path to the currently saved best checkpoint file.
    """

    def __init__(self, directory, filename="best_model.pth", save_best_only=True):
        self.directory = directory
        self.filename = filename
        self.save_best_only = save_best_only
        self.best_loss = float("inf")
        self.best_epoch: int = 0
        self.best_metrics: dict = {}
        self.best_path: str | None = None
        os.makedirs(self.directory, exist_ok=True)

    def __call__(self, val_loss, model, optimizer, epoch, metrics: dict | None = None):
        if val_loss < self.best_loss:
            print(
                f"Validation loss improved "
                f"({self.best_loss:.4f} → {val_loss:.4f}). Saving checkpoint."
            )
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_metrics = metrics or {}

            ckpt_filename = (
                f"best_model_epoch_{epoch}.pth" if self.save_best_only else self.filename
            )
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=val_loss,
                checkpoint_dir=self.directory,
                filename=ckpt_filename,
                delete_old=self.save_best_only,
            )
            self.best_path = os.path.join(self.directory, ckpt_filename)


class EarlyStopping:
    """
    Stops training if validation loss does not improve for ``patience`` epochs.
    """

    def __init__(self, patience=10, verbose=False):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(
                    f"EarlyStopping counter: {self.counter}/{self.patience}"
                )
            if self.counter >= self.patience:
                self.early_stop = True
