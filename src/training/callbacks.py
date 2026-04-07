import os
from src.utils.checkpoints import save_checkpoint

class ModelCheckpoint:
    """
    Saves the model based on the validation loss.
    """
    def __init__(self, directory, filename="best_model.pth", save_best_only=True):
        self.directory = directory
        self.filename = filename
        self.save_best_only = save_best_only
        self.best_loss = float("inf")
        os.makedirs(self.directory, exist_ok=True)

    def __call__(self, val_loss, model, optimizer, epoch):
        if val_loss < self.best_loss:
            print(f"Validation loss improved from {self.best_loss:.4f} to {val_loss:.4f}.")
            self.best_loss = val_loss
            filename = f"best_model_epoch_{epoch}.pth" if self.save_best_only else self.filename
            
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=val_loss,
                checkpoint_dir=self.directory,
                filename=filename,
                delete_old=self.save_best_only
            )


class EarlyStopping:
    """
    Stops training if the validation loss does not improve for a given patience.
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
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
