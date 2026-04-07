"""
Checkpoint utilities for saving and resuming training state.
"""
import os
import torch
from tqdm import tqdm


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    checkpoint_dir: str = "checkpoints",
    filename: str = "model.pth",
    delete_old: bool = True,
) -> None:
    """
    Save model + optimizer state as a training checkpoint.

    Parameters
    ----------
    model : torch.nn.Module
    optimizer : torch.optim.Optimizer
    epoch : int
        Current epoch (1-indexed).
    loss : float
        Current validation loss.
    checkpoint_dir : str
        Directory to write the checkpoint.
    filename : str
        Checkpoint filename.
    delete_old : bool
        If True, removes previous best-model checkpoints before saving.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    if delete_old:
        for f in os.listdir(checkpoint_dir):
            if f.startswith("best_model_epoch") and f.endswith(".pth"):
                os.remove(os.path.join(checkpoint_dir, f))

    checkpoint_path = os.path.join(checkpoint_dir, filename)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "loss": loss,
    }
    torch.save(checkpoint, checkpoint_path)
    tqdm.write(f"💾 Checkpoint saved: {checkpoint_path}")


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: str,
):
    """
    Load a checkpoint into model and optimizer.

    Parameters
    ----------
    model : torch.nn.Module
    optimizer : torch.optim.Optimizer
    checkpoint_path : str

    Returns
    -------
    Tuple[int, float]
        (epoch, loss) from the checkpoint.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["epoch"], checkpoint["loss"]
