import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.utils.config import load_config, PROJECT_ROOT
from src.training.utils import set_seed, worker_init_fn
from src.data.split_manager import SplitManager
from src.training.setup import get_model, get_loss_fn, get_dataset, get_transforms, get_augment
from src.training.trainer import Trainer
from src.utils.checkpoints import load_checkpoint

def main():
    parser = argparse.ArgumentParser(description="Train 3D segmentation model.")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to training config YAML"
    )
    parser.add_argument(
        "--experiment", type=str, required=True, help="Experiment name/folder"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume training from latest checkpoint"
    )
    parser.add_argument(
        "--resume_from", type=str, help="Specific checkpoint path to resume from"
    )
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    experiment_dir = os.path.join(PROJECT_ROOT, "experiments", args.experiment)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # 1. Setup Data and Device
    set_seed(42)
    device = torch.device(config["training"].get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"🚀 Initializing {args.experiment} on {device}")
    
    split_manager = SplitManager(
        split_file=config["data"]["split_file"], 
        root_dir=os.path.join(PROJECT_ROOT, "data")
    )
    
    transforms = get_transforms(config)
    augment = get_augment(config)
    
    train_dataset = get_dataset(config, split_manager, "train", transforms, augment)
    val_dataset = get_dataset(config, split_manager, "val", transforms, None)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["data"].get("batch_size", 2), 
        shuffle=True, 
        num_workers=config["data"].get("num_workers", 2),
        worker_init_fn=worker_init_fn,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["data"].get("batch_size", 2), 
        shuffle=False, 
        num_workers=config["data"].get("num_workers", 2),
        pin_memory=True
    )
    
    # 2. Setup Model, Loss, Optimizer
    model = get_model(config["model"])
    criterion = get_loss_fn(config["training"])
    
    learning_rate = config["training"].get("learning_rate", 1e-4)
    weight_decay = config["training"].get("weight_decay", 1e-5)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # 3. Handle Checkpoint Resuming
    start_epoch = 1
    if args.resume or args.resume_from:
        checkpoint_path = args.resume_from
        if not checkpoint_path and args.resume:
            checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
            if os.path.exists(checkpoint_dir):
                checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith("best_model_epoch") and f.endswith(".pth")]
                if checkpoints:
                    # Sort by epoch
                    checkpoints.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
                    checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"🔄 Resuming from {checkpoint_path}")
            start_epoch, _ = load_checkpoint(model, optimizer, checkpoint_path)
            start_epoch += 1 # Start from the next epoch
        else:
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")

    # 4. Train
    patience = config["training"].get("patience", 25)
    num_epochs = config["training"].get("num_epochs", 200)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=num_epochs,
        experiment_dir=experiment_dir,
        patience=patience
    )
    trainer.start_epoch = start_epoch
    
    trainer._log(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    trainer.train()

if __name__ == "__main__":
    main()
