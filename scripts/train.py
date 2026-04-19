"""
Training entrypoint for 3D pancreas segmentation models.

Usage
-----
Basic training::

    pixi run python scripts/train.py \\
        --config configs/training/attention_unet3d_baseline.yaml \\
        --experiment attention_unet_baseline_v1

With Telegram notifications::

    pixi run python scripts/train.py \\
        --config configs/training/attention_unet3d_baseline.yaml \\
        --experiment attention_unet_baseline_v1 \\
        --notify

Custom MLflow tracking::

    pixi run python scripts/train.py \\
        --config configs/training/attention_unet3d_baseline.yaml \\
        --experiment attention_unet_baseline_v1 \\
        --mlflow_uri file:///path/to/mlruns \\
        --mlflow_experiment pancreas_specialist

View results::

    mlflow ui --backend-store-uri experiments/mlruns
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import mlflow
from mlflow import MlflowClient

from src.utils.config import load_config, PROJECT_ROOT
from src.training.utils import set_seed, worker_init_fn
from src.data.split_manager import SplitManager
from src.training.setup import get_model, get_loss_fn, get_dataset, get_transforms, get_augment
from src.training.trainer import Trainer
from src.utils.checkpoints import load_checkpoint


def _setup_mlflow(
    tracking_uri: str | None,
    experiment_name: str,
) -> tuple[MlflowClient, str]:
    """
    Configure MLflow tracking and return (client, experiment_id).

    Parameters
    ----------
    tracking_uri : str or None
        MLflow backend URI. Defaults to ``<project_root>/experiments/mlruns``.
    experiment_name : str
        Name of the MLflow experiment to get or create.

    Returns
    -------
    client : MlflowClient
    experiment_id : str
    """
    uri = tracking_uri or f"file://{PROJECT_ROOT}/experiments/mlruns"
    mlflow.set_tracking_uri(uri)

    client = MlflowClient(tracking_uri=uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(experiment_name)
        print(f"📊 Created MLflow experiment '{experiment_name}' (id={experiment_id})")
    else:
        experiment_id = experiment.experiment_id
        print(
            f"📊 Using existing MLflow experiment '{experiment_name}' "
            f"(id={experiment_id})"
        )

    mlflow.set_experiment(experiment_name)
    return client, experiment_id


def _build_notifier(
    args,
    experiment_name: str,
    run_name: str,
    client: MlflowClient,
    experiment_id: str,
):
    """
    Instantiate a Notifier if ``--notify`` was passed and credentials exist.

    Returns None (without raising) if the config file is missing, so training
    continues unaffected.
    """
    if not args.notify:
        return None

    from src.utils.notifier import Notifier

    config_path = PROJECT_ROOT / "configs" / "bot_config.json"
    if not config_path.exists():
        print(
            "⚠️  --notify was set but 'configs/bot_config.json' was not found. "
            "Telegram notifications are disabled for this run.\n"
            "   Copy configs/bot_config.json.template and fill in your credentials."
        )
        return None

    try:
        notifier = Notifier(
            experiment_name=experiment_name,
            run_name=run_name,
            config_path=config_path,
            mlflow_client=client,
            mlflow_experiment_id=experiment_id,
        )
        print(f"📬 Telegram notifier ready (experiment='{experiment_name}', run='{run_name}')")
        return notifier
    except Exception as exc:
        print(f"⚠️  Notifier initialisation failed: {exc}\n   Training continues without notifications.")
        return None


def main():
    parser = argparse.ArgumentParser(description="Train 3D segmentation model.")

    # ── Required ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to training config YAML (relative to project root)."
    )
    parser.add_argument(
        "--experiment", type=str, required=True,
        help="Experiment name / output folder inside experiments/."
    )

    # ── Checkpoint resuming ───────────────────────────────────────────────────
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from the latest checkpoint in the experiment folder."
    )
    parser.add_argument(
        "--resume_from", type=str,
        help="Specific checkpoint .pth path to resume from."
    )

    # ── MLflow ───────────────────────────────────────────────────────────────
    parser.add_argument(
        "--mlflow_uri", type=str, default=None,
        help=(
            "MLflow tracking URI. "
            "Defaults to file://<project_root>/experiments/mlruns."
        ),
    )
    parser.add_argument(
        "--mlflow_experiment", type=str, default=None,
        help=(
            "MLflow experiment name used as a grouping key (e.g. 'pancreas_specialist'). "
            "Defaults to the config 'name' field, or --experiment if absent."
        ),
    )

    # ── Notifications ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--notify", action="store_true",
        help=(
            "Enable Telegram notifications. "
            "Requires configs/bot_config.json with TOKEN and CHAT_ID."
        ),
    )

    args = parser.parse_args()

    # ── Load config ───────────────────────────────────────────────────────────
    config = load_config(args.config)

    experiment_dir = os.path.join(PROJECT_ROOT, "experiments", args.experiment)
    os.makedirs(experiment_dir, exist_ok=True)

    # ── MLflow setup ──────────────────────────────────────────────────────────
    # Experiment name: explicit flag > config 'name' > run folder name
    mlflow_experiment_name = (
        args.mlflow_experiment
        or config.get("name")
        or args.experiment
    )
    mlflow_client, mlflow_experiment_id = _setup_mlflow(
        args.mlflow_uri, mlflow_experiment_name
    )

    # ── Data & device ─────────────────────────────────────────────────────────
    set_seed(42)
    device = torch.device(
        config["training"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"🖥️  Device: {device}")

    split_manager = SplitManager(
        split_file=config["data"]["split_file"],
        root_dir=os.path.join(PROJECT_ROOT, "data"),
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
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["data"].get("batch_size", 2),
        shuffle=False,
        num_workers=config["data"].get("num_workers", 2),
        pin_memory=True,
    )

    # ── Model, loss, optimiser ────────────────────────────────────────────────
    model = get_model(config["model"])
    criterion = get_loss_fn(config["training"])

    learning_rate = config["training"].get("learning_rate", 1e-4)
    weight_decay = config["training"].get("weight_decay", 1e-5)
    optimizer = optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    print(f"🚀 Initialising run '{args.experiment}' — {sum(p.numel() for p in model.parameters()):,} parameters")

    # ── Checkpoint resuming ───────────────────────────────────────────────────
    start_epoch = 1
    if args.resume or args.resume_from:
        checkpoint_path = args.resume_from
        if not checkpoint_path and args.resume:
            checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
            if os.path.exists(checkpoint_dir):
                checkpoints = [
                    f for f in os.listdir(checkpoint_dir)
                    if f.startswith("best_model_epoch") and f.endswith(".pth")
                ]
                if checkpoints:
                    checkpoints.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
                    checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])

        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"🔄 Resuming from {checkpoint_path}")
            start_epoch, _ = load_checkpoint(model, optimizer, checkpoint_path)
            start_epoch += 1
        else:
            raise FileNotFoundError(f"No checkpoint found at '{checkpoint_path}'")

    # ── Notifier ──────────────────────────────────────────────────────────────
    notifier = _build_notifier(
        args=args,
        experiment_name=mlflow_experiment_name,
        run_name=args.experiment,
        client=mlflow_client,
        experiment_id=mlflow_experiment_id,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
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
        patience=patience,
        notifier=notifier,
        config=config,
        mlflow_run_name=args.experiment,
    )
    trainer.start_epoch = start_epoch
    trainer.train()


if __name__ == "__main__":
    main()
