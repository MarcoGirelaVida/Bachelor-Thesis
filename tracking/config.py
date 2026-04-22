"""
tracking/config.py
==================
Immutable run configuration — the single source of truth for one training run.

All derived values (output folder path, nnUNet CLI command, MLflow state file)
are computed from the same set of base fields. This eliminates the "string
scattered through main()" anti-pattern and makes every assumption explicit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# nnUNet always trains for exactly 1000 epochs.
# This is hard-coded inside nnUNetTrainer and cannot be changed via CLI.
NNUNET_NUM_EPOCHS: int = 1000

# File written next to the checkpoint to persist the MLflow run ID across
# job restarts (Slurm preemption, manual --continue).
_STATE_FILENAME = ".mlflow_run_id"

# Maps label index → human-readable class name (matches our dataset.json).
CLASS_NAMES: dict[int, str] = {
    1: "pancreas",
    2: "tumor",
    3: "veins",
    4: "arteries",
}


@dataclass(frozen=True)
class RunConfig:
    """
    Complete, immutable description of a single nnUNet training run.

    Construct via `RunConfig.from_args()` — never build by hand in scripts.

    Attributes
    ----------
    experiment_name : str
        MLflow experiment name (shared across folds / trainer variants).
    run_name : str
        Unique name for this specific run shown in the MLflow UI.
    dataset_id : int
        nnUNet numeric dataset identifier (e.g. 2).
    dataset_name : str
        nnUNet dataset folder name (e.g. ``Dataset002_PancreasMultilabelCropped``).
    config_name : str
        nnUNet configuration: ``3d_lowres``, ``3d_fullres``, or
        ``3d_cascade_fullres``.
    fold : int
        Cross-validation fold index (0-based).
    trainer : str
        nnUNetTrainer class name (e.g. ``nnUNetTrainerDiceFocal``).
    npz : bool
        Whether to save soft predictions (.npz). Required for cascade / ensemble.
    num_gpus : int
        Number of GPUs for DDP training. 1 = single-GPU (default).
    mlflow_uri : str
        MLflow tracking server URI or local path.
    output_folder : Path
        Absolute path to the nnUNet checkpoint output directory.
        Derived from ``nnUNet_results / dataset_name / trainer__plan__config / fold_N``.
    """

    experiment_name: str
    run_name: str
    dataset_id: int
    dataset_name: str
    config_name: str
    fold: int
    trainer: str
    npz: bool
    num_gpus: int
    mlflow_uri: str
    output_folder: Path

    # ── Derived paths ──────────────────────────────────────────────────────────

    @property
    def state_file(self) -> Path:
        """Path to the file that persists the MLflow run ID between restarts."""
        return self.output_folder / _STATE_FILENAME

    @property
    def cmd(self) -> list[str]:
        """The exact nnUNetv2_train command to run for this configuration."""
        parts = [
            "nnUNetv2_train",
            str(self.dataset_id),
            self.config_name,
            str(self.fold),
            "-tr", self.trainer,
        ]
        if self.num_gpus > 1:
            parts += ["-num_gpus", str(self.num_gpus)]
        if self.npz:
            parts.append("--npz")
        return parts

    # ── MLflow helpers ─────────────────────────────────────────────────────────

    def log_to_mlflow(self) -> None:
        """Log run parameters and tags to the currently active MLflow run."""
        import mlflow
        mlflow.log_params({
            "dataset_id":   self.dataset_id,
            "dataset_name": self.dataset_name,
            "config":       self.config_name,
            "trainer":      self.trainer,
            "fold":         self.fold,
            "num_gpus":     self.num_gpus,
            "npz":          self.npz,
            "num_epochs":   NNUNET_NUM_EPOCHS,
        })
        mlflow.set_tags({
            "nnunet_version": "v2",
            "experiment":     self.experiment_name,
        })

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_args(
        cls,
        args,           # argparse.Namespace
        project_root: Path,
    ) -> "RunConfig":
        """Build a RunConfig from parsed CLI arguments and environment variables."""
        mlflow_uri = (
            getattr(args, "mlflow_uri", None)
            or os.environ.get("MLFLOW_TRACKING_URI")
            or str(project_root / "experiments" / "mlruns")
        )
        nnunet_results = os.environ.get(
            "nnUNet_results",
            str(project_root / "experiments" / "nnunet" / "nnUNet_results"),
        )
        # Replicate nnUNet's own folder naming convention exactly.
        trainer_dir = f"{args.trainer}__nnUNetPlans__{args.config}"
        output_folder = (
            Path(nnunet_results)
            / args.dataset_name
            / trainer_dir
            / f"fold_{args.fold}"
        )
        return cls(
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            dataset_id=args.dataset,
            dataset_name=args.dataset_name,
            config_name=args.config,
            fold=args.fold,
            trainer=args.trainer,
            npz=args.npz,
            num_gpus=args.num_gpus,
            mlflow_uri=mlflow_uri,
            output_folder=output_folder,
        )
