"""
scripts/register_trainers.py
=============================
Register custom nnUNet trainers by symlinking trainers/variants/ into the
nnunetv2 package tree.

nnUNet v2 discovers trainer classes by recursively scanning
``nnunetv2/training/nnUNetTrainer/`` for Python files. This script creates a
symlink at ``nnunetv2/training/nnUNetTrainer/extensions/`` that points to our
``trainers/variants/`` directory, making all classes in that package
discoverable by the standard ``nnUNetv2_train -tr <ClassName>`` flag.

This script is idempotent (safe to re-run) and is called automatically at
the top of every SLURM training script.

Usage
-----
    python scripts/register_trainers.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VARIANTS_DIR = PROJECT_ROOT / "trainers" / "variants"


def main() -> None:
    # 1. Find the nnunetv2 package location inside the active Python environment
    try:
        nnunet_path_str = subprocess.check_output(
            [sys.executable, "-c", "import nnunetv2; print(nnunetv2.__path__[0])"],
            stderr=subprocess.STDOUT,
        ).decode().strip()
        nnunet_path = Path(nnunet_path_str)
    except subprocess.CalledProcessError as e:
        print(f"ERROR: nnunetv2 not importable in this environment.\n{e.output.decode()}")
        sys.exit(1)

    # 2. Target: nnunetv2/training/nnUNetTrainer/extensions/ → trainers/variants/
    target = nnunet_path / "training" / "nnUNetTrainer" / "extensions"

    if not VARIANTS_DIR.exists():
        print(f"ERROR: trainers/variants/ not found at {VARIANTS_DIR}")
        sys.exit(1)

    # 3. Remove stale symlink/directory if present, then create fresh symlink
    if target.is_symlink() or target.exists():
        if target.is_symlink():
            target.unlink()
        else:
            # Unexpected real directory — don't silently delete it
            print(f"ERROR: {target} exists and is not a symlink. Remove it manually.")
            sys.exit(1)

    target.symlink_to(VARIANTS_DIR.resolve())
    print(f"✓ Registered: {target} → {VARIANTS_DIR.resolve()}")
    print("  Custom trainers are now discoverable by nnUNetv2_train -tr <ClassName>")


if __name__ == "__main__":
    main()
