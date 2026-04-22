"""
trainers/
=========
Marco's research contributions: custom nnUNet trainers and associated losses.

This package is installed into the project's pixi environment as an editable
dependency, making all trainer classes discoverable by nnUNetv2's trainer
lookup system (via the register_trainers.py symlink registration script).

Structure
---------
trainers/
├── losses/           Compound loss functions (Focal, etc.)
└── variants/         Custom nnUNetTrainer subclasses

Adding a new trainer
--------------------
1. Create a new file in trainers/variants/ (e.g., specialist_tumor.py).
2. Define a class that inherits from nnUNetTrainer or an existing variant.
3. Run scripts/register_trainers.py to symlink it into the nnunetv2 tree.
4. Use it via: nnUNetv2_train <dataset> <config> <fold> -tr <YourTrainerClass>
"""
