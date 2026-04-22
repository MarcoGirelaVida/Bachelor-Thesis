"""
scripts/nnunet_register_trainers.py
====================================
Helper script to "register" custom nnU-Net trainers.

nnU-Net v2 strictly searches for trainer classes within its own package tree:
`nnunetv2.training.nnUNetTrainer.*`

This script creates a symlink from our project's `src/nnunet_extensions/` 
into the `nnunetv2` installation directory inside the local pixi environment.
This makes our custom trainers (like nnUNetTrainerDiceFocal) discoverable
by the standard `nnUNetv2_train` command without modifying nnU-Net's source.

Usage
-----
    python scripts/nnunet_register_trainers.py
"""

import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    # 1. Identify the nnunet environment's python
    # We assume the standard project layout with .pixi/envs/nnunet
    nnunet_python = PROJECT_ROOT / ".pixi" / "envs" / "nnunet" / "bin" / "python"
    
    if not nnunet_python.exists():
        print(f"ERROR: nnunet environment not found at {nnunet_python}")
        print("Run 'pixi install -e nnunet' first.")
        sys.exit(1)

    # 2. Get the physical path of the nnunetv2 package
    try:
        nnunet_path_str = subprocess.check_output(
            [str(nnunet_python), "-c", "import nnunetv2; print(nnunetv2.__path__[0])"],
            stderr=subprocess.STDOUT
        ).decode().strip()
        nnunet_path = Path(nnunet_path_str)
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Could not find nnunetv2 in the environment: {e.output.decode()}")
        sys.exit(1)

    # 3. Define the target directory inside nnunetv2
    trainer_dir = nnunet_path / "training" / "nnUNetTrainer"
    ext_dir = trainer_dir / "extensions"
    
    print(f"Registering custom trainers...")
    print(f"  Target: {ext_dir}")
    
    try:
        ext_dir.mkdir(parents=True, exist_ok=True)
        (ext_dir / "__init__.py").touch()
        
        # 4. Symlink all .py files from src/nnunet_extensions
        src_dir = PROJECT_ROOT / "src" / "nnunet_extensions"
        if not src_dir.exists():
            print(f"ERROR: Source directory {src_dir} not found.")
            sys.exit(1)
            
        for py_file in src_dir.glob("*.py"):
            # Skip __init__.py as we handle it specifically for the target
            if py_file.name == "__init__.py":
                continue
                
            target = ext_dir / py_file.name
            
            # Remove existing symlink or file if it exists
            if target.is_symlink() or target.exists():
                target.unlink()
                
            # Create absolute symlink
            target.symlink_to(py_file.resolve())
            print(f"  [Linked] {py_file.name}")
            
        print("\n✓ Trainers registered successfully.")
        print("You can now use '-tr nnUNetTrainerDiceFocal' with nnUNetv2_train.")
        
    except PermissionError:
        print(f"ERROR: Permission denied when writing to {ext_dir}")
        print("Ensure you have write access to the pixi environment.")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
