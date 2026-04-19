import os
import json
from pathlib import Path

def prepare_eval_folder():
    project_root = Path("/mnt/homeGPU/mgirela/TFG")
    split_file = project_root / "data/metadata/splits/train_test_split.json"
    raw_labels_dir = project_root / "data/raw/labelsTr"
    eval_labels_dir = project_root / "experiments/nnunet/test_labels"
    
    # Create eval labels dir
    eval_labels_dir.mkdir(parents=True, exist_ok=True)
    
    with open(split_file, 'r') as f:
        splits = json.load(f)
    
    test_cases = splits['test']
    
    print(f"Symlinking {len(test_cases)} test labels for evaluation...")
    
    for case in test_cases:
        # Match the filename format (rtumXXX.nii.gz)
        # Note: some IDs might be rtum1 vs rtum001, let's be careful.
        # But prediction names were rtum001.nii.gz
        
        # Determine the source filename
        # Most likely names in labelsTr are rtum001.nii.gz etc? 
        # Let's check a few.
        
        src_name = f"{case}.nii.gz"
        # If the split has 'rtum1' but file is 'rtum001.nii.gz', we need to pad.
        if case.startswith("rtum") and not case.startswith("rtum0"):
            # Try to see if it needs padding
            num_part = case.replace("rtum", "")
            if len(num_part) == 1:
                src_name = f"rtum00{num_part}.nii.gz"
            elif len(num_part) == 2:
                src_name = f"rtum0{num_part}.nii.gz"
        
        src_path = raw_labels_dir / src_name
        dst_path = eval_labels_dir / src_name
        
        if not src_path.exists():
            # Try original name just in case
            src_path = raw_labels_dir / f"{case}.nii.gz"
            dst_path = eval_labels_dir / f"{case}.nii.gz"
            
        if src_path.exists():
            if dst_path.exists():
                os.remove(dst_path)
            os.symlink(src_path, dst_path)
        else:
            print(f"Warning: could not find label for {case} at {src_path}")

if __name__ == "__main__":
    prepare_eval_folder()
