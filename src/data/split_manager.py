import os
import json
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold

from src.utils.config import PROJECT_ROOT

_SPLITS_DIR = PROJECT_ROOT / "data" / "metadata" / "splits"

def get_patient_metadata(metadata):
    """
    Groups subvolumes and slices by patient.
    """
    patients: list[str] = list(set([v["patient_id"] for v in metadata.values()]))
    patient_metadata = {patient_id: [] for patient_id in patients}
    for subvolume, subvolume_metadata in metadata.items():
        patient_metadata[subvolume_metadata["patient_id"]].append({
            subvolume: subvolume_metadata
        })
    return patients, patient_metadata

def create_kfold_split(sample_dirs, n_splits=5, random_state=42, shuffle=True, filename="kfold_cv.json"):
    """
    Creates K folds for cross-validation by grouping data by patient.
    """
    patient_ids = [os.path.basename(pid) for pid in sample_dirs]
    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    folds = {}

    for i, (train_index, val_index) in enumerate(kf.split(patient_ids)):
        train_patients = [patient_ids[idx] for idx in train_index]
        val_patients = [patient_ids[idx] for idx in val_index]
        
        folds[f"fold_{i}"] = {
            "train": train_patients,
            "val": val_patients
        }

    _SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_SPLITS_DIR / filename, "w") as f:
        json.dump(folds, f, indent=4)
        
    print(f"K-fold split randomly by patient ({n_splits} folds). Folds saved to data/splits/{filename}")
    return folds

def create_train_test_split(sample_dirs, test_size=0.1, val_size=0.2, random_state=42, shuffle=True, filename="train_val_test_split.json"):
    """
    Splits exactly the data into train, val and test sets grouping by patient.
    """
    patient_ids = [os.path.basename(pid) for pid in sample_dirs]
    # Train + Validation and Test
    train_val_patients, test_patients = train_test_split(
        patient_ids, test_size=test_size, random_state=random_state, shuffle=shuffle
    )
    # Target value for Train split inside Train + Validation
    target_val = val_size / (1 - test_size)
    # Train and Validation
    train_patients, val_patients = train_test_split(
        train_val_patients, test_size=target_val, random_state=random_state, shuffle=shuffle
    )

    splits = {
        "train": train_patients,
        "val": val_patients,
        "test": test_patients
    }

    _SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_SPLITS_DIR / filename, "w") as f:
        json.dump(splits, f, indent=4)
        
    print(f"Train/Val/Test split randomly by patient. Splits saved to data/metadata/splits/{filename}")
    return splits

class SplitManager:
    """
    Manage cross-validation folds.
    """
    def __init__(self, split_file, root_dir="data"):
        self.split_file = split_file
        self.splits = self._load_splits(root_dir)
        self.patients = {}

    def _load_splits(self, root_dir):
        """Load the folds generated previously."""
        # If the path is absolute or exists directly, use it
        if os.path.isabs(self.split_file) or os.path.exists(self.split_file):
            path = self.split_file
        else:
            # Check standard locations
            path_options = [
                os.path.join(root_dir, "metadata", "splits", self.split_file),
                os.path.join(root_dir, "metadata", self.split_file)
            ]
            path = next((p for p in path_options if os.path.exists(p)), path_options[0])
            
        with open(path, "r") as f:
            return json.load(f)

    def load_split_patients(self, processed_dir, split_type: str = "train", fold_idx: int = None):
        """
        Load patients for a specific split type ("train" or "val"). 
        If folds are available, specify `fold_idx` or `split_type`
        """
        with open(os.path.join(processed_dir, "metadata.json"), "r") as f:
            metadata = json.load(f)

        if "train" in self.splits and "val" in self.splits:
            print(f"Loaded normal split: {split_type}")
            split_patients = self.splits[split_type]

        elif any(key.startswith("fold_") for key in self.splits.keys()):
            if fold_idx is None:
                raise ValueError("Must specify 'fold_idx' when using folds.")
            print(f"Loaded fold {fold_idx} split: {split_type}")
            fold_key = f"fold_{fold_idx}"
            if fold_key not in self.splits:
                raise ValueError(f"Fold '{fold_key}' not found in split file.")
            split_patients = self.splits[fold_key][split_type]
            
        else:
            raise ValueError("Split format not recognized.")

        # Ensure correct type list for checking `in` efficiently
        split_patients_set = set(split_patients)

        result = {
            f: m for f, m in metadata.items() if m["patient_id"] in split_patients_set
        }

        self.patients[split_type] = result

    def get_split_files(self, split_type):
        """Retrieve the images and masks paths for the current fold."""
        if split_type not in self.patients:
            raise ValueError(f"Split type '{split_type}' not loaded. Load it first.")
        
        selected_metadata = self.patients[split_type]

        images = list(selected_metadata.keys())
        masks = [v["mask_filename"] for v in selected_metadata.values()]
        
        return images, masks
