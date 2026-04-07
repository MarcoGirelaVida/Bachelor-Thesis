import os
import argparse
import shutil
import json

from src.data.split_manager import create_train_test_split, create_kfold_split
from src.data.preprocessing import process_patient_3d
from src.utils.config import load_config, PROJECT_ROOT

def clear_directory(directory):
    if os.path.exists(directory):
        print(f"🧹 Cleaning {directory}...")
        shutil.rmtree(directory)
    os.makedirs(directory, exist_ok=True)
    print(f"✅ {directory} is clean.")

def generate_split(config_path="configs/data/preprocess_3d.yaml"):
    config = load_config(config_path)
    RAW_DATA_DIR = config["data"]["raw_dir"]
    SHUFFLE = config["data"].get("shuffle", True)
    
    images_dir = os.path.join(RAW_DATA_DIR, "imagesTr")
    labels_dir = os.path.join(RAW_DATA_DIR, "labelsTr")

    # We will just generate both default splits
    sample_ids = [
        f.split(".")[0] for f in os.listdir(images_dir)
        if f.endswith(".nii.gz") and not f.startswith(".")
    ]
    
    print("🔄 Creating data splits...")
    create_train_test_split(
        sample_dirs=sample_ids,
        test_size=0.1,
        val_size=0.2, # 20% of the train+val set
        random_state=42,
        shuffle=SHUFFLE,
        filename="train_val_split.json"
    )
    
    if len(sample_ids) >= 2:
        create_kfold_split(
            sample_dirs=sample_ids,
            n_splits=min(5, len(sample_ids)),
            random_state=42,
            shuffle=SHUFFLE,
            filename="kfold_cv.json"
        )
    else:
        print("⚠️ Not enough samples for K-fold split. Skipping...")
    print("✅ Data splits created.")

def preprocess_data(config_path="configs/data/preprocess_3d.yaml"):
    config = load_config(config_path)
    
    RAW_DATA_DIR = config["data"]["raw_dir"]
    PROCESSED_DATA_DIR = config["data"]["processed_dir"]
    TARGET_SPACING = config["data"].get("target_spacing", None)
    if TARGET_SPACING is not None:
        TARGET_SPACING = tuple(TARGET_SPACING)
    TARGET_ORIENTATION = tuple(config["data"]["target_orientation"])
    H_MAX = config["data"]["roi"].get("h_max", 512)
    W_MAX = config["data"]["roi"].get("w_max", 512)
    H_MIN = config["data"]["roi"].get("h_min", 0)
    W_MIN = config["data"]["roi"].get("w_min", 0)
    SUBVOLUME_SIZE = config["data"]["subvolume_size"]
    SUBVOLUME_STRIDE = config["data"]["subvolume_stride"]

    images_dir = os.path.join(RAW_DATA_DIR, "imagesTr")
    labels_dir = os.path.join(RAW_DATA_DIR, "labelsTr")

    sample_ids = [
        f.split(".")[0] for f in os.listdir(images_dir)
        if f.endswith(".nii.gz") and not f.startswith(".")
    ]

    clear_directory(PROCESSED_DATA_DIR)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    metadata = {}
    
    print(f"🔄 Preprocessing 3D data... {len(sample_ids)} patients found.")
    for i, patient_id in enumerate(sample_ids):
        image_path = os.path.join(images_dir, f"{patient_id}.nii.gz")
        label_path = os.path.join(labels_dir, f"{patient_id}.nii.gz")

        # Process 3D data
        num_subvolumes, patient_metadata = process_patient_3d(
            image_path=image_path,
            label_path=label_path,
            patient_id=patient_id,
            output_dir=PROCESSED_DATA_DIR,
            target_spacing=TARGET_SPACING,
            subvolume_size=SUBVOLUME_SIZE,
            subvolume_stride=SUBVOLUME_STRIDE,
            target_orientation=TARGET_ORIENTATION,
            h_min=H_MIN,
            h_max=H_MAX,
            w_min=W_MIN,
            w_max=W_MAX
        )
        
        # Update metadata
        metadata.update(patient_metadata)
        print(f"✅ ({i+1}/{len(sample_ids)}) {patient_id}: {num_subvolumes} sub-volumes saved.")

    # Save metadata
    metadata_path = os.path.join(PROCESSED_DATA_DIR, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"✅ Preprocessing completed\n")

def main():
    parser = argparse.ArgumentParser(description="Data preprocessing script.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["split", "preprocess", "all"],
        default="all",
        help="Mode of operation."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data/preprocess_3d.yaml",
        help="Path to the configuration file."
    )

    args = parser.parse_args()

    if args.mode in ["split", "all"]:
        generate_split(args.config)
        
    if args.mode in ["preprocess", "all"]:
        preprocess_data(args.config)

if __name__ == "__main__":
    main()
