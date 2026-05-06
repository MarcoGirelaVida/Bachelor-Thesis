#!/usr/bin/env python3
"""
Create stratified 4-fold cross-validation splits based on tumor metadata.
Stratification is done by: tumor type, phase, and difficulty level.
The test set is excluded from the CV (it's already separated).
"""

import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedKFold


def load_metadata(metadata_path):
    """Load metadata from JSON file."""
    with open(metadata_path) as f:
        return json.load(f)


def load_existing_split(split_path):
    """Load existing train/val/test split to exclude test set."""
    with open(split_path) as f:
        return json.load(f)


def create_stratification_labels(case_ids, metadata):
    """
    Create combined stratification labels for each case.
    Combines type, phase, and difficulty into a single label string.
    """
    labels = []
    for case_id in case_ids:
        meta = metadata[case_id]
        label = f"{meta['type']}|{meta['phase']}|{meta['difficulty']}"
        labels.append(label)
    return np.array(labels)


def create_stratified_kfolds(metadata, case_ids, n_splits=4, random_state=42):
    """
    Create stratified K-fold splits.

    Args:
        metadata: Dictionary of case metadata
        case_ids: List of case IDs to split (excludes test set)
        n_splits: Number of folds
        random_state: Random state for reproducibility

    Returns:
        Dictionary with folds 0-3, each containing train/val splits
    """
    case_ids = list(case_ids)
    stratification_labels = create_stratification_labels(case_ids, metadata)

    # Use StratifiedKFold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds = {}
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(case_ids, stratification_labels)):
        train_cases = [case_ids[i] for i in train_idx]
        val_cases = [case_ids[i] for i in val_idx]

        folds[fold_idx] = {
            "train": sorted(train_cases),
            "val": sorted(val_cases)
        }

        # Print stratification info
        train_labels = stratification_labels[train_idx]
        val_labels = stratification_labels[val_idx]
        print(f"\nFold {fold_idx}:")
        print(f"  Train samples: {len(train_cases)}")
        print(f"  Val samples: {len(val_cases)}")
        print(f"  Train label distribution: {Counter(train_labels)}")
        print(f"  Val label distribution: {Counter(val_labels)}")

    return folds


def main():
    # Paths
    repo_root = Path(__file__).parent.parent
    metadata_path = repo_root / "data" / "metadata" / "dataset-metadata.json"
    existing_split_path = repo_root / "data" / "metadata" / "splits" / "split_for_dataset_0.json"
    output_path = repo_root / "data" / "metadata" / "splits" / "kfold_cv.json"

    # Load data
    metadata = load_metadata(metadata_path)
    existing_split = load_existing_split(existing_split_path)

    # Get all training and validation samples (exclude test)
    train_val_cases = set(existing_split["training"]) | set(existing_split["validation"])
    print(f"Total training+validation samples: {len(train_val_cases)}")

    # Create stratified folds
    print("\nCreating stratified 4-fold CV...")
    folds = create_stratified_kfolds(metadata, train_val_cases, n_splits=4, random_state=42)

    # Save to file
    with open(output_path, "w") as f:
        json.dump(folds, f, indent=2)

    print(f"\nStratified 4-fold CV split saved to {output_path}")


if __name__ == "__main__":
    main()
