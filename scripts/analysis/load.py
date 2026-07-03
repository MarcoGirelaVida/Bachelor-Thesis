"""
load.py — Load per-case evaluation CSVs and enrich with metadata.
"""

import json
from pathlib import Path

import pandas as pd


METRICS = ["dice", "nsd5", "masd", "hd95", "gt_volume_mm3", "pred_volume_mm3", "volume_error_mm3"]
CLASS_NAMES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}


def load_per_case_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a per_case_metrics.csv and return a DataFrame."""
    df = pd.read_csv(csv_path)
    expected = {"case_id", "subset", "class_id", "class_name", "dice", "nsd5", "masd", "hd95"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing expected columns: {missing}")
    return df


def load_multiple_runs(csv_paths: list[str | Path], run_tags: list[str]) -> pd.DataFrame:
    """Load and concatenate CSVs from multiple runs with a run_tag column."""
    frames = []
    for path, tag in zip(csv_paths, run_tags):
        df = load_per_case_csv(path)
        df["run_tag"] = tag
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def enrich_with_metadata(df: pd.DataFrame, splits_dir: str | Path) -> pd.DataFrame:
    """Join category metadata (difficulty, type, phase) onto the dataframe."""
    splits_dir = Path(splits_dir)
    category_files = {
        "difficulty": splits_dir / "split_by_difficulty.json",
        "type":       splits_dir / "split_by_type.json",
        "phase":      splits_dir / "split_by_phase.json",
    }
    for col, path in category_files.items():
        if not path.exists():
            continue
        with open(path) as f:
            split_data = json.load(f)
        # Invert: {category: [case_ids]} → {case_id: category}
        case_to_cat = {}
        for cat_name, case_ids in split_data.items():
            for cid in case_ids:
                case_to_cat[cid] = cat_name
        if col not in df.columns:
            df[col] = df["case_id"].map(case_to_cat)
    return df


def evaluation_json_to_dataframe(json_path: str | Path, subset: str = "unknown") -> pd.DataFrame:
    """
    Flatten a panther_metrics-style JSON (with per_case key) into a DataFrame.
    Useful for generating a CSV from existing JSON artifacts.
    """
    with open(json_path) as f:
        data = json.load(f)

    per_case = data.get("per_case", {})
    rows = []
    for case_id, class_metrics in per_case.items():
        for lbl_str, m in class_metrics.items():
            lbl = int(lbl_str)
            rows.append({
                "case_id":          case_id,
                "subset":           subset,
                "class_id":         lbl,
                "class_name":       CLASS_NAMES.get(lbl, f"class_{lbl}"),
                "dice":             m.get("dice"),
                "nsd5":             m.get("nsd5"),
                "masd":             m.get("masd"),
                "hd95":             m.get("hd95"),
                "gt_volume_mm3":    m.get("gt_volume"),
                "pred_volume_mm3":  m.get("pred_volume"),
                "volume_error_mm3": (m.get("pred_volume", 0) or 0) - (m.get("gt_volume", 0) or 0),
            })
    return pd.DataFrame(rows)
