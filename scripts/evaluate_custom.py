import sys
import os
import glob
from pathlib import Path
import json
import numpy as np
import nibabel as nib
import surface_distance as sd

def compute_metrics(gt_dir, pred_dir, output_json):
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.nii.gz")))
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.nii.gz")))
    
    # Challenge metrics typically focus on tumor (class 2)
    TUMOR_LABEL = 2
    
    results = []
    
    for gt_path in gt_files:
        filename = os.path.basename(gt_path)
        pred_path = os.path.join(pred_dir, filename)
        
        if not os.path.exists(pred_path):
            print(f"Warning: Prediction not found for {filename}")
            continue
            
        # Load Nifti
        gt_nii = nib.load(gt_path)
        pred_nii = nib.load(pred_path)
        
        spacing = gt_nii.header.get_zooms()[:3]
        voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]
        
        gt_data = gt_nii.get_fdata()
        pred_data = pred_nii.get_fdata()
        
        mask_gt = (gt_data == TUMOR_LABEL)
        mask_pred = (pred_data == TUMOR_LABEL)
        
        # 1. Volumetric Metrics
        vol_gt = np.sum(mask_gt) * voxel_vol_mm3
        vol_pred = np.sum(mask_pred) * voxel_vol_mm3
        
        intersection = np.sum(mask_gt & mask_pred)
        sum_masks = np.sum(mask_gt) + np.sum(mask_pred)
        dice = (2.0 * intersection) / sum_masks if sum_masks > 0 else 1.0
        
        # If both masks are empty, skip surface distances
        if np.sum(mask_gt) == 0 and np.sum(mask_pred) == 0:
            masd = 0.0
            hd95 = 0.0
            nsd = 1.0
        elif np.sum(mask_gt) == 0 or np.sum(mask_pred) == 0:
            masd = float('nan')
            hd95 = float('nan')
            nsd = 0.0
        else:
            # 2. Surface Distance Metrics
            # Compute surface distances
            surf_dist = sd.compute_surface_distances(mask_gt, mask_pred, spacing_mm=spacing)
            
            # Mean Average Surface Distance (MASD)
            avg_dist = sd.compute_average_surface_distance(surf_dist)
            masd = (avg_dist[0] + avg_dist[1]) / 2.0
            
            # 95th Percentile Hausdorff Distance (HD95)
            hd95 = sd.compute_robust_hausdorff(surf_dist, 95.0)
            
            # 5mm Surface Dice (Normalized Surface Dice)
            nsd = sd.compute_surface_dice_at_tolerance(surf_dist, 5.0)
            
        results.append({
            "case": filename,
            "dice_tumor": dice,
            "masd_tumor": masd,
            "hd95_tumor": hd95,
            "nsd_5mm_tumor": nsd,
            "vol_gt_mm3": float(vol_gt),
            "vol_pred_mm3": float(vol_pred)
        })
        
    # Aggregate results
    valid_masd = [r["masd_tumor"] for r in results if not np.isnan(r["masd_tumor"])]
    valid_hd95 = [r["hd95_tumor"] for r in results if not np.isnan(r["hd95_tumor"])]
    
    # Calculate Volume RMSE
    # RMSE = sqrt(mean((vol_pred - vol_gt)^2))
    vols_gt = np.array([r["vol_gt_mm3"] for r in results])
    vols_pred = np.array([r["vol_pred_mm3"] for r in results])
    vol_rmse = np.sqrt(np.mean((vols_pred - vols_gt)**2))
    
    summary = {
        "mean_dice_tumor": np.mean([r["dice_tumor"] for r in results]),
        "mean_masd_tumor": np.mean(valid_masd) if valid_masd else float('nan'),
        "mean_hd95_tumor": np.mean(valid_hd95) if valid_hd95 else float('nan'),
        "mean_nsd_5mm_tumor": np.mean([r["nsd_5mm_tumor"] for r in results]),
        "tumor_volume_rmse_mm3": float(vol_rmse),
        "cases": results
    }
    
    with open(output_json, 'w') as f:
        json.dump(summary, f, indent=4)
        
    print("\n  =======================================================")
    print("  Challenge Metrics (Tumor - Class 2):")
    print("  =======================================================")
    print(f"  Dice Tumor               : {summary['mean_dice_tumor']:.4f}")
    print(f"  5mm Surface Dice (NSD)   : {summary['mean_nsd_5mm_tumor']:.4f}")
    print(f"  MASD                     : {summary['mean_masd_tumor']:.4f} mm")
    print(f"  HD95                     : {summary['mean_hd95_tumor']:.4f} mm")
    print(f"  Volume RMSE              : {summary['tumor_volume_rmse_mm3']:.2f} mm^3")
    print("  =======================================================\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    compute_metrics(args.gt_dir, args.pred_dir, args.output)
