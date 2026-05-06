import argparse
import json
import os
from pathlib import Path
import mlflow

def upload_metrics(pred_dir, fold_dir, ckpt_name):
    # Remove .pth and checkpoint_ prefix for cleaner metric names (e.g., checkpoint_best.pth -> best)
    prefix = ckpt_name.replace('checkpoint_', '').replace('.pth', '')
    
    run_id_file = Path(fold_dir) / ".mlflow_run_id"
    if not run_id_file.exists():
        print(f"Error: .mlflow_run_id not found in {fold_dir}. Cannot log to MLflow.")
        return

    run_id = run_id_file.read_text().strip()
    print(f"Found MLflow run ID: {run_id}")

    mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file://" + str(Path(__file__).resolve().parent.parent / "experiments/mlruns"))
    mlflow.set_tracking_uri(mlflow_tracking_uri)

    # We need to set the experiment to the correct one (though with run_id, MLflow might find it)
    dataset_name = Path(fold_dir).parent.parent.name
    mlflow.set_experiment(dataset_name)

    with mlflow.start_run(run_id=run_id):
        print(f"Resumed MLflow run: {run_id}")
        
        # Upload summary.json
        summary_file = Path(pred_dir) / "summary.json"
        if summary_file.exists():
            with open(summary_file) as f:
                data = json.load(f)
            
            metrics = {}
            # Aggregate Foreground Mean
            if "foreground_mean" in data:
                m = data["foreground_mean"]
                if "Dice" in m and not isinstance(m["Dice"], str) and str(m["Dice"]) != "nan":
                    metrics[f"test_{prefix}_dice_FG_mean"] = m["Dice"]
                if "HD95" in m and not isinstance(m["HD95"], str) and str(m["HD95"]) != "nan":
                    metrics[f"test_{prefix}_hd95_FG_mean"] = m["HD95"]

            # Per-Label Mean
            if "mean" in data:
                for label, vals in data["mean"].items():
                    if "Dice" in vals and not isinstance(vals["Dice"], str) and str(vals["Dice"]) != "nan":
                        metrics[f"test_{prefix}_dice_{label}"] = vals["Dice"]
                    if "HD95" in vals and not isinstance(vals["HD95"], str) and str(vals["HD95"]) != "nan":
                        metrics[f"test_{prefix}_hd95_{label}"] = vals["HD95"]
            
            if metrics:
                mlflow.log_metrics(metrics)
                print(f"Logged summary.json metrics: {metrics}")
            
            mlflow.log_artifact(str(summary_file))
        else:
            print(f"Warning: summary.json not found in {pred_dir}")

        # Upload custom metrics
        custom_metrics_file = Path(pred_dir) / "custom_metrics_tumor.json"
        if custom_metrics_file.exists():
            with open(custom_metrics_file) as f:
                data = json.load(f)
            
            metrics = {}
            if "foreground_mean" in data:
                fm = data["foreground_mean"]
                if "mean_dice" in fm: metrics[f"test_{prefix}_custom_dice_FG_mean"] = fm["mean_dice"]
                if "mean_nsd5" in fm: metrics[f"test_{prefix}_nsd5_FG_mean"] = fm["mean_nsd5"]
                if "mean_masd" in fm: metrics[f"test_{prefix}_masd_FG_mean"] = fm["mean_masd"]
                if "mean_hd95" in fm: metrics[f"test_{prefix}_custom_hd95_FG_mean"] = fm["mean_hd95"]
                if "volume_rmse" in fm: metrics[f"test_{prefix}_volrmse_FG_mean"] = fm["volume_rmse"]

            if "per_class" in data:
                for label_str, class_res in data["per_class"].items():
                    if "mean_dice" in class_res: metrics[f"test_{prefix}_custom_dice_{label_str}"] = class_res["mean_dice"]
                    if "mean_nsd5" in class_res: metrics[f"test_{prefix}_nsd5_{label_str}"] = class_res["mean_nsd5"]
                    if "mean_masd" in class_res: metrics[f"test_{prefix}_masd_{label_str}"] = class_res["mean_masd"]
                    if "mean_hd95" in class_res: metrics[f"test_{prefix}_custom_hd95_{label_str}"] = class_res["mean_hd95"]
                    if "volume_rmse" in class_res: metrics[f"test_{prefix}_volrmse_{label_str}"] = class_res["volume_rmse"]
                
            if metrics:
                mlflow.log_metrics(metrics)
                print(f"Logged custom metrics: {metrics}")
            
            mlflow.log_artifact(str(custom_metrics_file))
        else:
            print(f"Warning: custom_metrics_tumor.json not found in {pred_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True, help="Directory containing prediction JSON files")
    parser.add_argument("--fold_dir", required=True, help="Directory containing the training fold (.mlflow_run_id)")
    parser.add_argument("--ckpt_name", required=True, help="Name of the checkpoint being evaluated")
    args = parser.parse_args()
    
    upload_metrics(args.pred_dir, args.fold_dir, args.ckpt_name)
