"""
log_cv_summary.py
=================
MLflow has no built-in "average my metrics across folds" view, so this script
materialises that aggregation as first-class runs.

For every group of single-fold runs in an experiment that share
(trainer, plans, config), it creates/updates one summary run holding the
cross-fold MEAN of every `test_*` / `trainval_*` metric under the SAME metric
name as the fold runs (so the MLflow compare table lines them up column-by-column
with the per-fold and ENSEMBLE runs), plus a `<metric>_std` companion.

Runs are tagged `model_kind=cv_summary` and `fold=cv<N>`, so in the MLflow UI you
can filter with e.g.

    tags.model_kind = 'cv_summary'
    tags.model_kind != 'single_fold' and metrics.test_dice_tumor > 0.6

Fold runs whose fold set is incomplete are still summarised — `cv_folds` records
exactly which folds went in, and `cv_n_folds` how many, so a 2-fold mean is never
mistaken for a 4-fold one.

Usage
-----
  python scripts/log_cv_summary.py                       # all groups, ds004
  python scripts/log_cv_summary.py --experiment Dataset001_PancreasMultilabel
  python scripts/log_cv_summary.py --min_folds 2 --dry_run
"""

import argparse
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MLFLOW_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT / 'experiments' / 'mlruns'}")

# Only outcome metrics are averaged; per-epoch training curves are meaningless
# to average across folds (different lengths, different best epochs).
AGGREGATE_PREFIXES = ("test_", "trainval_")
# n_cases is a count, not a score: average it but never add a std column.
NO_STD = ("_n_cases",)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="Dataset004_PancreasMultilabelCropped2")
    p.add_argument("--min_folds", type=int, default=2,
                   help="Only summarise groups with at least this many folds.")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(args.experiment)
    if exp is None:
        raise SystemExit(f"[ERROR] experiment not found: {args.experiment}")

    runs = client.search_runs([exp.experiment_id], max_results=5000)

    # ── Group the single-fold runs by recipe ──────────────────────────────────
    groups: dict[tuple, list] = defaultdict(list)
    for r in runs:
        t = r.data.tags
        fold = t.get("fold")
        # skip ensembles, previous summaries and anything without a numeric fold
        if t.get("model_kind") in ("ensemble", "cv_summary"):
            continue
        if fold is None or not str(fold).isdigit():
            continue
        if not any(k.startswith(AGGREGATE_PREFIXES) for k in r.data.metrics):
            continue  # not evaluated yet
        key = (t.get("trainer", "?"), t.get("plans", "?"), t.get("config", "3d_fullres"))
        groups[key].append((int(fold), r))

    for (trainer, plans, config), members in sorted(groups.items()):
        # A fold can appear twice (e.g. a re-run); keep the most recent per fold.
        by_fold: dict[int, object] = {}
        for fold, r in sorted(members, key=lambda x: x[1].info.start_time):
            by_fold[fold] = r
        folds = sorted(by_fold)
        if len(folds) < args.min_folds:
            continue

        # ── Average every outcome metric present in ALL folds ─────────────────
        common = set.intersection(*[
            {k for k in by_fold[f].data.metrics if k.startswith(AGGREGATE_PREFIXES)}
            for f in folds])
        summary: dict[str, float] = {}
        for k in sorted(common):
            vals = [by_fold[f].data.metrics[k] for f in folds]
            summary[k] = st.mean(vals)
            if not k.endswith(NO_STD) and len(vals) > 1:
                summary[f"{k}_std"] = st.stdev(vals)

        run_name = f"CV{len(folds)}_{trainer}__{plans}__{config}"
        fold_str = ",".join(str(f) for f in folds)
        print(f"\n{run_name}\n  folds={fold_str}  metrics={len(summary)}")
        for probe in ("test_dice_tumor", "trainval_dice_tumor"):
            if probe in summary:
                sd = summary.get(f"{probe}_std", 0.0)
                print(f"  {probe} = {summary[probe]:.4f} ± {sd:.4f}")
        if args.dry_run:
            continue

        existing = client.search_runs(
            [exp.experiment_id],
            filter_string=f"tags.mlflow.runName = '{run_name}'", max_results=1)
        run_id = existing[0].info.run_id if existing else None

        params = {"trainer": trainer, "plans": plans, "config": config,
                  "fold": f"cv{len(folds)}", "dataset": args.experiment,
                  "cv_folds": fold_str, "cv_n_folds": len(folds)}
        tags = dict(params, model_kind="cv_summary")

        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_id=run_id, run_name=run_name):
            mlflow.log_params(params)
            mlflow.set_tags(tags)
            mlflow.log_metrics(summary)
        print(f"  → MLflow run {'updated' if run_id else 'created'}")

    # ── Label the plain fold runs so the UI can filter them out ───────────────
    if not args.dry_run:
        n = 0
        for _, members in groups.items():
            for _, r in members:
                if "model_kind" not in r.data.tags:
                    client.set_tag(r.info.run_id, "model_kind", "single_fold")
                    n += 1
        print(f"\nTagged {n} fold runs with model_kind=single_fold.")


if __name__ == "__main__":
    main()
