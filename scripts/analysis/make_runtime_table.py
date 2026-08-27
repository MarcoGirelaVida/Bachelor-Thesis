"""
make_runtime_table.py
=====================
Per-fold training cost of every configuration of the Results chapter, read from
the ``epoch_duration_s`` metric that the MLflow mixin logs once per epoch.

Two numbers are produced per arm:

* ``ep_s``  -- mean duration of one training epoch, which is the hardware- and
  configuration-dependent quantity actually measured;
* ``h``     -- hours per fold at the configuration's *nominal* epoch budget,
  i.e. ``ep_s x budget / 3600``.

The normalisation matters: several early runs stopped short of their budget
(the DS001--DS003 field-of-view arms ran 225, 200 and 116 epochs), so raw
wall-clock would make the cheapest-looking arm the one that simply ran least.
Where the ``num_epochs`` param is missing the budget is recovered from the
trainer class name, which encodes it.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/make_runtime_table.py
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def epoch_budget(run_name, declared):
    """Nominal number of epochs of a run, from the param or the run name.

    The ``num_epochs`` param was only added to the MLflow schema partway through
    the study, so for the early runs the budget has to come from the trainer,
    which is the first ``__``-separated field of the run name and encodes it
    (``nnUNetTrainer1e3_250e``, ``nnUNetTrainer_250epochs``).
    """
    if declared and str(declared) not in ("nan", "None"):
        return int(float(declared))
    trainer = (run_name or "").split("__")[0]
    m = re.search(r"(\d+)e(?:poch)?s?(?:_|$)", trainer)      # ..._250e, _250epochs
    if m:
        return int(m.group(1))
    return 1000                                              # nn-unet's default


def load(mlruns: Path) -> pd.DataFrame:
    rows = []
    for meta in mlruns.glob("*/*/meta.yaml"):
        d = meta.parent
        if "lifecycle_stage: deleted" in meta.read_text():
            continue

        def f(kind, name):
            p = d / kind / name
            return p.read_text().strip() if p.exists() else None

        name = f("tags", "mlflow.runName")
        ed = d / "metrics" / "epoch_duration_s"
        if not name or not ed.exists():
            continue
        # keep one value per step, so a requeued run counts each epoch once
        per_step = {}
        for line in ed.read_text().strip().split("\n"):
            if not line.strip():
                continue
            _, v, st = line.split()
            per_step[int(st)] = float(v)
        vals = np.array(list(per_step.values()))
        trainer = f("params", "trainer_class")
        budget = epoch_budget(name, f("params", "num_epochs"))
        rows.append(dict(
            name=name, trainer=trainer, plans=f("params", "plans"),
            gpu=f("params", "gpu"), fold=f("params", "fold"),
            ds=(re.search(r"Dataset(\d\d\d)", f("params", "dataset") or "") or
                [None, None])[1] if f("params", "dataset") else None,
            patch=f("params", "patch_size"),
            epochs_run=len(vals), budget=budget,
            mean_epoch_s=float(vals.mean()),
            measured_h=float(vals.sum()) / 3600,
            nominal_h=float(vals.mean()) * budget / 3600 if budget else np.nan,
        ))
    return pd.DataFrame(rows)


def arm_runtime(D, pattern, folds=range(4), ds=None):
    """Mean per-fold nominal hours and mean epoch time over the folds present."""
    sub = D[D.name.isin([pattern % f for f in folds])] if "%d" in pattern \
        else D[D.name == pattern]
    if ds is not None:
        sub = sub[sub.ds == ds]
    if sub.empty:
        return None
    return dict(k=len(sub), h=float(sub.nominal_h.mean()),
                ep_s=float(sub.mean_epoch_s.mean()),
                h_lo=float(sub.nominal_h.min()), h_hi=float(sub.nominal_h.max()),
                gpus=sorted({str(g) for g in sub.gpu if g}),
                short=int((sub.epochs_run < sub.budget).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlruns", default=str(PROJECT_ROOT / "experiments" / "mlruns"))
    a = ap.parse_args()
    D = load(Path(a.mlruns))

    from scripts.analysis.make_results_figures import (  # noqa: E402
        MED, ISO, ISO6, MEDM, SCRM, MEDL_SCR, DA5, DA5O, DA5S, WUMED,
        WUMEDDA5, WUISO, ISODA5, ISODA5WU, W3MED, W3ISO, TOPK, FTV)

    FOV = "nnUNetTrainer1e3_250e_DA5Segord0__nnUNetResEncUNetLPlans__3d_fullres__fold%d"
    B = "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres%s__fold%%d"
    ARMS = [
        ("Plain U-Net, median, 1000 ep.", "nnUNetTrainer__testPlainConv__3d_fullres__fold%d", None),
        ("Plain U-Net, iso, 1000 ep.", "nnUNetTrainer__testPlainConvISO__3d_fullres__fold%d", None),
        ("Plain U-Net (24 GB re-plan), median", B % "", None),
        ("Plain U-Net (24 GB re-plan), iso", B % "_iso", None),
        ("ResEnc-L median, 250 ep. (scratch, DS001)", B % "_resenc", None),
        ("ResEnc-L iso, 250 ep. (scratch, DS001)", B % "_resenc_iso", None),
        ("DS001 no crop", FOV, "001"),
        ("DS002 crop -500 HU", FOV, "002"),
        ("DS003 label crop", FOV, "003"),
        ("ResEnc-L median, from scratch (DS004)", MEDL_SCR, None),
        ("ResEnc-M median, from scratch (DS004)", SCRM, None),
        ("ResEnc-L median, default (selected)", MED, None),
        ("ResEnc-L iso 7-stage, default", ISO, None),
        ("ResEnc-L iso 6-stage, default", ISO6, None),
        ("ResEnc-M median, default", MEDM, None),
        ("ResEnc-L median + DA5", DA5, None),
        ("ResEnc-L median + DA5ord0", DA5O, None),
        ("ResEnc-L median + DA5Segord0", DA5S, None),
        ("ResEnc-L median + warm-up", WUMED, None),
        ("ResEnc-L median + DA5 + warm-up", WUMEDDA5, None),
        ("ResEnc-L median + tumour x3", W3MED, None),
        ("ResEnc-L iso + warm-up", WUISO, None),
        ("ResEnc-L iso + DA5", ISODA5, None),
        ("ResEnc-L iso + DA5 + warm-up", ISODA5WU, None),
        ("  + tumour x3", W3ISO, None),
        ("  + Dice + Top-K 10", TOPK, None),
        ("  + Focal Tversky", FTV, None),
    ]
    print(f"{'arm':44s} {'k':>2s} {'ep_s':>6s} {'h/fold':>7s} {'range':>14s} {'short':>5s}  gpus")
    tot = 0.0
    for lab, pat, ds in ARMS:
        r = arm_runtime(D, pat, ds=ds)
        if not r:
            print(f"{lab:44s}  -- no timing")
            continue
        tot += r["h"] * r["k"]
        g = ",".join(x.replace("NVIDIA ", "").replace("GeForce ", "") for x in r["gpus"]) or "?"
        print(f"{lab:44s} {r['k']:2d} {r['ep_s']:6.0f} {r['h']:7.1f} "
              f"{r['h_lo']:6.1f}-{r['h_hi']:6.1f} {r['short']:5d}  {g}")
    print(f"\nnominal hours over the arms listed: {tot:.0f}")
    print(f"measured hours over all {len(D)} timed runs: {D.measured_h.sum():.0f}")


if __name__ == "__main__":
    main()
