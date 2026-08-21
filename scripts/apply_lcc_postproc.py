"""
apply_lcc_postproc.py
=====================
Apply nnU-Net's largest-connected-component keep to a folder of segmentation
predictions, in place (default) or to a separate output folder.

This ships the validated ds004 postprocessing: keeping only the largest TUMOR
(label 2) component removes false-positive islands — +0.006 tumor Dice and a ~30%
HD95 reduction on the held-out test set, tumor-only with no collateral damage to
the other organs (see MLflow experiment `Dataset004_PostprocCC_Ablation` and the
grid sweep in scripts/postproc_grid_ablation.py, which ruled out the region/merge
variants). The operation is nnU-Net's own function, not a re-implementation.

Each label in --labels gets its own independent keep-largest pass (chained), so
`--labels 2` keeps the largest tumor blob; `--labels 1,2` would keep the largest
pancreas AND the largest tumor blob separately. The op is idempotent, and only the
.nii.gz label maps are modified — any .npz softmax outputs are left untouched, so
the pre-postproc argmax is always recoverable.

Usage:
    export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
    bin/pixi run python scripts/apply_lcc_postproc.py -i <pred_dir> [--labels 2] [-o <out_dir>]
"""
import argparse
from pathlib import Path

from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from nnunetv2.postprocessing.remove_connected_components import (
    remove_all_but_largest_component_from_segmentation as _lcc,
    load_postprocess_save,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", required=True, help="Folder of .nii.gz predictions.")
    ap.add_argument("-o", default=None,
                    help="Output folder (default: in place, overwriting -i).")
    ap.add_argument("--labels", default="2",
                    help="Comma-separated labels to keep-largest, each independently "
                         "(default: 2 = tumor). Empty or 'none' is a no-op.")
    args = ap.parse_args()

    if not args.labels or args.labels.lower() == "none":
        print("[postproc] labels empty/none -> no-op.")
        return

    labels = [int(x) for x in args.labels.split(",")]
    in_dir = Path(args.i)
    out_dir = Path(args.o) if args.o else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rw = SimpleITKIO()
    # one keep-largest op per label, chained in order (each independent)
    pp_fns = [_lcc] * len(labels)
    pp_kwargs = [{"labels_or_regions": lbl} for lbl in labels]

    files = sorted(in_dir.glob("*.nii.gz"))
    for f in files:
        # load_postprocess_save reads the whole file into memory before writing,
        # so in-place (out_dir == in_dir) is safe; SimpleITK props preserve geometry.
        load_postprocess_save(str(f), str(out_dir / f.name), rw, pp_fns, pp_kwargs)

    where = "in place" if out_dir == in_dir else str(out_dir)
    print(f"[postproc] keep-largest for labels {labels} applied to "
          f"{len(files)} cases -> {where}")


if __name__ == "__main__":
    main()
