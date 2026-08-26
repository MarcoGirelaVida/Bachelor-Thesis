"""
make_qualitative_figures.py
===========================
Qualitative figures of the Results & Analysis chapter: a 2D slice comparison and
a 3D surface rendering of the selected model's prediction against the ground
truth, for one representative good case and one representative hard case.

Reads the raw DS004 test images/labels and the predictions of the selected
four-fold median-spacing ensemble, which must have been pulled from the cluster:

  rsync -avz serverUGR:/mnt/homeGPU/mgirela/TFG/experiments/nnunet/predictions/\
ENSEMBLE/runner_median4/test/ experiments/nnunet/predictions/ENSEMBLE/runner_median4/test/

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/make_qualitative_figures.py
"""
import argparse
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from skimage import measure  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "experiments/nnunet/nnUNet_raw/Dataset004_PancreasMultilabelCropped2"
PRED = PROJECT_ROOT / "experiments/nnunet/predictions/ENSEMBLE/runner_median4/test"
FIGDIR = PROJECT_ROOT / "thesis-latex/latex/figure/Chapter4"

# label -> (name, colour); the tumour is the only warm colour on purpose
LABELS = {1: ("Pancreas", "#2E8B57"), 2: ("Tumour", "#C0392B"),
          3: ("Veins", "#2E5AAC"), 4: ("Arteries", "#C86625")}
WINDOW = (-150, 250)   # abdominal window: level 50, width 400

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 10,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def load(case):
    img = nib.load(RAW / "imagesTs" / f"{case}_0000.nii.gz")
    gt = nib.load(RAW / "labelsTs" / f"{case}_0000.nii.gz")
    pr = nib.load(PRED / f"{case}.nii.gz")
    return (img.get_fdata().astype(np.float32), gt.get_fdata().astype(np.uint8),
            pr.get_fdata().astype(np.uint8), np.array(img.header.get_zooms(), float))


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def best_slice(gt):
    """Axial slice carrying the most tumour; falls back to the most pancreas."""
    tum = (gt == 2).sum(axis=(0, 1))
    return int(np.argmax(tum)) if tum.max() else int(np.argmax((gt == 1).sum(axis=(0, 1))))


def bbox2d(mask, pad):
    ys, xs = np.where(mask)
    return (max(xs.min() - pad, 0), min(xs.max() + pad, mask.shape[1] - 1),
            max(ys.min() - pad, 0), min(ys.max() + pad, mask.shape[0] - 1))


def show_ct(ax, sl):
    ax.imshow(np.clip(sl, *WINDOW), cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1],
              origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])


def fill(ax, seg, alpha=.38, only=None):
    """Flat semi-transparent overlay of the labels. The labels are disjoint, so
    the colours never blend into each other."""
    from matplotlib.colors import to_rgb
    rgba = np.zeros(seg.shape + (4,), float)
    for lab, (_, col) in LABELS.items():
        if only is not None and lab not in only:
            continue
        m = seg == lab
        if not m.any():
            continue
        rgba[m, :3] = to_rgb(col)
        rgba[m, 3] = alpha if lab != 2 else min(alpha + .22, 1.0)
    ax.imshow(rgba, origin="lower", interpolation="nearest")


def contours(ax, seg, lw=1.1, ls="-", only=None):
    for lab, (_, col) in LABELS.items():
        if only is not None and lab not in only:
            continue
        m = (seg == lab).astype(float)
        if m.sum() == 0:
            continue
        for c in measure.find_contours(m, 0.5):
            ax.plot(c[:, 1], c[:, 0], color=col, lw=lw, ls=ls)


# ════════════════════════════════════════════════════════════════════════════════
def slice_and_zoom(gt, pr, focus):
    """Pick the axial slice to show and the structures the zoom should frame.

    focus='tumour'  -> the slice carrying the most tumour, zoom on the lesion.
    focus='island'  -> the slice carrying the most detached prediction, zoom on it
                       together with whatever else is annotated there.
    """
    if focus == "island":
        islands = np.zeros_like(pr, bool)
        for lab in (1, 3, 4):
            islands |= split_components(pr == lab)[1]
        if islands.any():
            k = int(np.argmax(islands.sum(axis=(0, 1))))
            isl = islands[:, :, k].T
            return k, isl | (gt[:, :, k] == 2).T | (pr[:, :, k] == 2).T, isl
    k = best_slice(gt)
    ref = (gt[:, :, k] == 2).T | (pr[:, :, k] == 2).T
    return k, (ref if ref.any() else (gt[:, :, k] == 1).T), None


def band(I, seg_a, seg_b, ratio=2.35, pad=6):
    """Full body width, cropped vertically to a band centred on the labels.

    Stacked full-width panels only fit on a page if they are wide and short, and
    the anterior fat and posterior muscle carry nothing this chapter is about.
    """
    body = I > -400
    ys, xs = np.where(body)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, I.shape[1] - 1)
    lab = (seg_a > 0) | (seg_b > 0)
    ly = np.where(lab.any(axis=1))[0]
    cy = (ly.min() + ly.max()) / 2 if len(ly) else (ys.min() + ys.max()) / 2
    half = (x1 - x0) / ratio / 2
    y0, y1 = cy - half, cy + half
    if y0 < ys.min() - pad:
        y0, y1 = ys.min() - pad, ys.min() - pad + 2 * half
    if y1 > ys.max() + pad:
        y1, y0 = ys.max() + pad, ys.max() + pad - 2 * half
    return x0, x1, y0, y1


def fig_slices(case, tag, out, focus="tumour"):
    """Ground truth, prediction and a lesion zoom, stacked full width."""
    img, gt, pr, _ = load(case)
    k, ref, island = slice_and_zoom(gt, pr, focus)
    I, G, P = img[:, :, k].T, gt[:, :, k].T, pr[:, :, k].T
    x0, x1, y0, y1 = band(I, G, P)

    fig, axes = plt.subplots(3, 1, figsize=(11.0, 3 * 11.0 / 2.35 + 0.6))
    for ax, (seg, name) in zip(axes[:2], ((G, "Ground truth"), (P, "Prediction"))):
        show_ct(ax, I); fill(ax, seg); contours(ax, seg, lw=1.1)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_title(name, fontsize=12)

    ax = axes[2]
    show_ct(ax, I)
    fill(ax, P, alpha=.32)                       # what the model predicted
    contours(ax, P, lw=1.5, ls="--")
    contours(ax, G, lw=2.2, ls="-")              # what the radiologist drew
    ys, xs = np.where(ref)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 45
    hx, hy = half * 2.35, half          # same aspect as the two panels above
    H, W = I.shape
    cx = min(max(cx, hx), W - hx) if 2 * hx <= W else W / 2
    cy = min(max(cy, hy), H - hy) if 2 * hy <= H else H / 2
    ax.set_xlim(cx - hx, cx + hx); ax.set_ylim(cy - hy, cy + hy)
    ax.set_title("Zoom \u2014 ground truth solid, prediction dashed and filled", fontsize=12)

    if island is not None and island.any():
        iy, ix = np.where(island)
        px, py = ix.mean(), iy.mean()
        for a, dx in ((axes[1], 1), (ax, 1)):
            a.annotate("detached fragment", xy=(px, py), xytext=(px + 55 * dx, py + 45),
                       fontsize=10.5, color="white", ha="left", va="bottom",
                       bbox=dict(fc="black", alpha=.6, ec="none", boxstyle="round,pad=0.25"),
                       arrowprops=dict(arrowstyle="->", color="white", lw=1.4))

    d = dice((gt == 2), (pr == 2))
    fig.suptitle(f"{tag} \u2014 {case}   (tumour Dice {d:.3f}, axial slice {k})",
                 fontsize=13, x=.012, ha="left", y=.997)
    handles = [Patch(fc=c, ec=c, alpha=.5, label=n) for n, c in LABELS.values()]
    handles += [Line2D([], [], color="#333333", lw=2.2, ls="-", label="ground truth"),
                Line2D([], [], color="#333333", lw=1.5, ls="--", label="prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=10.5,
               frameon=False, bbox_to_anchor=(0.5, -0.002))
    fig.subplots_adjust(left=.008, right=.992, top=.955, bottom=.035, hspace=.11)
    fig.savefig(FIGDIR / out)
    plt.close(fig)
    print(f"wrote {out}  (slice {k})")


def surface(ax, mask, spacing, colour, alpha, step=1):
    m = mask[::step, ::step, ::step]
    if m.sum() < 12:
        return
    try:
        v, f, _, _ = measure.marching_cubes(m.astype(float), 0.5,
                                            spacing=tuple(np.array(spacing) * step))
    except (RuntimeError, ValueError):
        return
    mesh = Poly3DCollection(v[f], alpha=alpha, linewidths=0)
    mesh.set_facecolor(colour)
    ax.add_collection3d(mesh)


def split_components(mask, frac=.25):
    """Split a mask into its body and its small detached fragments.

    A fragment counts as an island only if it is smaller than `frac` of the
    largest component, so that a vessel tree genuinely cut into several pieces by
    the field of view (Section 5.2.11) is not mistaken for one. Islands are what
    the distance metrics punish and the overlap metrics barely notice
    (Section 5.3.3), so the figures draw them opaque.
    """
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask, np.zeros_like(mask)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    big = counts.max()
    small_ids = np.where((counts > 0) & (counts < frac * big))[0]
    islands = np.isin(lab, small_ids)
    return mask & ~islands, islands


def fg_bbox(*segs, pad=6):
    """Bounding box of everything annotated or predicted, so the render is not
    dominated by empty abdomen."""
    m = np.zeros_like(segs[0], bool)
    for s in segs:
        m |= s > 0
    idx = [np.where(m.any(axis=tuple(a for a in range(3) if a != k)))[0] for k in range(3)]
    return tuple(slice(max(i[0] - pad, 0), min(i[-1] + pad + 1, m.shape[k]))
                 for k, i in enumerate(idx))


def _panel_3d(seg, sp, elev, azim, px=1100):
    """Render one surface view to an RGB array, cropped to its content."""
    ext = np.array(seg.shape) * sp
    fig = plt.figure(figsize=(px / 200, px / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    for lab in (1, 3, 4):
        m = seg == lab
        main, rest = split_components(m)
        surface(ax, main, sp, LABELS[lab][1], .16)   # the structure itself, faint
        surface(ax, rest, sp, LABELS[lab][1], 1.0)   # detached fragments, opaque
    surface(ax, seg == 2, sp, LABELS[2][1], 1.0)     # the tumour
    # Equal-range limits keep the proportions correct.
    # (set_box_aspect(ext) silently blanks every 3-D axes after the first.)
    centre, half = ext / 2, ext.max() / 2 * 1.02
    for axis, c in zip("xyz", centre):
        getattr(ax, f"set_{axis}lim")(c - half, c + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    # orthographic: the default perspective projection puts the camera inside
    # these meshes and the near-plane division fills the panel
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    ys, xs = np.where(a.min(axis=2) < 250)
    if len(ys):
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return a


def fig_3d(cases, out, elev=22, azim=-78):
    """One row per case: ground-truth surfaces against predicted surfaces.

    Each view is rendered on its own and cropped to its content before being
    composed, so no panel is mostly empty space.
    """
    n = len(cases)
    fig, axes = plt.subplots(n, 2, figsize=(10.4, 3.9 * n))
    axes = np.atleast_2d(axes)
    for r, (case, tag, _stem, _focus) in enumerate(cases):
        _, gt, pr, sp = load(case)
        box = fg_bbox(gt, pr)
        gt, pr = gt[box], pr[box]
        for c, (seg, name) in enumerate(((gt, "Ground truth"), (pr, "Prediction"))):
            ax = axes[r, c]
            ax.imshow(_panel_3d(seg, sp, elev, azim))
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            vol = (seg == 2).sum() * np.prod(sp) / 1000.0
            ax.set_title(f"{name} \u2014 tumour {vol:.2f} ml", fontsize=11.5)
        axes[r, 0].set_ylabel(f"{tag}\n{case}", fontsize=11.5, labelpad=10)
    handles = [Line2D([], [], marker="s", ls="", ms=10, color=c, label=nm)
               for nm, c in LABELS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGDIR / out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", default="rtum096")
    ap.add_argument("--typical", default="rtum105")
    ap.add_argument("--worst", default="rtum095")
    ap.add_argument("--boundary", default="rtum115")
    a = ap.parse_args()

    CASES = [(a.best, "Representative success", "best", "tumour"),
             (a.typical, "Typical case", "typical", "tumour"),
             (a.worst, "Volumetric failure", "worst", "tumour"),
             (a.boundary, "Boundary failure", "boundary", "island")]
    for case, _, _, _ in CASES:
        _, gt, pr, sp = load(case)
        print(f"{case}: voxel {tuple(np.round(sp, 3))}  " +
              "  ".join(f"{LABELS[l][0]} {dice(gt == l, pr == l):.3f}" for l in LABELS) +
              f"  | tumour gt {(gt == 2).sum() * np.prod(sp) / 1000:.2f} ml"
              f"  pred {(pr == 2).sum() * np.prod(sp) / 1000:.2f} ml")
    for case, tag, stem, focus in CASES:
        fig_slices(case, tag, f"fig_qualitative_{stem}.png", focus=focus)
    fig_3d(CASES[:2], "fig_qualitative_3d_good.png")
    fig_3d(CASES[2:], "fig_qualitative_3d_bad.png")


if __name__ == "__main__":
    main()
