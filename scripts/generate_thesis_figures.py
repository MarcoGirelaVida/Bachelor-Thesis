#!/usr/bin/env python3
"""
Generate Chapter 2 thesis figures from pancreatic CT dataset.

Output figures (docs/latex/figure/Chapter2/):
  tumor_types.png       — ADC vs TNE vs Ampuloma axial comparison
  ct_phases.png         — Portal vs Arterial vs Doble phase comparison
  resectability_3d.png  — 3D render: resectable ADC vs borderline ADC

Label legend: 0=background, 1=pancreas, 2=tumor, 3=veins, 4=arteries
"""

import os
import json
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes, find_contours
from scipy.ndimage import zoom, binary_fill_holes, binary_closing

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(REPO_ROOT, "data", "raw")
META_PATH  = os.path.join(REPO_ROOT, "data", "metadata", "dataset-metadata.json")
OUT_DIR    = os.path.join(REPO_ROOT, "docs", "latex", "figure", "Chapter2")

# ── CT window (soft tissue) ────────────────────────────────────────────────────
WINDOW_CENTER = 55
WINDOW_WIDTH  = 350   # displays [-120, 230] HU — captures pancreas + vessels well

# ── Structure colours ──────────────────────────────────────────────────────────
COLORS = {
    "pancreas": "#6EC6CA",   # teal
    "tumor":    "#E74C3C",   # red
    "veins":    "#5B8FDE",   # blue
    "arteries": "#F39C12",   # orange
}

LABEL_MAP = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_case(case_id: str):
    """Return (volume_array, label_array, spacing) for a case id."""
    for split in ("Tr", "Ts"):
        img_p = os.path.join(DATA_DIR, f"images{split}", f"{case_id}.nii.gz")
        lbl_p = os.path.join(DATA_DIR, f"labels{split}", f"{case_id}.nii.gz")
        if os.path.exists(img_p):
            vol  = nib.load(img_p)
            data = vol.get_fdata()
            lbl  = nib.load(lbl_p).get_fdata() if os.path.exists(lbl_p) else None
            return data, lbl, vol.header.get_zooms()
    raise FileNotFoundError(f"Case {case_id} not found in imagesTr or imagesTs")


def apply_window(data: np.ndarray, center: int = WINDOW_CENTER, width: int = WINDOW_WIDTH) -> np.ndarray:
    lo, hi = center - width / 2, center + width / 2
    return np.clip((data - lo) / (width), 0.0, 1.0)


def best_axial_slice(label: np.ndarray, structure: int = 2) -> int:
    """Return the axial index (axis 2) with the most voxels for `structure`."""
    area = np.sum(label == structure, axis=(0, 1))
    return int(np.argmax(area))


def zoom_roi(lbl_slice: np.ndarray, pad: int = 55):
    """Return (row_slice, col_slice) that crop around the tumour + padding."""
    rows = np.any(lbl_slice == 2, axis=1)
    cols = np.any(lbl_slice == 2, axis=0)
    if not rows.any():
        return slice(None), slice(None)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    H, W = lbl_slice.shape
    half = max(pad, (r1 - r0) // 2 + pad, (c1 - c0) // 2 + pad)
    cr = (r0 + r1) // 2
    cc = (c0 + c1) // 2
    return (slice(max(0, cr - half), min(H, cr + half)),
            slice(max(0, cc - half), min(W, cc + half)))


def plot_panel(ax, vol: np.ndarray, lbl: np.ndarray, z: int,
               title: str, tumor_color: str = "#E74C3C",
               show_structures: bool = True):
    """Render a single axial panel (CT + coloured overlays + contours)."""
    ct  = apply_window(vol[:, :, z]).T        # (y, x)
    seg = lbl[:, :, z].T if lbl is not None else None

    ax.set_facecolor("black")
    ax.imshow(ct, cmap="gray", origin="upper", aspect="equal", interpolation="lanczos")

    if seg is not None and show_structures:
        overlay = np.zeros((*seg.shape, 4), dtype=np.float32)
        for val, name in LABEL_MAP.items():
            mask = (seg == val)
            if not mask.any():
                continue
            c = mcolors.to_rgba(COLORS[name] if name != "tumor" else tumor_color)
            alpha = 0.30 if name == "pancreas" else 0.50
            overlay[mask] = [*c[:3], alpha]

        ax.imshow(overlay, origin="upper", aspect="equal", interpolation="none")

        # Contours for pancreas and tumor only
        for val, name in [(1, "pancreas"), (2, "tumor")]:
            mask = (seg == val).astype(np.float32)
            if not mask.any():
                continue
            for contour in find_contours(mask, 0.5):
                color = COLORS[name] if name != "tumor" else tumor_color
                lw = 1.8 if name == "tumor" else 0.8
                ax.plot(contour[:, 1], contour[:, 0], lw=lw, color=color)

        # Crop to tumour ROI
        rs, cs = zoom_roi(seg)
        ax.set_xlim(cs.start, cs.stop)
        ax.set_ylim(rs.stop, rs.start)   # inverted y for image convention

    ax.set_title(title, fontsize=12, fontweight="bold", color="white", pad=5)
    ax.axis("off")


# ── Figure 1: Tumor type comparison ───────────────────────────────────────────

def figure_tumor_types():
    panels = [
        ("rtum001", "ADC\n(Adenocarcinoma ductal)", "#E74C3C"),
        ("rtum005", "TNE\n(Tumor neuroendocrino)", "#2ECC71"),
        ("rtum041", "Ampuloma", "#A855F7"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), facecolor="black")
    fig.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.88, bottom=0.02)

    for ax, (cid, title, color) in zip(axes, panels):
        vol, lbl, _ = load_case(cid)
        z = best_axial_slice(lbl)
        plot_panel(ax, vol, lbl, z, title, tumor_color=color)

    # Shared legend
    patches = [mpatches.Patch(color=COLORS["pancreas"], label="Páncreas"),
               mpatches.Patch(color="white",            label="Tumor (color por tipo)"),
               mpatches.Patch(color=COLORS["veins"],    label="Venas"),
               mpatches.Patch(color=COLORS["arteries"], label="Arterias")]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
               facecolor="#111", labelcolor="white", framealpha=0.8,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Comparación de tipos de tumor pancreático", color="white",
                 fontsize=14, fontweight="bold", y=0.97)

    out = os.path.join(OUT_DIR, "tumor_types.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 2: CT phase comparison ─────────────────────────────────────────────

def figure_ct_phases():
    panels = [
        ("rtum001", "Fase Portal\n(rtum001, ADC)"),
        ("rtum003", "Fase Arterial\n(rtum003, ADC)"),
        ("rtum007", "Fase Doble\n(rtum007, ADC)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), facecolor="black")
    fig.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.88, bottom=0.02)

    for ax, (cid, title) in zip(axes, panels):
        vol, lbl, _ = load_case(cid)
        z = best_axial_slice(lbl)
        plot_panel(ax, vol, lbl, z, title, tumor_color=COLORS["tumor"])

    patches = [mpatches.Patch(color=COLORS["pancreas"], label="Páncreas"),
               mpatches.Patch(color=COLORS["tumor"],    label="Tumor"),
               mpatches.Patch(color=COLORS["veins"],    label="Venas"),
               mpatches.Patch(color=COLORS["arteries"], label="Arterias")]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
               facecolor="#111", labelcolor="white", framealpha=0.8,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Comparación de fases de TC en tumor pancreático",
                 color="white", fontsize=14, fontweight="bold", y=0.97)

    out = os.path.join(OUT_DIR, "ct_phases.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Figure 3: 3D resectability model ──────────────────────────────────────────

def _smooth_mesh(mask: np.ndarray, closing_iter: int = 2):
    """Fill holes + morphological closing before marching cubes."""
    closed = binary_closing(mask, iterations=closing_iter)
    filled = binary_fill_holes(closed)
    return filled.astype(np.float32)


def render_structure_3d(ax, label_data: np.ndarray, val: int,
                        color: str, alpha: float, scale: float = 0.4):
    """Extract mesh via marching cubes and add to a 3D axis."""
    mask = (label_data == val)
    if not mask.any():
        return None

    small = zoom(mask.astype(np.float32), scale, order=1)
    smooth = _smooth_mesh(small > 0.5)
    if not smooth.any():
        return None

    try:
        verts, faces, _, _ = marching_cubes(smooth, level=0.5, step_size=1)
    except (ValueError, RuntimeError):
        return None

    mesh = Poly3DCollection(verts[faces], alpha=alpha, zsort="max")
    mesh.set_facecolor(mcolors.to_rgba(color, alpha))
    mesh.set_edgecolor("none")
    ax.add_collection3d(mesh)
    return verts


def figure_resectability_3d():
    panels = [
        ("rtum001", "ADC Resecable\n(rtum001 — Resectable)"),
        ("rtum002", "ADC Borderline\n(rtum002 — Borderline Resectable)"),
    ]

    fig = plt.figure(figsize=(14, 7), facecolor="#0d1117")

    for col, (cid, title) in enumerate(panels):
        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        ax.set_facecolor("#0d1117")

        _, lbl, spacing = load_case(cid)

        all_verts = []
        render_specs = [
            (1, COLORS["pancreas"], 0.18),  # pancreas very transparent
            (3, COLORS["veins"],    0.65),
            (4, COLORS["arteries"], 0.65),
            (2, COLORS["tumor"],    0.90),  # tumor opaque on top
        ]
        for val, color, alpha in render_specs:
            verts = render_structure_3d(ax, lbl, val, color, alpha)
            if verts is not None:
                all_verts.append(verts)

        if all_verts:
            combined = np.vstack(all_verts)
            margin = 5
            ax.set_xlim(combined[:, 0].min() - margin, combined[:, 0].max() + margin)
            ax.set_ylim(combined[:, 1].min() - margin, combined[:, 1].max() + margin)
            ax.set_zlim(combined[:, 2].min() - margin, combined[:, 2].max() + margin)

        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("X", color="#555", labelpad=1, fontsize=7)
        ax.set_ylabel("Y", color="#555", labelpad=1, fontsize=7)
        ax.set_zlabel("Z", color="#555", labelpad=1, fontsize=7)
        ax.tick_params(colors="#333", labelsize=6)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("#222")
        ax.yaxis.pane.set_edgecolor("#222")
        ax.zaxis.pane.set_edgecolor("#222")
        ax.grid(True, alpha=0.12, color="#444")
        ax.view_init(elev=25, azim=225)

    patches = [
        mpatches.Patch(color=COLORS["pancreas"], label="Páncreas"),
        mpatches.Patch(color=COLORS["tumor"],    label="Tumor"),
        mpatches.Patch(color=COLORS["veins"],    label="Venas"),
        mpatches.Patch(color=COLORS["arteries"], label="Arterias"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
               facecolor="#111", labelcolor="white", framealpha=0.85,
               bbox_to_anchor=(0.5, 0.01))

    fig.suptitle("Modelo 3D: Resecabilidad del tumor pancreático",
                 color="white", fontsize=14, fontweight="bold", y=0.97)

    out = os.path.join(OUT_DIR, "resectability_3d.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved {out}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Figure 1: Tumor type comparison…")
    figure_tumor_types()

    print("Figure 2: CT phase comparison…")
    figure_ct_phases()

    print("Figure 3: 3D resectability model…")
    figure_resectability_3d()

    print("\nDone. Files saved to:")
    print(f"  {OUT_DIR}/")


if __name__ == "__main__":
    main()
