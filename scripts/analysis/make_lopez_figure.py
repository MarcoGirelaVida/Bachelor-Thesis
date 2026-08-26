"""
make_lopez_figure.py
====================
Composes the qualitative 3-D reconstructions of the best and worst test cases of
\\textcite{lopezAnalisisAvanzadoImagenes} into a single figure, for the
side-by-side comparison in the Analysis chapter.

The images are the ones embedded in that work's own PDF (its Figures 7.15 and
7.19, rendered in 3D Slicer); they are reproduced, not recomputed. Its colour key
is different from ours: green = pancreas, purple = tumour, blue = veins,
dark red = arteries.

Usage
-----
  bin/pixi run python scripts/analysis/make_lopez_figure.py \\
      --pdf "$HOME/Documents/López - Analysis section.pdf"
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGDIR = PROJECT_ROOT / "thesis-latex/latex/figure/Chapter4"
# (page, index-of-first-image) of Figures 7.15 (best case) and 7.19 (worst case).
# On each page pdfimages emits the left panel first: (a) Predicción, (b) Ground Truth.
PAGES = {"Best case": 25, "Worst case": 28}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 11,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def trim(im, margin=6):
    a = np.asarray(im.convert("RGB")).min(axis=2)
    ys, xs = np.where(a < 248)
    if not len(ys):
        return im
    return im.crop((max(int(xs.min()) - margin, 0), max(int(ys.min()) - margin, 0),
                    min(int(xs.max()) + margin, im.width),
                    min(int(ys.max()) + margin, im.height)))


def extract(pdf, page, tmp):
    subprocess.run(["pdfimages", "-png", "-f", str(page), "-l", str(page),
                    str(pdf), str(tmp / f"p{page}")], check=True)
    # keep the RGB panels, drop the 1-bit soft masks pdfimages writes alongside
    # (they have the same dimensions, so only the mode distinguishes them)
    imgs = sorted(tmp.glob(f"p{page}-*.png"), key=lambda p: p.name)
    return [im for im in imgs if Image.open(im).mode in ("RGB", "RGBA", "P")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.4))
        for r, (label, page) in enumerate(PAGES.items()):
            panels = extract(Path(a.pdf), page, tmp)
            if len(panels) < 2:
                raise SystemExit(f"expected 2 panels on page {page}, got {len(panels)}")
            for c, (f, name) in enumerate(zip(panels[:2], ("Prediction", "Ground truth"))):
                ax = axes[r, c]
                ax.imshow(trim(Image.open(f)))
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(name, fontsize=11.5)
            axes[r, 0].set_ylabel(label, fontsize=12, labelpad=10)
        fig.tight_layout()
        fig.savefig(FIGDIR / "fig_lopez_qualitative.png")
        plt.close(fig)
    print("wrote fig_lopez_qualitative.png")


if __name__ == "__main__":
    main()
