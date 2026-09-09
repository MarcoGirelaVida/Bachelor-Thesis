# Defense slides

Beamer + metropolis deck for the TFG defense.

## Build

```bash
cd thesis-latex/slides
make            # main.pdf    -- the deck, notes embedded for pdfpc
make deck       # deck.pdf    -- identical slides, notes compiled away
make notes      # notes.pdf   (fallback: slide left, notes right)
make handout    # handout.pdf (fallback: notes only, printable)
make watch      # rebuild main.pdf on every save
make clean
```

Present with **`pdfpc -d 20 main.pdf`** -- see *Speaker notes* below.

metropolis needs **xelatex** (Fira via fontspec); the Makefile handles that.

Figures are **not** duplicated: `\graphicspath` in `main.tex` points at
`../latex/figure/Chapter{1..4}/`, so everything stays in sync with the thesis.
Slide-only images live in `slides/figure/`.

## Structure

One file per "act" of the narrative, in `sections/`. Cut or reorder whole acts
there to hit the time limit.

| File | Act | Frames |
|---|---|---|
| `01-problem.tex`      | PDAC, CT as the only diagnostic route, two definitions, the treatment pipeline, the bottleneck | 5 |
| `02-proposal.tex`     | The two prongs, the dataset, the starting point      | 2 |
| `03-approach.tex`     | The dilemma, the competitions figure, nnU-Net as a configurator, is it still true | 4 |
| `04-segmentation.tex` | Search space (map) → cropping → ensembles → metrics → what moved → what didn't → results → success → failure | 9 |
| `05-uncertainty.tex`  | Motivation → four regimes with softmaxes → perturbations → pipeline → signals → heatmap → payoff | 7 |
| `06-closing.tex`      | Objectives (incl. the OB1 shortfall), contributions, thanks | 3 |
| `99-backup.tex`       | **After `\appendix`** — for the questions turn       | 23 |

**Main deck: 30 frames + title + 6 section pages = 37 pages.** Backup adds 26
more (63 total). `appendixnumberbeamer` keeps the backup out of the frame
counter and the progress bar.

Timing: ~37 pages for 20 min — tight. Section pages cost ~3 s each. If you run long,
the first things to cut are the cropping example and the qualitative slide in
act 4 — both are already duplicated in backup.

## Design decisions baked in (don't undo by accident)

- **Act 4 is not one slide per experiment.** It is: the space → two worked
  examples of an intervention (cropping, ensembling) → how we measure → the
  four things that moved it → the things that didn't → results. Per-experiment
  detail lives in `99-backup.tex`.
- **The Dice ceiling slide comes before any Dice number.** Classical CS
  professors read 0.640 as "64 %, bad classifier". The 0.699 inter-radiologist
  figure converts the headline from mediocre to at-ceiling. Keep that ordering.
- **The OB1 shortfall is on the slide**, in the thesis's own words. A tribunal
  member will check the stated objective against the result.
- **No bibliography.** Citations are hard-coded as text ("López, 2025",
  "Isensee et al."). The thesis `references.bib` is auto-exported from Zotero,
  so a slides `.bib` would be a maintenance trap.
- 10 pt base font + tightened margins: this deck is dense and 11 pt overflowed
  nearly every frame. Raise it back if you cut content.

## Where-am-I indicator

The **thin progress bar under each frame title** (`progressbar=frametitle`),
showing overall position in the deck.

There is deliberately **no section breadcrumb**. Six section names will not fit
inside the dark frame-title bar without crowding the title, and a row above it
costs vertical space this deck cannot spare. `main.tex` keeps a comment saying
exactly how to bring it back (`section in head/foot` colours plus a `headline`
template using `\insertsectionnavigationhorizontal`), and the
`\section[short]{long}` short titles are still in place for it.

## Speaker notes -- how this works

Every frame carries a `\note{...}` saying what to *say*, not what is on the
slide. There are two ways to get them in front of you; the first is much better.

### 1. pdfpc (recommended, and what you installed)

`main.pdf` already contains the notes, as invisible PDF annotations -- the
`pdfpc` LaTeX package converts every `\note{}` into one. Nothing leaks onto the
projector. Just:

```bash
pdfpc main.pdf
```

pdfpc renders them as **real text** (Markdown-aware, selectable, resizable) in
its notes pane -- not as a shrunken image of a page. You do not need
`notes.pdf` at all for this.

Useful keys while presenting:

| key | does |
|---|---|
| `+` / `-` | **grow / shrink the notes font** (this is the fix for "notes look tiny") |
| `C` | open the GUI customiser -- **drag the pane borders** to make notes bigger and the next-slide thumbnail smaller |
| `A` | maximise / restore the current-slide pane |
| `t` | toggle the toolbox |
| `Tab` | overview grid |
| `b` / `f` | blank / freeze the projector |
| `Ctrl+n` | edit a note live (saved to a `.pdfpc` sidecar) |

Pass a talk length so the timer is useful: `pdfpc -d 20 main.pdf`.
Persist anything you like in `~/.config/pdfpc/pdfpcrc` (same syntax as
`/etc/pdfpcrc`); the `C` customiser writes there for you.

### Will the notes show on the projector?

No, in anything you would actually present from. They are `/Text` annotations
flagged Hidden (`/F 6`); poppler (Evince, Zathura, Okular, pdfpc itself) and
mupdf both honour that and draw nothing -- verified by rendering pages through
both. What you are seeing is a **browser-style preview** (PDF.js, Chrome, the
editor's PDF pane), which draws a sticky-note icon for every annotation
regardless of the flag.

If you ever have to project from a machine or viewer you do not control, use
`make deck` and present `deck.pdf`: identical slides, `\note{}` compiled away,
**zero annotations in the file**. Verified: `main.pdf` carries 30 text
annotations, `deck.pdf` carries 0.

### 2. Fallback, if pdfpc is not available

```bash
make notes      # notes.pdf   -- double-width: slide left, notes right
make handout    # handout.pdf -- notes only, printable script
```

`notes.pdf` pages are literally twice as wide. Project `main.pdf` in one window
and keep `notes.pdf` open in another. **Never open `notes.pdf` on the
projector.**

Mechanically: `notes.tex` and `handout.tex` set `\NOTESMODE` and then
`\input{main.tex}`; `main.tex` loads `pdfpc` only in mode 0 and the beamer
note options otherwise. One source, three artifacts.

Two gotchas already fixed, in case you write more notes:

- A bare `%` inside a `\note{}` comments out the rest of the line and breaks
  the build. Write "percent".
- pdfpc notes are Markdown, so LaTeX inside them prints literally. Use `*x*`,
  not `\emph{x}`.
- On a beamer notes page, text following a
  `\resizebox{...}{\begin{tikzpicture}...}` renders **invisible**. Every such
  block ends with `\end{tikzpicture}}\normalcolor`; keep that.

## Figures lifted from the thesis as TikZ source

Three thesis figures are TikZ/pgfplots, not PNGs, so they are copied as source
rather than through `\graphicspath`. If you edit them in the thesis, re-copy:

| Slide | Thesis source | Label |
|---|---|---|
| "Ensembling: what we did…" (act 4) | `Methodology.tex:609` | `fig:ensembles` |
| "How to estimate it…" (act 5) | `Methodology.tex:937` | `fig:uq_pipeline` |
| "Why a router looked tempting" (backup) | `Methodology.tex:689` | `fig:anisotropy_hist` |

The four-regime diagram in act 5 is also copied from `fig:uq_regimes`
(`Methodology.tex:819`). These need `DarkBlue`, `mybrown` and `mygreen`, which
`main.tex` redefines from the thesis `settings.tex`, plus `pgfplots` for the
histogram.

Note: a parameterised TikZ `.style` (one using `#1`, like `chip/.style` in the
ensembles figure) must be declared **outside** the frame — beamer mangles `#`
inside a frame body. `04-segmentation.tex` hoists it into a `\tikzset` above
the frame.

## Figures drawn from scratch for the deck

These have no thesis counterpart; they live only here.

- **"Two models, one voxel"** (act 5) — the four voxel regimes with the softmax
  of two independently trained models under each card, plus the ground-truth
  swatch on the two cards where truth is the point. Macros `\rsmA`, `\rsmB`,
  `\gtruth` at the top of `05-uncertainty.tex`; the bar heights are literal
  probabilities, edit them freely. This frame replaces the two separate
  softmax-histogram and four-regime slides.
- **"Where the K predictions come from"** (act 5) — geometric mirroring and the
  sliding-window overlap. Macros `\ctslice`, `\ctpred`, `\ovchip`.
- **"Experiments Done - The Search Space"** (act 4) — everything that was
  varied, in green, grouped per branch by a dashed box rather than by crossing
  links. What was *not* varied lives on its own backup frame, **"What was held
  fixed"**, colour-coded grey (our protocol) vs blue (nnU-Net's own choice).
- **"The routing rule that was tested"** (backup).
- `figure/crop_steps.png` — the five-step cropping pipeline on a real slice.
  Generated by `scratchpad/make_crop_steps.py`, which mirrors
  `scripts/dataset-cropping/dataset002-004_crop.py` exactly (threshold > 0 HU →
  3-D largest connected component → fill holes → bounding box → crop) on case
  `rtum017`. Note the **fill-holes** step: it is in the real pipeline and is
  what protects bowel gas and lungs.

Slide-only images in `figure/`: `hospital_san_cecilio.jpg` (from the
`Proyecto-VC` branch), `lopez_thesis_cover.png` (from
`~/Drive/Main-obsidian/Zotero/`), `lopez_best.png` / `lopez_worst.png` (halves
of the thesis' `fig_lopez_qualitative.png`), and `uq_heatmap_rtum101.png`
(pulled from the HPC at
`experiments/nnunet/uncertainty_ensemble/_analysis/slice_gallery/entropy_median/`).

## Numbers to keep honest

The cropping frame quotes the **single-factor** contrast (DS001 no crop 0.514 →
DS002 −500 HU 0.540, `tab:fov` in `Results.tex`). The selected dataset DS004
(0 HU) reaches 0.587 in that table, but its row carries a `†`: it also includes
the linear warm-up at k=4, so that delta is confounded and must not be quoted as
the gain from cropping. What DS004 *does* buy cleanly is volume: 26.3 → 12.0
MVox, and 167 h → 35 h.

The softmax-histogram illustration *is* implemented, as an inline TikZ macro
(`\softmax` at the top of `05-uncertainty.tex`) — edit the probabilities there.
