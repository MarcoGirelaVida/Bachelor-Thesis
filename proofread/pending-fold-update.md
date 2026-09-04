# Unmerged: the late-August fold refresh of the Results tables

**Answer to "did I update the results and where?" — yes, you did, on the HPC, and it is
committed and pushed, but it was never merged.**

```
c712a36  results: refresh three tables with the folds that finished in late August
         Wed 2 Sep 2026 02:33 +0200
         branch: origin/worktree-thesis-fold-update   (parent = 537ba33 = origin/main tip)
```

- It is **not** on `main` and **not** on `proofread`. `git branch -a --contains c712a36`
  returns that one remote branch and nothing else.
- The local reflog for the branch shows only `fetch: storing head`, and `git worktree list`
  shows no worktree for it — it was never a local branch on this machine. It was created
  elsewhere (HPC) and pushed; this machine only fetched it.
- Touches **one file, `Results.tex`, 14 lines** — all numeric table rows plus two captions.
  Every changed line is inside a `tabular`, which my proofreading masker protects, so
  **`git apply --check` passes cleanly onto the current `proofread` tip.**

## Why it matters now: the chapter contradicts itself without it

`git blame` puts lines 409–413 in `548eb76` (30 Aug), two days *before* the refresh — and
that prose was already written against four-fold numbers:

> `Results.tex:410` — "DA5 itself is a wash ($-0.004$ **on four folds**, $p=0.81$…)"
> `Results.tex:398` (tab:aug) — still `DA5 & 2 & … & $+0.001$ & 0.386`

So the prose was never "updated later" — it was written ahead of the table it sits under.
**Merging c712a36 fixes that sentence rather than stranding it**, and it is the strongest
argument for merging.

## Read this before touching any number

The refresh is **fold-matched per block**: each block is restated over the folds *its own
comparators* share. One arm therefore has several values that are all correct:

| arm | table | k | Dice |
|---|---|---|---|
| ResEnc-L median, default | `tab:spacing` (b) | 2 | `0.613` |
| ResEnc-L median, default | `tab:aug` (a) after refresh | 4 | `0.620` |

**A global `0.613`→`0.620` sweep would corrupt the untouched blocks.** Every site below has
to be re-stated from the block it actually describes.

## Prose that will need re-stating *after* the merge

The commit message says "Prose left untouched as requested; several sentences now disagree
with their tables and are listed in the handover" — that handover is not in the repo (it was
a scratchpad of session `01FACDWkYVVTAkHrREdo8uYH`). Reconstructed by diffing the numbers:

| line | current prose | refreshed table |
|---|---|---|
| 409–410 | "$-0.004$ on four folds, $p=0.81$" | **already correct** — the table is what is stale |
| 412–413 | "nearest-neighbour … costs $-0.032$ ($p=0.026$), with the intermediate `DA5Segord0` in between at $-0.020$" | $-0.022$ ($p=0.045$) and $-0.023$ — **the ordering inverts**, `DA5Segord0` is now the worse of the two, so "in between" no longer holds |
| 474 | "$+0.081$ and $+0.073$" | $+0.026$ and $+0.073$ |
| 481–483 | "On the isotropic plan the opposite holds (the median gains **as much as** the mean)" | median $+0.082$ vs mean $+0.026$ — the median now gains roughly **three times** the mean |
| 554–556 | "the mean falls by $0.016$ while the median rises by $0.013$ ($0.676\to0.689$…)" | $-0.019$ and $+0.011$ ($0.674\to0.685$) |
| 555 | "…**the best median of any configuration in this chapter**" | cross-table claim — check against `tab:master`, not the sampling block. $0.685$ ties the no-mirroring row, and `tab:master:1002` already lists ResEnc-L iso 6-stage at $0.699$, so this may need softening whether or not you merge |
| 558 | "(MASD $3.29\to7.65$\,mm)" | $3.34\to15.08$\,mm — same direction, twice the magnitude |
| 565 | "loses $-0.016$ on the held-out cases" | $-0.019$ |

**Not affected, despite matching on a grep:** `Results.tex:297` ("the median plan reaches
MASD $3.29$\,mm against $28.40$…"). That $3.29$ is read off `tab:spacing` (b) — a $k=2$
table the commit does not touch — and $28.40$ appears nowhere in the refresh. Leave it.

Block (b) of `tab:aug` and blocks (a), (b), (d) of `tab:warmup` are likewise untouched, so
"$+0.065$ Dice" at 423 and the "$-0.067$ / $-0.011$" median-plan bullet at 471–473 stand.

## Suggested order

1. `git merge origin/worktree-thesis-fold-update` (or cherry-pick `c712a36`) — clean.
2. Re-state the seven prose sites above, each from its own block.
3. Rebuild; the tracked `main.pdf` is stale either way.
