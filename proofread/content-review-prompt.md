# Prompt: content review of the thesis

Paste everything below the line into a fresh agent, together with the tribunal's
grading template as an attachment or a pasted block.

---

You are reviewing a bachelor's thesis (TFG) for **content**, not for language. Its prose has
already been through three proofreading passes; spelling, grammar and idiom are done. **Do not
report writing-quality issues.** Your job is the argument: what it claims, and whether the
thesis earns those claims.

## The document

`/home/marco/Repos/TFG/thesis-latex/latex`, branch `proofread`. Root is `main.tex`; the eight
chapters are in `include/Chapters/`, and only files reachable from `main.tex` count.

| chapter | words | `\cite` commands |
|---|---|---|
| Introduction | 1,541 | 24 |
| Background-Literature | 5,301 | 53 |
| State-of-the-Art | 4,539 | 29 |
| Experimental-Framework | 8,534 | 19 |
| Methodology | 13,639 | 33 |
| Results | 7,514 | 3 |
| Analysis | 6,890 | 6 |
| Conclusions-Discussion | 2,118 | 5 |

Subject: 3D segmentation of pancreatic ductal adenocarcinoma for the PANTHER Challenge, built
on nnU-Net v2. Classes are `1=pancreas, 2=tumour, 3=veins, 4=arteries`. The work extends a
previous student's ("Alvaro") results on the same data, and a good deal of the thesis is
comparative against that baseline.

## Read in this order, and read properly

1. **The tribunal's grading template first.** It defines what "good" means here. Every finding
   you report must map to a dimension the tribunal actually scores. Organise your report by
   those dimensions, not by chapter.
2. **The whole thesis, front to back.** Content review cannot be done by grepping. A claim is
   unsupported *relative to what the document establishes elsewhere*, so you need the whole
   argument in your head before you can judge any part of it. Budget for a genuine full read of
   ~50k words.
3. **Then** the evidence base, for the specific claims you want to test (see below).

## Read the chapters whole, and prove it

The eight chapters are ~412,000 characters, roughly **118k tokens**. That fits in one context.
Read each chapter file **in full** — no `offset`/`limit`, no grepping for keywords. Contradictions
live *between* chapters, so a fragmented read cannot find them, and **do not delegate chapters to
subagents**: each one starts cold and sees only its fragment, which is precisely the failure mode
here. One agent, one context, whole document.

As you finish each chapter, write a **claim inventory** into `proofread/content-review-claims.md`
before moving on: 5-15 bullets of the form *"asserts X, on the basis of Y"*, where Y is a table, a
citation, an experiment, or "nothing stated". Keep each bullet to one line. This costs little, it
is what you will diff against when you reach Conclusions, and it makes the read auditable.

## What to look for

**Contradictions.** The highest-yield seam is Results → Analysis → Conclusions. Results states
numbers, Analysis interprets them, Conclusions restates them compressed. Check every number and
every "we found that X" in Conclusions and Analysis against the chapter it came from. Also check
Introduction's stated objectives against what Conclusions claims to have delivered — a thesis
that promises four contributions and reports three is a tribunal finding.

**Claims with no citation that need one.** Note the citation density above: Analysis has 6
citations for 6,890 words and Conclusions 5 for 2,118. That is where uncited assertions about
the literature, about clinical practice, or about "it is known that…" will be. Distinguish two
different repairs: a claim about *the world or the literature* needs a reference; a claim about
*this work* needs a number, a table, or an experiment.

**Claims the evidence does not carry.** Be specific about the gap:
- *Overreach* — the data supports a weaker version ("improves" where the result is inside noise,
  or is n=1 fold, or p>0.05).
- *Wrong population* — a generalisation claim resting on numbers that include trained-on cases.
- *Unsupported mechanism* — "X happens **because** Y" where Y was never tested, only plausible.
- *Missing comparator or ablation* — a component credited with a gain that was never isolated.
- *Single-run conclusions* — a claim from one seed or one fold stated as if general.

**Structural gaps the tribunal will ask about in the defence.** Threats to validity not
acknowledged; limitations that are stated but then quietly ignored in Conclusions; a decision
taken with no justification; an evaluation choice that biases in the author's favour.

## Verify before you report — this is the part that decides whether the review is useful

The author has already been burned by a review that reported *pattern counts as error counts*.
Every finding must be checked in its own context, and you must say what you checked.

**The tables in the Results chapter are ground truth. Do not re-derive them.** Every number in
them has already been checked against the experiment store and is correct. Do not open
`experiments/mlruns`, do not read the table-generating scripts, and do not recompute anything —
that is settled work and spending your budget there takes it from the reading.

So verification here is **internal**: a claim is checked against the tables, and against the other
passages of the thesis that bear on it. Your evidence for a finding is a table-and-block reference
or another `file:line`, never a recomputation.

Two things you still need to know, because they are about *what a number means*, not whether it is
right:

- **Not every number in the thesis is a test-set number.** Validation, train-set and test-set
  figures all appear, and only test-set (and the held-out `trainval`) figures are unbiased —
  train-set numbers include cases the model was fitted on. A generalisation claim resting on a
  validation or train-set figure is a serious finding, and you can spot it from the prose alone.
- **The cross-validation is a 4-fold stratified split** defined by the project, not nnU-Net's
  default random 80:20. Claims about fold counts and variance should be read against that.

## Four traps that will produce false findings if you skip this section

1. **The tables are fold-matched per block.** Each block is restated over the folds *its own
   comparators* share, so **one arm legitimately has several different correct values**. The
   selected model reads `0.613` at `k=2` in `tab:spacing` and `0.620` at `k=4` in `tab:aug`.
   Both are right. **Never call two values a contradiction without checking the `k` column and
   which block each sits in.** Check the block, not the number.
2. **Numbers collide by coincidence.** `p=0.001` appears in three unrelated sections. Match on
   the claim, not on the digits.
3. **Domain vocabulary looks wrong and isn't.** `nnU-Net`, `Dice`, `NSD`, `MASD`, `HD95`,
   `voxel`, `Hounsfield`, `ord0`, `DA5`, `ResEnc-L`, `median plan` vs `isotropic plan` are all
   real terms of art. If a term looks like an error, log it as a question.
4. **Sub-hypotheses can be true against one comparator and false against another.** Before
   calling a claim contradicted, identify which baseline it is stated against — the tables carry
   a `Δ` column whose baseline is the block's first row, which is not always the comparator the
   prose means.

**Confidence rule:** if you are below ~90% confident, or the finding turns on a judgement about
the author's own experiments that only they can settle, report it as a **question**, not a
finding. A question the author can answer in one line is worth more than a confident wrong claim.

## Already known — do not re-report as discoveries

Assess them independently if you like, but they are on the author's list:

- `Results.tex` ~416–421, the `ord0` hypothesis paragraph. It says the `ord0` variants are
  "worse on Dice *and* NSD₅ *and* MASD *and* HD₉₅", which is true against the default suite but
  **false against DA5** after the latest fold refresh (`DA5Segord0` now has better MASD and HD₉₅
  than DA5 while losing Dice and NSD₅ — the overlap-for-boundary trade the cited hypothesis
  predicted). The follow-on claim that the heterogeneous ensemble "had to" be built along the
  spacing axis rests on it.
- `Conclusions-Discussion.tex` ~53, the inter/intra-ensemble item. It concludes "combining both
  inter and intra predictions is positive", but `Analysis.tex` ~857–861 and `tab:uq_coefs` give
  `intermodel_jsd` a coefficient of `+0.01` and say its contribution "vanishes" once ensemble
  disagreement is in the model. The Analysis supports inter helping *on top of entropy alone*,
  not on top of intra.
- The `nnU-Net` spelling is inconsistent across the thesis. Known; ignore it, it is form.

## Constraints

- **Do not edit the `.tex` files.** Propose; the author adjudicates. These are claims about his
  own experiments and the call is his.
- **Do not commit, push, or create branches.**
- `include/Backmatter/References.bib` is **auto-generated from Zotero** and hand-edits are
  overwritten. If you want to propose a new reference, use
  `include/Backmatter/References-manual.bib` or just name the source and let the author add it
  through Zotero.
- Do not run training, inference, or any analysis script. Nothing in this task requires executing
  code; your budget belongs to reading the thesis.

## Deliverable

Write `proofread/content-review.md`. Organise by tribunal rubric dimension. Within each, list
findings **most damaging first**, each as:

- **`file:line`** and the claim, quoted.
- **What is wrong** — contradiction / uncited / overreach / wrong population / unsupported
  mechanism / missing comparator.
- **What you checked to establish it** — the other passage, or the table *and the block within
  it*.
  If you could not verify, say so and downgrade it to a question.
- **The smallest repair** — usually one of: soften the claim, add a comparator, cite a source,
  or move it to Future Work. Prefer softening to deleting.

Close with two short sections: **Questions only the author can answer**, and **What the thesis
does well** — the tribunal scores strengths too, and the author needs to know which arguments
are load-bearing so he does not weaken them while fixing something else.
