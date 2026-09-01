# Idiom and register review — unidiomatic, convoluted and informal prose

> ## Status: Part A and part of Part D are now **APPLIED**
>
> On instruction: **Part A applied** (106 changes), **Parts B and C deliberately NOT applied**,
> **Part D** — 3 of 7 applied, 3 need your answer, 1 was a false alarm. See §"What was applied"
> at the foot of this document. Parts B and C below remain live proposals.
>
> **One correction to my own table: A2 (`actually`) was badly over-counted.** I claimed 28
> instances of the calque. Checking each in context, only **4** are the Spanish filler; the other
> 27 are legitimate contrastive English (`a more anisotropic nature than it actually has`,
> `What nn-U-Net actually is`). I fixed the 4 and left the 27. The pattern count was not the
> error count — my fault for reporting it as one.

This replaces the emphasis of `style-review.md`. That pass read "stylistic" as *sentence length*
and treated idiom as a short calque list. Length turned out to be the least of it: the thesis
sits at a mean of 21.8 words, which is normal academic prose. What actually marks the text as
translated is **phrase-level Spanish structure, second-person and first-person register slips,
and conversational asides** — this document.

## Coverage — read this before trusting the counts

| chapter | words | how it was covered |
|---|---:|---|
| Introduction | 1,622 | **read sentence by sentence** |
| Conclusions-Discussion | 2,189 | **read sentence by sentence** |
| Background-Literature | 5,535 | read to §"Cancer" (~40%), then machine-scanned |
| Methodology | 14,228 | **read** §§Data Augmentation–Spacing (~35%), then machine-scanned |
| Experimental-Framework | 9,179 | **read** §§Resources–MLflow (~45%), then machine-scanned |
| State-of-the-Art | 4,697 | machine-scanned + the 13 long sentences read in Pass 3 |
| Analysis | 7,369 | machine-scanned + the 10 long sentences read in Pass 3 |
| Results | 3,990 | machine-scanned only |

Machine scanning finds a *known* pattern; it cannot find an unidiomatic sentence it has no
pattern for. Every genuinely valuable item below — `interesting of exploring`, `it regards
slightly the right voxels`, `much powerful`, `derivable`, `pooled from`, `without knowing
nothing` — came from **reading**, not from a grep. So Part B is under-populated for Results,
Analysis and State-of-the-Art, and the true count is higher than what is listed.

---

# Part A — mechanical: a find-and-replace checklist

Each of these has one right answer and needs no judgement. Roughly 120 instances.

| # | pattern | count | fix | why |
|---:|---|---:|---|---|
| A1 | `specially` | **12** | `especially` | Calque of *especialmente*. English `specially` means "for a special purpose" — almost never what is meant here. |
| A2 | `actually` | **28** | delete, or `in fact` / `really` | Spanish *actualmente*. See `style-review.md` §5 for the per-instance split. |
| A3 | `in order to` | **28** | plain `to` in most cases | Calque of *para*. Keep it only where it genuinely contrasts purpose with result — about 5 of 28. |
| A4 | `proper` / `properly` | **20** | `appropriate`, `suitable`, `correctly` | *Propio/adecuado*. Not wrong, but 20 uses of one vague word reads as translated. |
| A5 | `divided in` / `split in` / `divide … in two` | 3 | `divided into` | Spanish *dividido en*. `Introduction:37`, `State-of-the-Art:4`, `Conclusions-Discussion:4`. |
| A6 | `pooled from` (a distribution) | 3 | `sampled from` | `Methodology:22` ×2, `:67`. The same list already says "a value **sampled** from a gaussian distribution" — so this is inconsistent as well as wrong. |
| A7 | `concrete` (= specific) | 3 | `specific` | `Methodology:569`, `:769`, `:1067`. Spanish *concreto*. |
| A8 | `concretely` | 3 | `specifically` | `Introduction:3`, `Experimental-Framework:985`, `Analysis:451`. |
| A9 | `posterior` (= later) | 1 | `subsequent` | `Conclusions-Discussion:73`. (`Anterior–Posterior` at `Background-Literature:320` is anatomical and **correct** — do not touch.) |
| A10 | `derivable` | 1 | `differentiable` | `Conclusions-Discussion:110`. A genuine maths false friend — *derivable* = differentiable. |
| A11 | `associated to` / `related to a` | 3 | `associated with` | `Conclusions-Discussion:6`, `Experimental-Framework:999`, `State-of-the-Art:9`. |
| A12 | `require to` / `help to` + infinitive | 3 | `require integrating`, `help make` | `Conclusions-Discussion:100`, `:103`, `Introduction:55`. |
| A13 | `contradictory with` | 1 | `at odds with` | `Conclusions-Discussion:110`. |
| A14 | `much powerful` | 1 | `much more powerful` | `Conclusions-Discussion:110`. |
| A15 | `by a 34 %` | 1 | `by 34 %` | `Conclusions-Discussion:63`. Spanish *un 34 %*. |
| A16 | `case of use` | 1 | `use case` | `Conclusions-Discussion:25`. |
| A17 | `the return of the investment` | 1 | `the return on investment` | `Experimental-Framework:736`. |
| A18 | `on the other side` | 1 | `on the other hand` | `Experimental-Framework:736`. |
| A19 | `all axis` / `the X and Y axis` | 3 | `axes` | `Methodology:137` ×2, `:69`. (`each axis` ×10 is **correct** — singular after `each`.) |
| A20 | `thorough` (= through) | 1 | `through` | `Methodology:139`. |
| A21 | `accounts approximately 50 %` | 1 | `accounts for approximately` | `Background-Literature:11`. |
| A22 | `is not less relevant` | 1 | `is no less relevant` | `Background-Literature:52`. |
| A23 | `Physiology wise` | 1 | `In physiological terms` | `Background-Literature:52`. |
| A24 | `without knowing nothing` | 1 | `without knowing anything` | `Methodology:737`. Spanish double negative. |
| A25 | `aimed to optimise` | 1 | `aimed at optimising` | `Introduction:48`. |
| A26 | `an individual above 70` | 1 | `over 70` | `Introduction:7`. |
| A27 | `whether … or not` | 2 | drop `or not` | `Conclusions-Discussion:34`, `:61`. |
| A28 | `possibility of using/resuming` | 2 | `the option of` / recast | `Conclusions-Discussion:93`, `Experimental-Framework:744`. |
| A29 | `accidental erase` | 1 | `accidental deletion` | `Experimental-Framework:753`. |
| A30 | `10 thousand lines` | 1 | `10,000 lines` | `Experimental-Framework:734`. |

---

# Part B — sentences that read as translated Spanish

These need judgement, so each gets the original, a rewrite, and a reason.

**B1. `Introduction:55` — embedded question in main-clause word order.**
> "State of the Art: We explore **what are the main techniques**, guidelines and research lines followed by…"

→ "…we explore **what the main techniques**, guidelines and research lines are…"
*English does not invert subject and verb in an embedded question. Spanish (`qué son las principales técnicas`) does. This is one of the most recognisable markers there is.*

**B2. `State-of-the-Art:6` — `how X looks like`.**
> "Once we understand **how the frontier of the problem looks like**…"

→ "Once we understand **what the frontier of the problem looks like**…"
*`how … looks like` conflates `how it looks` and `what it looks like`. Calque of `cómo se ve`.*

**B3. `Conclusions-Discussion:93` — adjective + `of` + gerund.**
> "This line is more speculative but still pretty **interesting of exploring**."

→ "This line is more speculative but still **worth exploring**."
*Spanish `interesante de explorar`. English takes `worth -ing` or `interesting to explore`.*

**B4. `Introduction:15` — `like we do` + `the present work`.**
> "In this context, advancing automatic segmentation systems **like we do in the present work** is crucial."

→ "In this context, advancing automatic segmentation systems, **as this thesis does**, is crucial."
*`like` for `as` before a clause is informal; `the present work` is stiff translationese. Both in one clause.*

**B5. `Introduction:37` — `expertise from` / `speed from`.**
> "…capable of combining the **expertise from the human** and the **speed from the machine**…"

→ "…capable of combining **human expertise with machine speed**…"
*Spanish `de`. English takes `of`, and the attributive form is far more natural here.*

**B6. `Conclusions-Discussion:31` — `boosts` used intransitively.**
> "…the foreground Dice **boosts** from … to …"

→ "…the foreground Dice **rises** from … to …"
*`boost` is transitive in English: something boosts Dice; Dice does not boost.*

**B7. `Conclusions-Discussion:18` — `Seeing values above this range is an anomaly, and indeed, a reason to suspect.`**
→ "Values above this range are anomalous and are, indeed, **grounds for suspicion**."
*`a reason to suspect` leaves the verb dangling — suspect what? Spanish `motivo para sospechar` works absolutely; English does not.*

**B8. `Conclusions-Discussion:110` — `much powerful`, plus vague `proper`.**
> "Having a **proper** stratification can lead to **much powerful** and balanced ensembles."

→ "A **better-designed** stratification would produce **more powerful and better-balanced** ensembles."

**B9. `Experimental-Framework:736` — heavy relative clause, Spanish order.**
> "Those were features **to which nn-unet codebase already provided equally if not better alternatives**."

→ "**The nnU-Net codebase already provided equivalent or better alternatives to those features.**"
*Fronting the relative pronoun is grammatical but reads as translated; the active order is what an English writer would produce.*

**B10. `Experimental-Framework:816` — a stray `With` derails the sentence.**
> "**With** the whole tracking database is nothing but a directory tree of plain text files…"

→ "**The whole tracking database is nothing but** a directory tree of plain-text files…"

**B11. `Experimental-Framework:816` — heavy-NP shift.**
> "…which made **a strict convention on who writes what** necessary."

→ "…which **made it necessary to agree a strict convention on who writes what**."
*English shifts long noun phrases to the end; Spanish tolerates them before the adjective.*

**B12. `Experimental-Framework:716` — two sentence fragments with no subject.**
> "On the other hand, **use bigger networks** with more weight that, with enough data and training can observe more complex patterns. And lastly, **use a bigger batch size** that make the loss function optimisation converge faster…"

→ "On the other hand, **it lets us use bigger networks**, which with enough data and training can capture more complex patterns. Finally, **it allows a bigger batch size**, which makes the loss optimisation converge faster…"
*Both clauses have lost the subject carried over from `it lets you…` two sentences earlier. Also fixes `that make`→`which makes`.*

**B13. `Experimental-Framework:714` — missing `for`.**
> "…any difference **can be compensated by** longer run time."

→ "…any difference **can be compensated for by** a longer run time."

**B14. `Methodology:84` — a `Which`-fragment plus `in exchange`.**
> "**Which** is not anatomically relevant for the segmentation of pancreas, but **in exchange**, we ensure that all the air voxels get removed."

→ "…**which** is not anatomically relevant to pancreas segmentation, **and in return** we ensure that every air voxel is removed."
*Join to the previous sentence — `Which` cannot start one. `in exchange` is `a cambio`; English uses `in return`.*

**B15. `Methodology:146` — `we can do some tricks`.**
> "…**we can do some tricks to try to fix this problem**, there are two main approaches:"

→ "…**we can apply a few techniques to address this**. There are two main approaches:"
*Also fixes a comma splice. `do tricks` is not an English collocation and the register is too low.*

**B16. `Methodology:16` — a fragment where a colon is meant.**
> "In order to answer which data augmentation pipeline is more beneficial**.** We tested the following suites:"

→ "**To determine which data augmentation pipeline is most beneficial, we tested the following suites:**"

**B17. `Methodology:139` — `this information will be mostly fake`.**
→ "…this information will be **largely artificial**…"
*`fake` implies deception; the point is that interpolated intensities are synthetic.*

**B18. `Background-Literature:9` — two sentences run together.**
> "It is usually 15-20cm long, weighs between 50-125g and has an average volume of **to put this into perspective see the table**."

→ "It is usually 15–20 cm long, weighs 50–125 g and has an average volume of …. **To put this into perspective, see Table ….**"

**B19. `Background-Literature:29` / `:37` — `as can be seen in the figure`.**
> "It is also surrounded by several relevant structures **as can be seen in the figure**:"

→ "…as **Figure … shows**:" *(and drop the definite article before figure numbers throughout — `in the figure 3` → `in Figure 3`).*

**B20. `Conclusions-Discussion:53` — `related between`.**
> "The uncertainty **is closely related between labels**…"

→ "Uncertainty **is strongly correlated across labels**…"

**B21. `Conclusions-Discussion:77` — generic masculine + odd noun.**
> "Ask **the professional** to segment those slices before giving **him** a final result."

→ "Ask **the radiologist** to segment those slices before **returning** a final result."
*`the professional` for `el profesional` is vague in English; and the thesis uses `radiologist` everywhere else. `him` assumes a man.*

**B22. `Experimental-Framework:991` — same issue.**
> "…asks questions to the user to help **him** derive what **he** is trying to learn…"

→ "…asks the user questions to help **them** work out what **they** are trying to learn…"
*Also `asks questions to the user` → `asks the user questions`.*

**B23. `Conclusions-Discussion:87` — conversational `Yes, …`.**
> "**Yes**, the slices with more entropy carry more information, but probably so does the slice immediately above and below it…"

→ "**Admittedly**, the slices with the highest entropy carry the most information — but so, most likely, do the slices immediately above and below…"

**B24. `Conclusions-Discussion:93` — triple-stacked hedging.**
> "We propose **the possibility of using** techniques **in order to try to** understand how the network sees the images…"

→ "We propose **using interpretability techniques to** understand how the network represents the images…"
*Four hedges (`possibility of`, `in order to`, `try to`, plus the vague `techniques`) for one idea.*

**B25. `Background-Literature:345` / 8 more — `Being`/`Having` absolute openers.**
> "**Being** able to accurately segment these medical images is crucial for…"

→ "**The ability to segment these images accurately is** crucial for…"
*Spanish `siendo`/`habiendo` absolutes. Nine clause-initial instances: `Background-Literature:345`,
`Experimental-Framework:471`, `:714` ×2, `:718`, `Analysis:367` ×2, and 2 more. Not all are wrong —
`Having more GPUs … can also lead to unfair comparisons` is fine English — but as a habit across
nine sentences it reads as translated. Worth varying.*

**B26. `Methodology:63` / `:67` / `:139` — subject–verb agreement in the same idiom.**
> "…applying interpolation in this axis … **introduce** significant artifacts"; "having more airspace **increase** the probability"; "which **lead** to multiple problems"; "This **lead** to a corrupted features extraction".

→ `introduces`, `increases`, `lead**s**`, `lead**s** to corrupted feature extraction`.
*Gerund subjects take a singular verb. Spanish agreement gives no cue here. This is the same
third-person-singular gap the other proofreading pass caught 28 times — see
`merge-comparison.md` §1.*

---

# Part C — register: informal and conversational

## C1. Second-person address — 11 instances

A thesis does not address the reader as `you`. `State-of-the-Art:6`,
`Experimental-Framework:716` ×2, `:736`, `:742`, `Methodology:84`, `:103`, `:205` ×2, +2 more.

> "**You may think** this can be a dangerous procedure" → "**This may seem** a dangerous procedure"
> "**You might see** in Table … that" → "**Table … shows** that"
> "**As you can see**, no architecture provides significant…" → "**As Table … shows**, no architecture…"
> "…the plans and config YAML files which **you could use**" → "…which **can be used**"

## C2. First person singular in a `we` thesis — 8 instances

The thesis is `we` throughout, then switches to `I` at:
`Background-Literature:133` ("**I challenge** the reader"), `Experimental-Framework:720` ("both
Alvaro and **I** are using"), `:732` ("**I tried** to merge"), `:738` ("**I opted** for"), `:987`
("Here **I provide**"), `Analysis:308` ("**I analysed** case by case", "**I found** that"),
`Conclusions-Discussion:63` ("what **I** actually meant").

Normalise to `we`. Two need more than a pronoun swap: `Background-Literature:133` "I challenge the
reader to try to see both the kidney and the tumour" → "**The reader is invited to identify** both
the kidney and the tumour"; and `Experimental-Framework:720` "both Alvaro and I **are using**" →
"both … and the present work **used**" (tense, too).

*(`Methodology:992`, "if I pick a random error voxel", is inside a quoted gloss of what AUROC
means and is fine. `Background-Literature:320`, "Superior (S) – Inferior (I)", is an axis label.)*

## C3. Conversational intensifiers and evaluations

| expression | where | proposal |
|---|---|---|
| "This merge was **an absolute disaster**." | `Experimental-Framework:734` | "This merge proved **unworkable**." |
| "**Add to that** the already hard to understand and manage nn-Unet's codebase" | `Experimental-Framework:734` | "**This was compounded by** nnU-Net's codebase, which is itself difficult to understand and maintain" |
| "an **incredible** 48GB Nvidia Quadro 8000" | `Experimental-Framework:760` | drop `incredible` |
| "did an **amazing** job, achieving **extraordinary** results" | `Introduction:23` | "…**achieved strong results** in pancreas and vessels" |
| "**pretty** good / **pretty** high / **pretty** similar / **pretty** interesting / **pretty** advanced" (6) | `Methodology:203`, `:528`, `Analysis:301`, `Conclusions-Discussion:14`, `:93`, `:110` | `quite`, `fairly`, or delete |
| "**very good** results" | `Conclusions-Discussion:25` | "**strong** results" |
| "**way above** / **way more**" (3) | `Methodology:84`, `Analysis:367`, `Conclusions-Discussion:63` | "**far above**", "**far more**" |
| "a **huge** 3D matrix" | `Background-Literature:341` | "a **large** 3D matrix" |
| "**a lot of** fine-tuning / **a lot of** time" (3) | `Methodology:263`, `Analysis:367`, `Methodology:135` | "**considerable**", "**a great deal of**" |
| "**Sadly**, it is also the most deadly" | `Background-Literature:55` | delete `Sadly` — the statistic carries it |
| "our **intuition tells us** that it will likely have unsatisfactory results" | `Conclusions-Discussion:100` | "we **expect** this line to yield limited results" |
| contractions: `wouldn't`, `don't`, `doesn't`, `won't`, `shouldn't` (9) | 6 locations | expand all |

*Not flagged, deliberately:* "Three things stand out", "Two things about it do", "Three things read
off Table …" (`State-of-the-Art:452`, `:125`, `Results:782`) are good academic English. The
rhetorical questions in `Background-Literature:341` and `State-of-the-Art` are an effective
pedagogical device — keep them.

---

# Part D — unclear: I cannot reconstruct the intended meaning

**Do not let me "fix" these.** Smoothing a sentence whose meaning I cannot recover would produce
fluent English saying something you did not mean. Each needs one word from you.

**D1. `Conclusions-Discussion:18`**
> "DICE is very demanding, **it regards slightly the right voxels** and penalises heavily the errors, specifically in small structures."

`regards` could be *rewards*, *credits*, or *counts*. If the intended sense is "gives little credit
for correctly predicted voxels while penalising errors heavily", say so and I will write it.

**D2. `Conclusions-Discussion:53`**
> "**Inter-ensemble's** consensus … is the worst-among-the-best predictor, but the predictions overlap less with **inter-ensemble** results than geometric perturbations do, so combining both inter and intra predictions is positive."

`inter-ensemble` appears as both the subject and the thing it is compared against. One of the two
is probably `intra-ensemble`. This is a possible error in the *claim*, not the prose.

**D3. `Conclusions-Discussion:53`**
> "…specially tumour and pancreas, **where if a voxel is not one is the other**…"

Missing subject and probably a word: "where if a voxel is not **one**, **it** is **the other**"?
Confirm and it becomes a Part A fix.

**D4. `Conclusions-Discussion:36`**
> "Using more aggressive data augmentation **results** does not necessarily improve the results."

Already raised in `report.md` §5.2. `results` twice — is the first a stray word?

**D5. `Conclusions-Discussion:36`**
> "Using the last trained checkpoint instead of the best checkpoint **in** (according to dice value in evaluation) does not improve the results."

A dangling `in` followed by an empty cross-reference.

**D6. `Methodology:93`**
> "…we trained the same model **with in** four cropped versions of the dataset."

`with` or `in`, not both — but which changes the meaning slightly.

**D7. `Experimental-Framework:744`**
> "…like test time augmentation, ensembles management, spacing **Can be set by the plans files but requires re-running the plan-and-preprocess script**, dataset selection."

A footnote has been spliced into the middle of a list. Needs restructuring, and I cannot tell where
the footnote was meant to attach.

---

# Note on "convoluted / hard to read"

I measured this directly rather than by length: sentences with **two or more parenthetical asides
AND four or more subordinators AND 30+ words**. Only **four** sentences in the whole thesis
qualify — `State-of-the-Art:308`, `:6`, `Methodology:1084`, `:469` — and all four are already in
`style-review.md` §1.3 with split proposals.

So the "too convoluted" category is real but small, and it overlaps almost entirely with the
long-sentence list. The thing that actually makes this thesis hard to read in places is **not**
sentence architecture — it is Parts A–C above: the reader keeps hitting a word used in its Spanish
sense (`actually`, `specially`, `proper`, `concrete`) and has to re-parse.

**Suggested order of work:** Part A (mechanical, ~120 instances, an afternoon) → Part D (7
questions to yourself, fast) → Part C (register, ~40 instances) → Part B (26 rewrites) →
`style-review.md` §1.3 (the 88 splits) last, since it matters least.

---

# What was applied (and what was not)

## Applied — 106 changes, compile-verified (0 LaTeX errors)

| item | applied | note |
|---|---:|---|
| A1 `specially` → `especially` | 12 | all 12 were the calque; a 13th is inside a `%` comment and was skipped |
| A2 `actually` | **4 of 31** | see the correction above — 27 are legitimate English |
| A3 `in order to` → `to` | 27 | includes the garbled `So the in order to have` → `So, to have` |
| A4 `proper`/`properly` | 14 of 20 | kept the 6 real English collocations: `properly judge`, `properly configured`, `configured properly`, `merged properly`, `behave properly`, and `''proper''` in scare quotes |
| A5 `divided/split in` → `into` | 4 | incl. one found by reading State-of-the-Art |
| A6 `pooled from` → `sampled from` | 3 | |
| A7–A8 `concrete`/`concretely` → `specific`/`specifically` | 6 | |
| A9–A30 one-answer fixes | 32 | `derivable`→`differentiable`, `without knowing nothing`→`anything`, `contradictory with`→`at odds with`, `much powerful`→`much more powerful`, `return of the investment`→`on investment`, `all axis`→`axes`, `thorough`→`through`, `accounts approximately`→`accounts for`, `is not less`→`no less`, `Physiology wise`→`In physiological terms`, `by a 34 %`→`by 34 %`, `case of use`→`use case`, `10 thousand`→`10,000`, and the rest |
| **new, from the two reading passes** | 8 | `?.`→`?`; `is a proof that`→`is proof that`; `ie`→`i.e.`; `relevance on`→`relevance to`; `In response to independent dataset option`→`to the independent-dataset option`; `amount of valuable experiments`→`number of`; **`hyperparameters election`→`hyperparameter selection`** (calque of *elección*) |

Part D applied: **D3** `where if a voxel is not one, it is the other`; **D5** deleted the dangling
`in` before `(according to dice value…)`; **D6** `trained the same model with in four` → `on four`.
**D7 was a false alarm** — it is a well-formed `\footnote{}`; my sentence extractor had inlined it.

`Titleback.tex` was excluded from the run because you have an uncommitted edit in it. It contains
one `in order to` ("a required step in order to provide diagnostic conclusions") — yours to apply.

## Not applied, as instructed

All of **Part B** (26 translated-but-grammatical rewrites) and all of **Part C** (register:
second person ×11, first-person `I` ×8, conversational intensifiers, contractions ×9).

## New findings from the two reading passes — proposals only

**State-of-the-Art §§1–46** (chapter intro and review methodology):
- `:6` "State of the Art Chapter (**the one you are reading right now**)" — second person (**C**).
- `:12` "**Just in case the reader came here looking for** the full literature review…" — conversational (**C**).
- `:44` "because of their relevance, **'up-to-dateness'** and adjacency" — an invented noun in scare quotes; propose "recency" (**B**).
- `:38` "**Do the third step iteratively.**" — propose "Repeat the previous step iteratively." (**B**)
- `:6` "how the frontier of the problem **looks like**" — already **B2**.

**Analysis "About the test set dilemma"** (§§295–374):
- `:308` "**Failing miserably** or slightly on those cases" — propose "Failing badly" (**C**).
- `:308` "**I analysed** case by case the voxel HU values" / "**I found**" — first person, and Spanish
  adverbial placement; propose "we analysed the voxel HU values case by case" (**B**+**C**).
- `:365` "there were some reasons that **made me refrain from** those options" — propose "led us to
  set those options aside" (**B**+**C**).
- `:371` "where we validate whether **your** chosen model has actually generalised" — second person (**C**).
- `:371` "which indeed we can diagnose **like we did before**" — `like` for `as` (**B**).
- `:371` "a **maybe** more controversial statement" — propose "a more controversial claim" (**C**).
- `:367` **NEW, unclear — added as D8:** "Note that they are mutually exclusive **as long as** for us,
  a model that performs well in scans produced by any machine is worse than one that performs
  flawlessly in our machine but horribly in any other." `as long as` reads as a condition, but the
  clause states a reason — did you mean **"in that"** / **"since"**? Also `in our machine` → `on our
  scanner`. Not touched.
