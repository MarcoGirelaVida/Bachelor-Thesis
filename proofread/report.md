# Proofread report

Three sequential passes over the eight chapters and the abstract of
`thesis-latex/latex` (39,090 prose words, 1,796 sentences). Passes 1 and 2 are applied and
committed; Pass 3 proposes only.

| pass | commit | changes |
|---|---|---:|
| 1 — lexical | `pass 1: lexical` | 376 |
| 2 — grammatical | `pass 2: grammar` | 54 |
| 3 — stylistic | *(nothing applied)* | 164 proposals in `style-review.md` |

Detailed per-edit records are in `log.md`; style proposals in `style-review.md`; the
36–45-word sentence band in `band-36-45.md`.

> **Rebuild before submitting.** `main.pdf`, `main.aux` and `main.bbl` are tracked in git. I
> restored them after each pass so the commits contain only source changes, which means the
> committed PDF is now stale relative to the `.tex`. Run `latexmk -pdf main.tex` before you
> hand anything in. Both passes were compile-verified (0 LaTeX errors) at the time they were made.

---

## 1. Every rule, ranked by frequency

| # | rule | pass | count |
|---:|---|:--:|---:|
| 1 | spelling (misspellings, incl. consonant-doubling cognates) | 1 | 187 |
| 2 | British/American consistency | 1 | 177 |
| 3 | `even if` → `even though` | 2 | 14 |
| 4 | indefinite article `a`/`an` | 1 | 11 |
| 5 | comma splice | 2 | 7 |
| 6 | determiner (missing/redundant article, `this`/`these`) | 2 | 6 |
| 7 | governed preposition | 2 | 5 |
| 8 | dropped dummy subject | 2 | 5 |
| 9 | verb form after auxiliary | 2 | 5 |
| 10 | subject–verb agreement | 2 | 3 |
| 11 | `kind`/`type of` + plural noun | 2 | 3 |
| 12 | `where`/`were` homophone | 2 | 2 |
| 13 | capitalisation | 1 | 1 |
| 14 | `their`/`they` | 2 | 1 |
| 15 | comparative form | 2 | 1 |
| 16 | uncountable noun pluralised | 2 | 1 |
| 17 | noun number | 2 | 1 |
| | **applied total** | | **430** |
| — | doubled words (`the the`) | 1 | **0** |
| — | uncountable nouns (`advices`, `informations`) | 2 | **0** |
| — | ditransitive misuse (`explain me`) | 2 | **0** |
| — | `more time` for `longer` | 2 | **0** |
| — | `prefer X above Y` | 2 | **0** |
| — | double modals (`may would`) | 2 | **0** |
| — | hedge stacking | 3 | **0** |

Six of the twelve documented Pass-2 patterns and both remaining Pass-1 patterns have **zero**
instances. The author's error profile is narrower than the brief assumed: it is concentrated
almost entirely in orthography, `even if`, and article/determiner choice.

### Pass 3 proposal counts

| category | proposals |
|---|---:|
| sentences over 45 words | 88 |
| false friends / calques (40 proposals from 41 flagged; `actually` = 28) | 40 |
| vague closers (`etc.` ×10, `...)` ×17) | 27 |
| `at the same time` as a connective | 5 |
| left-dislocation with resumptive pronoun | 2 |
| nominalisation obscuring the agent | 2 |
| hedge stacking | 0 |

---

## 2. The five patterns that account for the most instances

### 2.1 Misspelling — 187

Two thirds are the consonant-doubling and vowel-slip errors driven by Spanish cognates.

- `Methodology:87` — "whether a even more **aggresive** cropping" → `aggressive`
  (8 occurrences of this one word).
- `Analysis:302` — "the **decissions** taken during the development" → `decisions`
  (5 occurrences; `precission`, `possitive`, `necesarily` follow the same doubling rule).

The `-elly` family is the other cluster: `extremelly`, `effectivelly`, `approximatelly`,
`independentlly`, `disproportionatelly` — all from Spanish `-mente` adverbs.

### 2.2 British/American inconsistency — 177

Strictly a consistency fix, not an error: every individual spelling was valid in one variety.
The thesis **drifts** from American to British as it was written.

- `Background-Literature:90` — "the lowest 5-year survival rate of all major **tumors**" →
  `tumours`. This chapter was 42:3 American on `-or`.
- `Methodology:29` — "we first **normalize** the patch intensities" → `normalise`.

Normalised to **British English with `-ise`**: `-our` runs 173:96 British and is the
highest-volume marker (`tumour` is the thesis's most-repeated content word), and the
last-written chapters are near-purely British (Results 34:0, Analysis 62:7). Full per-chapter
counts are in `log.md`.

### 2.3 `even if` used for a factual clause — 14 of 16

The single clearest grammatical signature in the thesis: a 7:1 misuse ratio.

- `Methodology:541` — "However, **even if** uncommon, multiple independent pancreatic tumours
  can exist" → `even though`. Their being uncommon is a fact, not a hypothesis.
- `Background-Literature:99` — "**Even if** smoking is becoming less common in the developed
  world, the rates of obesity … are increasing" → `Even though`.

The two genuine conditionals were left: `Introduction:50` "even if we could achieve such
model" and `Methodology:84` "even if we select a threshold that is way above".

### 2.4 Indefinite article — 11

Fewer than the brief's reference corpus predicted (36), and the errors are not the expected
vowel-letter mistakes but *sound* mistakes in both directions.

- `Methodology:25` — "sampled from **an uniform** distribution" → `a uniform`
  (/juː/ onset takes `a`; 2 occurrences).
- `Results:708` — "so **a MASD** of 593 mm" → `an MASD` (the letter M is read /em/;
  4 occurrences across `MASD` and `MONAI`).

### 2.5 Comma splice — 7 of 30 candidates

Real but far less frequent than the brief expected; 23 of the 30 candidates were subordinate
clauses (`If …, we could`, `Whatever mirroring is doing, it is`) which are correct.

- `Methodology:513` — "because they are **undertrained, they have** not achieved as much
  convergence" → semicolon.
- `Results:481` — "it does not make the typical case **worse, it makes** four …" → semicolon.

---

## 3. Error density per chapter

`errors` excludes the 177 British/American normalisations, which are a house-style choice
rather than mistakes; they are shown separately.

| chapter | prose words | errors | **per 1000 w** | BrE norm. | sentences >45 w |
|---|---:|---:|---:|---:|---:|
| Conclusions-Discussion | 2,028 | 44 | **21.7** | 15 | 4 |
| Background-Literature | 4,707 | 47 | **10.0** | 72 | 10 |
| Introduction | 1,508 | 14 | **9.3** | 12 | 6 |
| Methodology | 11,689 | 96 | **8.2** | 53 | 25 |
| Analysis | 5,390 | 24 | **4.5** | 9 | 10 |
| Titleback (abstract) | 300 | 1 | **3.3** | 3 | 1 |
| Experimental-Framework | 5,912 | 16 | **2.7** | 12 | 15 |
| State-of-the-Art | 3,566 | 8 | **2.2** | 1 | 13 |
| Results | 3,990 | 3 | **0.8** | 0 | 4 |
| **whole thesis** | **39,090** | **253** | **6.5** | 177 | 88 |

### Were the later chapters worse?

**Partly — and the pattern is more specific than "later is worse".**

- **Conclusions-Discussion is by far the worst chapter: 21.7 errors per 1000 words, 3.3× the
  thesis average and 27× Results.** It is also the shortest of the main chapters. This is the
  clearest time-pressure signature in the document, and it is the chapter an examiner reads
  most closely. If you fix one chapter by hand, fix this one.
- **But Results (0.8) and Analysis (4.5) are the two cleanest chapters**, and they were
  written in the same period. So it is not lateness as such — it is which chapters got a
  revision pass. Results, Analysis, State-of-the-Art and Experimental-Framework read as
  revised; Conclusions, Background-Literature and the Introduction do not.
- **Background-Literature (10.0), written first, is the second worst** — and carries 72 of the
  177 American spellings, consistent with it being drafted before the author settled on British.
- The errors are therefore **bookended**: the beginning and the end of the thesis are rough,
  the middle is clean.

Sentence length follows a *different* distribution again (Methodology and
Experimental-Framework are the loosest, Results and Conclusions the tightest), so long
sentences and error density are independent problems — see `style-review.md` §1.2.

---

## 4. Sentence-length statistics per chapter

| chapter | sentences | mean | median | p90 | max | >35 w | >50 w |
|---|---:|---:|---:|---:|---:|---:|---:|
| Titleback (abstract) | 12 | 25.0 | 27 | 38 | 48 | 3 | 0 |
| Introduction | 59 | 25.6 | 24 | 46 | 68 | 10 | 3 |
| Background-Literature | 208 | 22.6 | 22 | 37 | 67 | 25 | 5 |
| State-of-the-Art | 151 | 23.6 | 21 | 43 | 70 | 36 | 6 |
| Experimental-Framework | 269 | 22.0 | 19 | 40 | 87 | 40 | 8 |
| Methodology | 533 | 21.9 | 20 | 39 | 75 | 78 | 13 |
| Results | 212 | 18.8 | 17 | 32 | 49 | 14 | 0 |
| Analysis | 260 | 20.7 | 18 | 40 | 66 | 34 | 4 |
| Conclusions-Discussion | 92 | 22.0 | 20 | 38 | 60 | 11 | 2 |
| **whole thesis** | **1,796** | **21.8** | **20** | **39** | **87** | **251** | **41** |

**The predicted pathology is not present.** The brief anticipated 212 sentences over 45 words
and one of 191, from a reference corpus. The thesis has **88 over 45 words, longest 87**, on a
mean of 21.8 and a median of 20 — squarely in the normal academic band. Sentence length is a
contained problem here, not a structural one.

Headings are excluded (not sentences); captions are included. Decimals and `et al.`/`e.g.`/
`Fig.`-type abbreviations are masked before splitting.

---

## 5. Flagged and **not** fixed

### 5.1 Real-word errors a spell checker cannot see — 10 one-token fixes

Found while reading for Pass 3, after Pass 1 was closed. **All of these are now resolved** —
`main` fixed `spacial`, `stablish`, `expertice`, `a=s` and one `hole`, and the remaining three
`hole`→`whole` were applied during the merge. Kept here as the record of what Pass 3 surfaced.

| location | is | should be |
|---|---|---|
| `Background-Literature:203`, `:218`, `:308` | `spacial` | `spatial` |
| `State-of-the-Art:4`, `Experimental-Framework:644`, `Methodology:165` | `hole` | `whole` |
| `Background-Literature:364`, `Experimental-Framework:755` | `stablish` | `establish` |
| `Introduction:37` | `expertice` | `expertise` |
| `Methodology:263` | `a=s` | `as` |

### 5.2 Genuine queries — need your decision

1. **`nnU-Net` is spelled seven different ways, 109 times.** `nn-unet` ×39, `nnU-Net` ×23,
   `nn-U-Net` ×23, `nnunet` ×8, `nn-Unet` ×7, `nnUNet` ×5, `Nn-unet` ×4. No form dominates, so
   this is not a typo I could silently normalise. The upstream project spells it **`nnU-Net`**;
   I would normalise every prose occurrence to that and leave code/paths alone. ~109 edits,
   your call.
2. **The abstract has an unfinished sentence.** `Titleback:13` ends
   "…provided by the Hospital Universitario Clínico San Cecilio (Granada), " — trailing comma,
   no predicate, then a paragraph break. I did not guess the completion.
3. **`(~3h)` in the abstract renders as "( 3h)".** A bare `~` is a non-breaking space in LaTeX
   text mode. Needs `$\sim$` or `\textasciitilde`. Untouched because it sits against a number.
4. **`Conclusions-Discussion:39`** — "Using more aggressive data augmentation results does not
   necessarily improve the results." `results` appears twice; the first is probably a stray
   word, but "data augmentation results" is a readable noun phrase. Ambiguous, so left alone.
5. **`Methodology:474`** — "The three losses were compared **with** the same configuration".
   Means "under the same configuration", not a comparison against it. Rewording changes the
   claim slightly, so left for you.
6. **`Analysis:371`** — "we can diagnose … **comparing with** a proper validation set".
   Same class of issue; `against` is probably meant.
7. **`can not` vs `cannot`** (`Conclusions-Discussion:64`). `can not` is not an error, just
   less standard in academic register.
8. **First person mixes `we` and `I`** — `Analysis:311` "I analysed case by case",
   `Conclusions-Discussion:63` "what I actually meant". `we` dominates. An editorial decision,
   not a grammar error.

### 5.3 Domain vocabulary deliberately untouched

Logged as queries per the brief, all left exactly as written: `nnU-Net`, `Dice`, `DSC`, `NSD`,
`MASD`, `HD`/`HD95`, `AUROC`, `AUPRC`, `AUSE`, `ECE`, `voxel`, `Hounsfield`, `PDAC`, `pNETs`,
`DA5`, `DA5ord0`, `DA5Segord0`, `ResEnc`/`ResEncUNetL`, `MedNeXt`, `Swin`, `UNETR`,
`DynUNet`, `Auto3DSeg`, `MONAI`, `PolyLR`, `Tversky`, `MultiTalentV2`, `DS001`–`DS004`,
`aleatoric`, `epistemic`, `isoattenuation`, `hypoenhancing`, `portomesenteric`, `uncinate`,
`coeliac`, `parenchyma`, `resectability`, `sparsification`, `argmax`, `softmax`, `logit`.

### 5.4 Outside proofreading scope, but they will ship if nobody says so

- `include/Frontmatter/Agradecimientos.tex` is the placeholder text **"Aquí agradecimientos"**.
- ~~`include/Frontmatter/Licencia.tex` has "Profesor del Área de XXXX" unfilled.~~ **Resolved**
  by your commit `537ba33`, merged in.
- `main.tex` frontmatter: the acronym list and nomenclature are commented out, and
  `include/Frontmatter/acronyms.tex` / `Nomenclature.tex` are unreachable dead files.

### 5.5 Dead files, not edited

`include/Chapters/analysis-figures-draft.tex` (141 lines; **deleted** by `537ba33`, merged in),
`include/Frontmatter/Nomenclature.tex` (55), `include/Frontmatter/acronyms.tex` (19),
`include/Backmatter/Lastpage.tex` (4). None is reachable from `main.tex`.

---

## 6. Mechanical vs. knowledge gap

### Mechanical — a pre-submission checklist catches all of these

These need no English study; they need a script or a find-and-replace. Together they are
**~390 of the 430 applied changes (91%)**.

- **Spelling (187).** A spell checker with `-d en_GB` finds essentially all of them —
  it found 528 unknown tokens on the first run and my correction table came straight out of
  that list. *Add a `hunspell`/`aspell` step to the build.* The residual risk is only §5.1's
  real-word errors (`hole`/`whole`, `spacial`/`spatial`), which need a targeted grep list.
- **British/American consistency (177).** Pure mechanics: pick a variety, grep the diagnostic
  suffixes. A `.vale.ini` or a ten-line script settles it permanently.
- **`where`/`were`, `their`/`they`, `a`/`an`, doubled words (14).** Standard linter rules.
- **The `nnU-Net` naming spread (§5.2.1).** One decision, one `sed`.

### Knowledge gap — worth actually studying

Small in count, but these are the ones that mark the text as non-native to an examiner, and
no tool will flag them.

1. **`even if` vs `even though` (14).** The single highest-value item. Spanish `aunque` covers
   both, so the distinction has to be learned explicitly: `even if` = hypothetical
   ("even if it rains, we go"); `even though` = factual ("even though it is raining, we go").
   A 7:1 misuse rate means the rule is not internalised at all, and it recurs in every chapter.
2. **The dropped dummy subject (5).** Spanish is pro-drop; English is not. "Is better at
   preventing…", "In most cases is a small subset" are ungrammatical in a way that reads as
   distinctly Spanish. Low count here only because the thesis register is formal — this one
   will resurface in every future paper.
3. **Governed prepositions (5).** `able of` → `capable of`, `capable to do` → `capable of
   doing`, `plenty other` → `plenty of other`. These are memorised per-verb, not derivable.
   Worth keeping a personal list.
4. **False friends (40, §5 of `style-review.md`).** `actually` for *in fact* (28×),
   `effectivity`, `planification`, `orientative`, `equitative`, `concretely`, `quantificator`.
   This is the largest remaining problem in the thesis and it is invisible to every tool,
   because every one of these is either a real English word used wrongly or a plausible-looking
   coinage. `actually` alone is 28 instances.
5. **Comma splices (7).** Spanish tolerates comma-joined independent clauses far more readily
   than English. The count is low, but the fix requires recognising an independent clause,
   which is a skill rather than a lookup.

**If you do only three things before submitting:** run the spell checker over the chapters,
fix the 28 `actually` calques, and hand-edit `Conclusions-Discussion` (21.7 errors/1000 w).

---

## 7. What a second proofreading pass caught — rule-set gaps

Branch `main` carried an independent pass by a different model. Merging it exposed two gaps that
were **in my rule set**, not in how I executed it. Full comparison in `merge-comparison.md`.

1. **Third-person-singular agreement, bare stem for `-s` — 28 instances.** `Cover`→`Covers`,
   `motivate`→`motivates`, `let`→`lets`, `influence`→`influences`, `lie`→`lies`,
   `produce`→`produces`… My SVA pattern searched only *plural noun + singular verb*; the inverse
   direction was never in the set, and my triage then correctly dismissed head-noun false
   positives while being blind to these. Add both directions to any future checklist.
2. **`pretend` → `aim`, 3 instances.** Spanish *pretender* = "to intend". A textbook false friend
   that no spell checker flags and that my calque list — built from spell-checker output plus the
   brief's watch-list — could not have contained. Belongs in §6 under **knowledge gap**, next to
   `actually`: both are ordinary English words used in their Spanish sense, and only reading for
   sense finds them.

A third gap was mine alone and mechanical: **my rules were case-sensitive**, so capitalised
American spellings (`Optimization` in a `\section{}`, `Standardized` in a caption) never matched.
Twelve were fixed during the merge. Any future normalisation script must be case-insensitive with
case-preserving replacement.

Conversely, the other pass missed all 177 British/American normalisations, all 14
`even if`→`even though`, all 7 comma splices and all 28 `actually` calques — so the two passes
were genuinely complementary rather than redundant, with only 157 of 391 findings shared.
