# Merge with `main`: what the other model caught that I did not

`main` (4 commits on the shared base `e56e0b3`) held a second proofreading pass by a different
model, plus your own edits. This is the comparison and the record of how the two were merged.

## Method

For every atomic word-level change `main` made relative to the shared base, I checked whether the
*before* text was still present on `proofread`. If it was, that fix never landed on my branch.

> `main` made **391** atomic changes. **157** were already covered on `proofread`
> (the same error, found independently by both passes). **234** were not.

Of those 234, roughly 160 are genuine errors I missed and ~70 are your own content rewrites
(figure captions in Methodology and Analysis, the `nn-unet` cropping-behaviour sentence).

---

## 1. The one rule class my Pass 2 never searched for — 28 instances

**Subject–verb agreement in the third-person singular, bare stem where an `-s` is required.**

`Cover`→`Covers`, `Present`→`Presents`, `motivate`→`motivates`, `account`→`accounts`,
`represent`→`represents` ×2, `let`→`lets` ×2, `influence`→`influences` ×2, `need`→`needs`,
`lie`→`lies`, `produce`→`produces`, `explain`→`explains`, `consider`→`considers`,
`achieve`→`achieves`, `search`→`searches`, `have`→`has` ×2, `do`→`does` ×2, `does`→`do` ×3,
`creates`→`create`, `express`→`expressed`.

This is a **rule-set gap, not an execution miss.** My SVA regex searched only one direction —
plural noun followed by a singular verb (`the labels gets sampled`) — and the inverse direction
was never in the pattern set. Worse, my triage then dismissed 23 of 26 candidates as head-noun
false positives, which was *correct for the errors I was looking for* and completely blind to
these. They cluster in `\item` stubs, where the subject is far from the verb.

## 2. A false friend I never flagged — `pretend` → `aim`, 3 instances

Spanish *pretender* = "to intend / aim to", not English *pretend*. All three are in the
Introduction's scope-limitations list:

> "This project does not **pretend** to provide a usable interface for the doctor."

My Pass 3 calque list caught `effectivity`, `planification`, `orientative`, `equitative`,
`quantificator`, `concretely`, `trasference` and `comflictive` — but never `pretend`, because I
built the list from a spell-checker's unknown-word output plus the brief's watch-list, and
`pretend` is a perfectly ordinary English word. Only reading for *sense* finds it.

## 3. Errors I found but deliberately did not apply — main applied them

These were all in `report.md` §5.1 / `style-review.md` §5, flagged and awaiting your approval
because Pass 3 applies nothing. `main` fixed them, so the merge resolves the whole list:
`spacial`→`spatial` ×4, `stablish`/`stablished`→`establish(ed)` ×3, `expertice`→`expertise`,
`a=s`→`as`, `effectivity`→`effectiveness`, `planification`→`Project Planning`,
`orientative`→`approximate`, `equitative`→`equitable`, `trasference`→`transfer` ×2,
`comflictive`→`conflictive`. **Not misses** — but the merge is what made them land.

## 4. Other genuine misses

- **Typos:** `lives`→`lines`, `segmating`→`segmenting`, `spect`/`spected`→`expect(ed)`,
  `(path`→`(patch`, `Shame`→`Same`, `setted`→`set` ×2, `build-in`→`built-in`,
  `conceved`→`conceived`, `weights`→`weighs`, `raise`→`rise`, `Ilustration`→`Illustration`,
  `ot`→`not`, `patters`→`patterns`, `criteria`→`criterion` ×2, `folds-test`→`fold-test`.
- **Governed prepositions (~11):** `in test set`→`on the test set`, `focused in`→`on`,
  `return of investment`→`on`, `based their proposals in`→`on`, `associated of`→`with`,
  `independently on`→`regardless of`.
- **Determiners (~15):** `this`→`these` ×5, `such model`→`such a model`, `other`→`another`.
- **Possessive apostrophes (5):** `result's`→`results'`, `chapter`→`chapter's`,
  `patients`→`patient's`, `performers proprosals`→`performers' proposals`.
- **`neither`→`nor` ×2**, `his`→`their` (pronoun), `Are`→`are`.
- **A repeated *phrase*:** "What are the **are the** main approaches". My doubled-word rule
  matched only a repeated single token (`the the`), never a repeated bigram.
- **A dead heading:** an empty `\section{Contribution}`, deleted.
- **Contractions** removed for register: `doesn't`→`do not`, `it's`→`its`.

## 5. What I caught that the other pass did not

For balance — the 157 overlapping fixes aside, these were mine alone:

- **All 177 British/American normalisations.** `main` never addressed spelling variety; it is
  still `tumor` 91 / `tumour` 232 there. It also *introduced* American forms while fixing
  misspellings (`standarized`→`standardized`).
- **14 `even if` → `even though`.** `main` changed none of them. This was the single clearest
  grammatical signature in the thesis and the other pass missed it entirely.
- **7 comma splices**, of which `main` fixed none — it fixed the *dropped subject* at
  `Introduction:48` ("project, is a research project" → "project, it is a research project")
  but left the splice intact. I re-applied the semicolon after the merge.
- **The dropped dummy subject at `Methodology:141`** ("Nevertheless, is worth noting") and the
  `kind/type of` + plural set.
- **The whole Pass 3 analysis**: sentence-length distribution, the 88 over-45-word proposals,
  the 28 `actually` calques (`main` fixed none), the 27 vague closers.

---

## 6. How the merge was done

Both branches edited the same lines in all 7 shared chapters, so a hand-resolved merge would
have meant ~200 conflict hunks. Instead:

1. `git merge --no-ff main`, then **took `main`'s version wholesale** for all 7 conflicted
   chapters. This preserves every one of your content rewrites byte-for-byte.
   `Results.tex` and `Titleback.tex` are identical between base and `main`, so my versions
   merged cleanly.
2. **Replayed my Pass 1 and Pass 2 rule sets** on top of `main`'s text — they are deterministic,
   so this reproduces my proofreading against their content. 230 Pass-1 + 31 Pass-2 changes
   re-applied.
3. **Triaged every non-firing rule by error signature**, not by anchor text — asking "is the
   error still present?" rather than "did the anchor still match?". 22 of 23 non-firing Pass-2
   rules were non-firing because `main` had already fixed that error. One was a real gap
   (the `Introduction:48` comma splice), and was applied by hand.
4. Added the two Pass-1 stragglers to `rules_pass1.py` so they replay rather than being lost.

### Fixes applied during the merge

| what | why |
|---|---|
| `Introduction:48` comma splice → semicolon | `main` fixed the subject but left the splice |
| 12 supplementary British spellings | see below |
| `hole`→`whole` ×3 | `main` fixed 1 of 4; leaving 3 would be incoherent |
| `even if 48 where available` → `even though 48 were available` | see below |

**The 12 supplementary British fixes** are a real gap in my *original* Pass 1: my rules were
case-sensitive, so **capitalised** American forms never matched — `Optimization` in a
`\section{}`, `Standardized` and `Generalization` in captions, `Visualizations` in an `\item`,
`Computerized` in two headings and two sentences — plus `recognizes`, `optimizer`, `penalizes` ×2,
which were not in my whitelist at all.

Three residual American forms were **deliberately left**, and should stay:
`\label{fig:tumor_type_comparison}` (a label), `Largest connected component of tumor` (a tabular
cell), and *Philips Advanced Visualization Workspace* (a product name). `Normalized Surface Dice`
is likewise untouched — that is the NSD metric name. `center` (5, all HU-window or
`center-patches` technical usage) is left as before.

**A coverage gap both passes had:** `Experimental-Framework:634` carries a `\footnote{}` nested
inside a `tabular`. My masker protects tabular contents wholesale, so that footnote was invisible
to all three of my passes — and it contained two errors: "even if 48 **where** available". Fixed.
Worth knowing that prose inside floats-within-tables is a blind spot for this method.

## 7. Two of your changes worth confirming — they are content, not proofreading

I took both, but they are substantive claims I cannot verify:

1. **`Methodology`: `isotropic` → `anisotropic`** — a semantic flip on a technical claim.
2. **`Analysis`, figure caption:** "an abnormal amount of non-Hypoenhancing cases … could led us
   think that there was a higher proportion of rarer and therefore [harder] tumors … the
   methodology of the analysis has significant flaws" was rewritten to "a lower than average
   contrast between parenchyma and tumor … only indicative, as contrast is heavily influenced by
   acquisition timing and contrast-phase variations." The original conceded a methodological
   flaw; the replacement attributes the effect to acquisition timing instead. Different claim.

Also folded in from `537ba33`: the four `notebooks/*.ipynb`, `setup.py` and the dead
`analysis-figures-draft.tex` deleted, and `Licencia.tex` completed — the `Área de XXXX`
placeholder I flagged in `report.md` §5.4 is now filled, with the Spanish verb agreement
corrected to the singular (`Informa`, `autoriza`, `expide y firma`).

## 8. Verification after merge

- `latexmk -pdf main.tex` → exit 0, **0 LaTeX errors**.
- Every `\cite`, `\label`, `\ref`, `$`, `\begin`, `\end` and `\includegraphics` count is
  **identical to `main`'s**, so the replay altered no citation, label, math or environment.
- `pretend`, `spacial`, `hole`, `stablish`, `a=s` → **0** (main's fixes survived the replay).
- `even though` → **14**, `even if` → **2** (both genuinely hypothetical; mine survived).
- Residual American spellings in prose → **0** apart from the four deliberate exceptions above.
- Spell-check on the merged tree introduces only 3 new unknown tokens versus my branch:
  `conflictive` (main's wording; my Pass 3 proposed `conflicting`), `eq`, and `performers'`.
