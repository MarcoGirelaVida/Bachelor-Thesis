# Pass 3 — stylistic review (proposals only; nothing applied)

> **Superseded in emphasis.** This document reads "stylistic" as *sentence length*, which turned
> out to be the least important axis: the thesis sits at a mean of 21.8 words, normal for academic
> prose. The unidiomatic, convoluted and informal prose — Spanish phrase structure, second-person
> address, conversational register — is in **`idiom-register-review.md`**, which is the one to
> work from. §1.3's 88 split proposals below remain valid but are the *lowest* priority.

No file was edited in this pass. Each item is numbered so you can accept or reject it
individually.

**Conventions.** Sentences are quoted as prose, with math, citations and cross-references
elided (they sit inside `$…$`, `\cite{}`, `\ref{}` and never affect where a sentence should
be split). Proposed rewrites use `…` for unchanged runs of text. Every item carries
`file:line`, where the line is the first line of the paragraph containing the sentence.

**What counts as a sentence.** Headings (`\chapter`, `\section`, `\paragraph` titles) are
excluded — they are not sentences and would drag the mean down. Figure and table **captions
are included**: they are prose the examiner reads, and several are long enough to flag.
Decimals (`0.64`), `et al.`, `e.g.`, `i.e.`, `Fig.`, `vs.` and friends are masked before
splitting, so they do not create phantom sentence boundaries.

---

## 1. Sentence length

### 1.1 Distribution per chapter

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
| **whole thesis** | **1796** | **21.8** | **20** | **39** | **87** | **251** | **41** |

Bands: 15 sentences over 60 words, 26 in 51–60, 47 in 46–50, 163 in 36–45.

### 1.2 The headline finding: this is not the problem the brief expected

The brief predicted Spanish comma-chained clause architecture carried into English — a
reference corpus with **212 sentences over 45 words and one of 191**. The thesis does not
look like that. It has **88 sentences over 45 words and a maximum of 87**, on a mean of 21.8
and a median of 20. Those are normal academic-prose numbers; 20–25 is the usual target band.

So the ranking of this pass changes. Sentence length is a real but *contained* problem —
88 sentences worth fixing, concentrated in a few identifiable places — and it is **not** the
largest stylistic issue in the document. The two that outrank it on volume are the
`actually` calque (28 instances, §5) and the vague `etc.` / `…)` closer (27 instances, §4).
I have kept sentence length first because you asked for it first, but I would spend your
editing time in the order §5 → §4 → §1.

Two structural observations worth more than any individual split:

- **`Results` is the best-written chapter and `Methodology` the loosest.** Results has a
  median of 17 and *no* sentence over 50 words; Methodology has 78 over 35 and 13 over 50.
  The long sentences cluster where the author is reasoning aloud about *why* a choice was
  made, not where he is reporting what happened.
- **Length is not correlated with lateness.** Conclusions and Results — written last, under
  the most time pressure — are the two tightest chapters. The looseness sits in Methodology
  and Experimental-Framework, the two longest and most discursive chapters. This contradicts
  the "later chapters are worse" hypothesis; see the density table in `report.md`.

### 1.3 Proposals — sentences over 45 words

These 88 are the ones where a split genuinely helps. The 163 sentences in the 36–45 band are
listed separately in §1.4; most of those read fine and I do not recommend touching them
wholesale.

**1. `Experimental-Framework:284` (87 w) — the longest in the thesis.**
> Spanish law is consistent with this: the seventeenth additional provision … governs the reuse of health data for research and treats irreversibly anonymised data accordingly, and the Agencia Española de Protección de Datos draws the same line … : only the former removes the reasonable likelihood of re-identification, and only the former therefore takes the data out of the regulation's reach.

Split into three at the two `and`-joints:
> Spanish law is consistent with this. The seventeenth additional provision … governs the reuse of health data for research and treats irreversibly anonymised data accordingly. The Agencia Española de Protección de Datos draws the same line between anonymisation and pseudonymisation in its published guidance: only the former removes the reasonable likelihood of re-identification, and only the former therefore takes the data out of the regulation's reach.

*Reason: three independent legal claims chained by `and`; each needs its own sentence to be citable.*

**2. `Methodology:1108` (75 w).** Split after the parenthesis:
> … but the context (sliding-window) spread is essentially useless (it reflects the magnitude of the logits in confident interiors rather than proximity to a decision boundary). **As a consequence, naively averaging** all signals into one "focus" score is worse than the best individual signal, because the useless channel dilutes the good ones.

*Reason: `and, as a consequence,` after a long parenthesis loses the thread; the consequence deserves its own sentence.*

**3. `Methodology:161` (71 w).** This one is also a comma splice and has a subject–verb error:
> There is no rule a priori to know which approach is better. **It depends on** how smoothly the real tissue evolves, how much information we are trying to recover and — where the tissue evolves smoothly — which interpolation method is more accurate. Answering those questions **requires** a deep understanding of the anatomy and the physics of the CT scanner, and even then the answer would probably not be satisfactory.

*Reason: splice after `better`; `how much information are we trying to recover` is an embedded question in main-clause order; `Answering those questions require` → `requires`.*

**4. `State-of-the-Art:308` (70 w).** A three-part list of what nn-U-Net does. Recast as a lead-in plus list:
> From a dataset fingerprint (image sizes, voxel spacings, intensity distributions, class ratios) it does three things. It derives by rule the parameters that can be computed (target spacing, patch size, batch size, network depth, normalisation scheme). It keeps fixed those found robust across all datasets (loss, optimiser, learning-rate schedule, augmentation suite). And it settles empirically the few that cannot be predicted …

*Reason: three parallel verbs each carrying a parenthetical list; the reader loses the subject by the third.*

**5. `Methodology:263` (69 w).** Contains a typo (`a=s`) — flagged separately as a Pass 1 miss.
> However, finding proper pretrained weights is usually quite difficult, **as** the architecture used to train the model should match ours completely or almost completely, both in the number of layers and in the number of channels per layer. Otherwise the weights will not be compatible with our model, or will require so much fine-tuning that they stop being useful.

**6. `Introduction:13` (68 w).** Already well-structured with semicolons; split before the third clause:
> … in surgery, the surgeon needs to know in advance how the tumour relates to surrounding vasculature and organs to avoid critical complications; in chemotherapy, oncologists rely on accurate tumour volume to adjust dosing. **In radiotherapy, knowing** the exact location and boundaries of the tumour is essential to direct radiation precisely while minimising damage to healthy surrounding tissue.

**7. `Background-Literature:133` (67 w).**
> Both the pancreas and the surrounding structures are soft tissues compressed against each other, and some of them undergo common size and position changes due to normal physiological processes (digestion, breathing) or pathologies such as pancreatitis. **Pancreatitis can increase** the size of the pancreas by up to 1 cm in diameter at the head or tail — a significant value given that the average diameters are 2.2 and 2.1 cm respectively.

*Reason: the trailing `which is a significant value taking into account that…` is a second thought bolted on with a relative pronoun.*

**8. `Background-Literature:351` (66 w).**
> In the case of surgery, it is crucial to know in advance the exact location and size of the tumour and its relationship with nearby structures. Only then can the surgery be planned (should the patient receive prior chemotherapy? where should we cut? what should we remove? what should we preserve?), **which increases** the chances of a successful operation and reduces the risk of complications.

*Reason: also fixes `where should we to cut`.*

**9. `Analysis:367` (66 w).**
> Having a slightly unbalanced and harder test set, even though not representative of the underlying distribution, might be a valid and even positive evaluation strategy. **It is valid as long as** we conceive it as evaluating the model's behaviour against a subset of harder unknown cases drawn from the same distribution — a worst-case scenario — rather than as a simulation of the real distribution, as usual test sets are.

**10. `State-of-the-Art:6` (64 w).** Also has three grammar slips (`how the frontier looks like`, `we decide were`, `what does the people who have previously done`):
> Once we understand what the frontier of the problem looks like, and once we decide **where** in that frontier we want to attack (the hypothesis and proposals), we want to understand the landscape of that specific proposal. **What have people done** previously in that regard — techniques, experiments, results, metrics?

**11. `Methodology:469` (63 w).**
> Our hypothesis was that the bottleneck of the whole pipeline is a single small, hard class. **A loss that redistributes its attention** towards the hard voxels (Top-K), or towards the hard cases and the error type that hurts us most (Focal Tversky), should therefore improve the tumour metrics without harming the remaining classes, which are easy enough to be learnt anyway.

**12. `Methodology:1180` (63 w).**
> This experiment is as much about a negative result being informative as about squeezing out performance. **If the learned combination barely beats** the single best signal, that tells us the signals are redundant and that one should simply ship the best single map — a cleaner conclusion than an ad-hoc weighted average, and the principled replacement for the hand-tuned "focus" score of Experiment 1.

**13. `Experimental-Framework:1125` (62 w).**
> It is a modest footprint for a deep-learning project; the scale that makes headlines belongs to foundation-model pretraining, three or four orders of magnitude above this. **It is not nothing, though, and** the largest single lever on it turned out to be the same one that improved the results: fine-tuning from a published checkpoint needs fewer epochs than training from scratch (Section …).

**14. `Methodology:503` (62 w).**
> During his experiments, … used patient early-stopping criteria, which is a common approach. **For deep learning specifically, however,** a fixed number of epochs — combined with an annealed scheduler that reduces the learning rate to a very low value, and followed by selecting the checkpoint with the best validation metrics — usually provides better results and mostly guarantees convergence with the given resources.

*Reason: also fixes the dangling `and afterward select`, which has no parallel subject.*

**15. `Analysis:367` (61 w).**
> This is especially relevant in the context of pancreatic cancer, where sensitivity (performing decently even in the most difficult cases) matters far more than precision. **A highly sensitive model can** perform reliable screenings without supervision, which would save radiologists a great deal of time — the main goal — leaving the extra time for refining the segmentation when a treatment such as surgery requires it.

**16. `Conclusions-Discussion:29` (60 w).**
> We achieved a held-out error-detection AUROC of … (up to … when the signal is scored against tumour error specifically). **Simply by having a radiologist revise** the most uncertain voxels of each case, the foreground Dice rises from … to …, and the mean tumour Dice alone from … to above … — which, given the characteristics of the Dice metric discussed above, is effectively a perfect segmentation.

**17. `Background-Literature:178` (59 w).** This is a definition list rendered as running text. It should be a `description` list or table, not a sentence — the three resectability stages each deserve their own item. *Reason: structural, not stylistic; splitting the prose will not fix it.*

**18. `Experimental-Framework:718` (59 w).**
> Having *more* GPUs, even with the same V-RAM, can also lead to unfair comparisons. **Even though it does not let us** use bigger patches or neural networks, it does allow bigger batch sizes: we can compute the gradients of X forward passes on each GPU and then average the results, producing a 2X batch-size gradient.

**19. `State-of-the-Art:288` (58 w).**
> Its evidence is Figure …, and it repays a close look. **That same plain U-Net, automatically configured, entered** segmentation tasks across public datasets from international competitions, placing first or near-first in almost all of them — against fields that in some cases exceeded three hundred entries, and against methods that held the state of the art on those benchmarks.

**20. `Introduction:37` (57 w).** This is the thesis's main-objective statement, so it is worth splitting for emphasis:
> The main objective of this project is to present a multi-label (pancreas, pancreatic tumours, veins and arteries) deep-learning segmentation pipeline for abdominal CT volumes. **It should lead to a hybrid interface** capable of combining the expertise of the human with the speed of the machine, improving segmentation accuracy per unit of time.

**21. `Background-Literature:351` (57 w).**
> The main caveat of this treatment is that radiation does not distinguish between healthy and neoplastic (cancerous) cells. **A single directional beam would therefore be extremely harmful; instead,** many smaller beams from different directions are used to converge on the tumour and minimise the exposure of healthy tissue (see Figure … ).

*Reason: also fixes the comma splice at `therefore using … would be extremely harmful, instead many smaller beams`.*

**22. `Methodology:564` (57 w).**
> The most common way of building an ensemble is precisely by using the resulting models from k-fold cross-validation. **Cross-validation already produces k models,** each trained on a different subset of the data, so they do not necessarily produce the same outputs, **nor do they know** the same things (even though they are trained with the same settings).

*Reason: also fixes `neither they know` (needs inversion after `nor`).*

**23. `Methodology:569` (57 w).**
> As we mentioned in the loss-function section, much of the degradation in boundary metrics such as HD comes from false-positive islands far away from the real tumour or pancreas. **Those kinds of island are likely** to belong to the first type of error discussed: spurious, rather than driven by anatomical understanding.

**24. `Analysis:154` (57 w).**
> The mean is still what is reported and compared, because it is what the challenge and the prior literature use, and because it is the statistic sensitive to the failures we care about clinically. **It should be read, however,** as a mean that a handful of cases dominate, not as a description of typical performance.

**25. `Experimental-Framework:318` (56 w).**
> The reference implementation used both by the challenge and here … instead weights every surface element by its own area, which is how the sums below should be read. **The distinction matters on anisotropic voxel grids,** where a surface element normal to the axial direction can cover several times the area of one parallel to it.

**26. `State-of-the-Art:558` (55 w).**
> The approach of this thesis follows from them directly. **Take nn-U-Net with the residual-encoder architecture** as a fixed, well-configured substrate, and spend the available compute on adapting its configuration to this dataset — guided by what the PANTHER winner changed and by what this dataset's own peculiarities suggest — rather than on searching for a better network.

**27. `Experimental-Framework:582` (55 w).**
> The five are kept rather than reduced to overlap plus a distance because they fail in different directions. **DSC and NSD disagree when a structure is small;** MASD and HD disagree when an error is concentrated rather than spread; and VolRMSE is the only one that sees a bias in the predicted amount of tissue.

**28. `Experimental-Framework:771` (55 w).**
> When two configurations differ that little and their scores differ by about one Dice point, the bookkeeping stops being an administrative detail and becomes part of the method. **An experiment whose exact configuration cannot be recovered** afterwards cannot be compared, and therefore cannot be used as evidence.

**29. `Methodology:581` (55 w).**
> They found an interesting trade-off between two families of metrics. **The models trained with the heavily regularising DA5ord0 scheme** (nearest-neighbour interpolation) obtained by far the best boundary precision, while those trained with the standard DA5 and DA5Segord0 schemes obtained the best volumetric overlap (Dice and surface Dice) and average boundary results.

**30. `Analysis:655` (55 w).**
> Two factors of Table … are not resolved above and remain open. **The tumour-oversampling variant never obtained an allocation** (Section …). **The field-of-view variants were compared** on DS001–DS003 under one recipe only, so DS004's adoption rests on the DS001-to-DS002 trend plus its volume reduction, rather than on a controlled four-way contrast (Section …).

**31. `State-of-the-Art:34` (54 w).** Also contains `were they found` → `where they found` and `when the were reproduced` → `when they were reproduced`:
> This approach is mainly motivated by the … paper, **where** they found that most claims of performance gains in the literature were not reproducible. **Where they were reproducible,** the gains were usually due to external factors such as unfair comparisons, and when **they** were reproduced in a standardised setting those gains were usually non-existent.

**32. `Methodology:735` (54 w).** Has a doubled `why instead why`:
> After seeing the dataset's characteristics, we hypothesised that, instead of using a single type of model (isotropic or median spacing), we could train both. **At inference we would then select** the most appropriate model for the input volume's spacing, benefiting from the better-suited model in each case.

**33. `Introduction:29` (53 w).** Also `have` → `has` (subject is `providing any mechanism`):
> In that context, we consider that providing any mechanism that speeds up the radiologist's correction, rather than the initial segmentation, **has** a potentially higher return on investment. **Pancreatic tumour segmentation accuracy is somewhat saturated** — the best models rarely perform more than 10 % above the accepted baselines — while the proposed line is fairly unexplored.

**34. `Background-Literature:133` (53 w).** Missing sentence boundary before `in a computerized tomography`:
> The pancreas is a relatively small organ (around 15 cm long, 6 cm wide and 3 cm thick), and the tumours are even smaller (the average tumour size for pancreatic cancer is around 2 cm). **In a CT volume the pancreas occupies** on average 0.5 % of the volume, while the tumour usually accounts for less than 0.1 %.

**35. `Experimental-Framework:318` (53 w).** Split at the colon; the notation glossary should arguably be a `description` list:
> The definitions below are those of the PANTHER challenge report …, transcribed into the notation used throughout this thesis. **… and … denote** the ground-truth and predicted voxel sets; … and … their surfaces; … the size of a set (a volume for a mask, an area for a surface); and … the distance from a point to a surface.

**36. `State-of-the-Art:55` (52 w).**
> Although the modality is MRI rather than our CT, the findings are entirely applicable to our case. **The tumour is the same structure** with the same clinical meaning and, as the next paragraphs show, several of the top entries were pretrained on CT and based their proposals on the CT segmentation literature.

*Reason: also fixes `Although being MRI modality` (dangling) and `based their proposals in` → `on`.*

**37. `Experimental-Framework:903` (52 w).**
> The immediate benefit of the tracker is the run table (Figure …), which turns the whole campaign into a single sortable spreadsheet. **Any logged parameter or metric can be added** as a column and used as the sort key, so ranking every run by test Dice is one click rather than a script.

**38. `Methodology:440` (52 w).** Ends in a colon introducing a list, so the split is clean:
> Although this default loss function does take the imbalanced nature of medical segmentation problems into account, and is expected to behave properly, we hypothesised that a loss function adapted to our specific problem might do better. **Two problems in particular motivated this hypothesis:**

**39. `Conclusions-Discussion:100` (52 w).**
> But there is a small chance of finding something interesting. **An ideal finding would be something like** "the network tends to show behaviour X specifically in the cases where it fails most", which might help us make more informed training adaptations and so obtain better segmentation results.

**40. `Methodology:607` (51 w).**
> Instead, we decided to combine our two spacing-based groups. **Even though both perform similarly on their own,** a different spacing provides a different view of the data and therefore a different understanding of the problem — which is exactly what we are looking for in a heterogeneous ensemble.

**41. `Methodology:683` (51 w).**
> While analysing the dataset case by case, in order to answer from a theoretical standpoint which spacing was better (isotropic or median), we found an interesting property. **Plenty of cases were almost or completely isotropic,** while others were clearly anisotropic.

**42. `Introduction:7` (50 w).** Missing full stop before `For reference`:
> Surgical intervention (in combination with chemotherapy or radiotherapy), when possible, is quite effective, yielding a 5-year survival rate of 43 % under modern procedures. **For reference, the average 5-year survival rate** after a major hip fracture for an individual over 70 — the median age of incidence of pancreatic cancer — is roughly 20 %.

**43. `Background-Literature:287` (50 w).**
> This density, in combination with the anatomical localisation, is the main information the radiologist uses to determine the structure associated with each region of the image. **The problem is that, most of the time,** the valuable information in these values is concentrated in a small range of HU.

**44. `State-of-the-Art:217` (50 w).**
> Agreement of both kinds collapses on the same cases: when a tumour is hard to see, the readers disagree with each other as much as the model disagrees with them. **On the poor-visibility group the model even agrees** with the readers slightly better than they agree with one another.

*Reason: also removes the `actually` calque (§5).*

**45. `Experimental-Framework:736` (50 w).** Also `on the other side` → `on the other hand`:
> To set certain parameters manually you can use the plans and config YAML files, which are specifically designed for that. **For results management, on the other hand, it provides** multiple JSON files and artefacts after every run, which can easily be integrated into dashboards such as MLflow or W&B.

**46. `Methodology:600` (50 w).** A bare enumeration; make it a list rather than a sentence:
> We tested this on eight different configurations: median spacing with the default augmentation on both ResEnc-L and ResEnc-M; the three DA5 resampling variants (DA5, DA5ord0, DA5Segord0) on median spacing; the 3× tumour-oversampling variant; isotropic spacing with DA5 and warmup; and a model trained from scratch.

*Reason: semicolons between items are enough — the items already contain commas.*

**47. `Methodology:769` (50 w).**
> We first give the common background: what uncertainty means and how it can be estimated. **We then explain how an uncertainty map is even evaluated,** which is far less obvious than evaluating a segmentation. **Only then do we describe** the concrete experiments, each building on what the previous one taught us.

**48. `Analysis:198` (50 w).**
> Part of that is arithmetic: a fixed boundary error costs a small object proportionally more Dice. **But not all of it is.** The three worst cases have ground-truth volumes of …, … and … ml, and in two of them the model predicts more tumour than exists, so it is not merely missing them.

**49. `Analysis:683` (50 w).**
> Figure … shows, for a single slice, why this framing is reasonable in the first place. **The predictive-entropy map lights up** as thin haloes around every contour — the aleatoric, boundary component — and, more usefully, as a bright blob exactly over the tumour region where the prediction and the ground truth disagree.

**50. `Conclusions-Discussion:63` (50 w).** The clearest case in the thesis for a rewrite rather than a split; the parenthetical aside `(100 % if we judge … but what I actually meant by …)` breaks the sentence in half before it starts:
> …: 90 %. **We did not reach the target of …. During the development of this thesis, however, we learnt that** for tumour segmentation in CT a Dice of … corresponds, in practice, to what we would perceive as a much higher value in other metrics and tasks.

*Reason: also removes the first-person aside, which is out of register for an objectives-assessment list.*

**51. `Background-Literature:238` (49 w).**
> Our pipeline is based on CT scans — they are the input of our model — so it is worth going into some detail about the technique. **These concepts are crucial for understanding** the dataset, the preprocessing techniques and the analysis of the results.

**52. `State-of-the-Art:32` (49 w).**
> Instead of the traditional systematic literature review performed with keyword searches, we opted for a more pragmatic approach: a "reverse exploration" of the field. **We started with the winners** of the most relevant competitions on the problem, together with standardised references such as studies replicating the same methods under standardised settings.

*Reason: also replaces the trailing `...)` (§4).*

**53. `State-of-the-Art:250` (49 w).**
> A third study reaches the same place from the detection side. **The PANORAMA winner ran a radiologist-guided review** of its own failures and found them concentrated in cystic lesions mistaken for tumour and in lesions with poorly defined margins — again, the two categories a human reader also finds hardest.

**54. `Experimental-Framework:753` (49 w).** Also `stablish` → `establish` (Pass 1 miss):
> Where there is no manual input, **establish** a policy for assigning computational resources. **Prioritise nodes with more CPU** for augmentation-intensive runs, limit the use of low-VRAM nodes for training jobs, assign less powerful nodes to inference, and restrict GPU use for validation jobs.

**55. `Experimental-Framework:991` (49 w).** The relative clause has no head to attach to (`a prompt … that, when trying to learn a new topic, the LLM would act`):
> We developed a prompt called "socratic interlocutor" for the LLMs. **When we were trying to learn a new topic, the LLM would act** as a passive interlocutor, asking questions that help the user derive what they are trying to learn instead of providing the information directly.

**56. `Methodology:528` (49 w).**
> Comparing the training loss and the validation metrics as training progressed, we saw that the two behaved similarly. **In some cases the training loss was still decreasing** while the validation metrics had already stabilised, but in no case did we see a clear divergence between the two.

*Reason: also fixes `in no case we saw` (needs inversion).*

**57. `Methodology:672` (49 w).**
> In a cross-fold ensemble, every case of the training set was part of the training data of at least one member. **Computing any metric on the validation folds therefore makes no sense:** some of the models forming the ensemble were trained on that data, so the result leaks.

**58. `Methodology:939` (49 w).**
> We deliberately keep both, because they fail in opposite ways, as Figure … makes explicit. **A voxel where all members are confidently wrong** has low disagreement — they all agree — but the mistake is real, whereas a voxel on a fuzzy boundary has high entropy but is not necessarily an error.

**59. `Methodology:1128` (49 w).**
> Because the two families differ only in the spacing assumption, this term isolates a very interpretable question: how much does the answer depend on the resolution at which the network sees the data? **It is precisely the mixture-of-experts intuition** from the ensembles section, reused here as an uncertainty source.

**60. `Results:919` (49 w).**
> In absolute terms the ensemble's mean and median sit just under the … at which three radiologists agree with each other on this structure (Section …). **The pancreas' … sits well under the …** reachable with thousands of annotated cases, so the two classes are at very different distances from their respective ceilings.

**61. `Titleback:15` (48 w) — the abstract.** A bare list of twelve items in one sentence. Worth splitting because it is the first prose an examiner reads:
> Building on the nnU-Net framework, we explored multiple domain-specific improvements to the segmentation pipeline. **These covered preprocessing** (field-of-view cropping, voxel spacing and patch-size optimisation, region-of-interest oversampling, data augmentation), **training** (pretraining and fine-tuning, loss functions, checkpoint selection) **and inference** (ensembling strategies, model routing, largest-connected-component post-processing, test-time augmentation).

*Reason: grouping the twelve items into three pipeline stages makes the contribution legible at a glance instead of reading as an undifferentiated list.*

**62. `State-of-the-Art:38` (48 w).** The parenthesis is a whole sentence inside a sentence:
> Usually those are a compilation of the best practices in the field plus a minor original contribution, and are therefore a good representation of the state of the art. **Go to the references of those papers** and read the literature they cite as relevant to their methods.

**63. `State-of-the-Art:170` (48 w).**
> On the NIH-PCT public dataset the same model scores only …, and the authors attribute the gap not to the model but to the reference. **Those segmentations were produced by a medical student** and subsequently reviewed by a radiologist — a workflow they argue introduces delineation inaccuracies along subtle boundaries.

**64. `Experimental-Framework:284` (48 w).**
> Recital 26 of Regulation (EU) 2016/679 (GDPR) restricts the principles of data protection to information concerning an identified or identifiable natural person. **It states explicitly that they do not apply** to anonymous information — that is, information rendered anonymous in such a manner that the data subject is no longer identifiable.

**65. `Experimental-Framework:928` (48 w).**
> Beyond the final numbers, this view was mostly used as a monitoring tool while jobs were running. **Divergence, a collapsed learning-rate schedule or an anomalous epoch duration are visible immediately,** which allows a broken run to be cancelled before it consumes an entire day of GPU time.

**66. `Analysis:607` (48 w).**
> Trained from random initialisation, exactly as that work was, the selected recipe reaches … and the best from-scratch configuration of the whole study reaches …. **The resulting … to … tumour Dice is what the change** of framework and preprocessing is worth on its own, before any of the experiments of Chapter ….

**67. `Introduction:3` (47 w).**
> Pancreatic cancer — specifically its most common variant, PDAC (pancreatic ductal adenocarcinoma) — does not stand out as one of the most prevalent types of cancer. **In Spain, for instance, it ranks 7th** with 10,248 cases in 2024, well below more prevalent malignancies such as colorectal (44,294 cases) or breast cancer (36,395 cases).

*Reason: also replaces the `concretely` calque (§5).*

**68. `Background-Literature:202` (47 w).** Two unrelated statements welded by a colon; the second belongs under the CT heading:
> In radiology, at least for the diagnosis of pancreatic cancer, there are four main imaging techniques. **[CT] This technique consists of an X-ray beam source** and a curved detector that both spin around the patient and move horizontally at the same time, acquiring multiple X-ray images from multiple slices of the body.

**69. `Background-Literature:202` (47 w).**
> It is the most commonly used imaging technique for pancreatic cancer diagnosis and staging — and the one used in our dataset. **This is due to its wide availability, speed** and ability to provide detailed images of the pancreas, tumour and surrounding structures at high spatial resolution (down to 0.400–0.500 mm).

*Reason: also fixes `spacial` → `spatial` and un-nests the mid-sentence parenthesis.*

**70. `State-of-the-Art:9` (47 w).**
> Note that, while the literature related to the proposal and the literature on the state of the art are usually tightly connected, that is not always the case. **A proposal can be novel and never attempted before, or old and considered "useless" in the field.**

*Reason: also replaces the trailing `...)` and fixes the comma splice inside the parenthesis.*

**71. `Experimental-Framework:760` (47 w).**
> These features might seem like quality-of-life add-ons, but some were methodologically crucial. **Using the raw SLURM `sbatch` command would send the job** to the first available node, whose GPU can range from a basic 8 GB Nvidia RTX 2080 to a 48 GB Nvidia Quadro 8000.

*Reason: also removes `an incredible`, which is out of register.*

**72. `Experimental-Framework:974` (47 w).**
> Second, the experiments are not independent: the result of one iteration decides the base configuration of the next. **This forces a mostly sequential ordering** of the factors studied in Chapter …, and explains why the ablations follow the order of the processing pipeline (preprocessing, architecture, optimisation, post-processing).

**73. `Methodology:518` (47 w).** Three clauses chained with bare commas:
> The validation metrics, at least in our case, are approximate. **Each iteration computes its metric using two randomly sampled patches** — not even a whole volume — and an epoch is an average of 250 such iterations, which is subject to randomness: easier patches, more already-seen ones, harder augmentations.

**74. `Methodology:562` (47 w).**
> Note that this is the same idea we use in test-time augmentation, applied in the other direction. **TTA joins the decisions of one model** over several views of the same input, while a model ensemble combines the decisions of several models over the same input.

**75. `Methodology:977` (47 w).** Already semicolon-separated; promote the semicolons to full stops:
> The same input is predicted several times under some perturbation. **The resulting softmax maps are reduced** into a consensus term (entropy of the mean, mostly aleatoric) and a disagreement term (spread across members, epistemic). **The resulting per-voxel map is then scored** against the model's own errors.

**76. `Results:49` (47 w).**
> The mean remains the basis of … and … and of the comparisons in the text, because it is what the challenge and the prior literature quote. **The median is there so that the reader can tell** a difference in the typical case from a difference in the tail.

**77. `Results:597` (47 w).**
> It is refuted. **The best checkpoint is ahead in four of five pairs** and significantly so in two; the one pair that favours the final checkpoint does so by … Dice; and on HD the best checkpoint is ahead in four of five, by margins of up to … mm.

**78. `Results:604` (47 w).**
> Four times the epochs does not substitute for pretraining: from-scratch … epochs lose to fine-tuned ones by … (Table …). **Within the fine-tuning regime, … epochs is enough:** the best epoch of the fine-tuned runs is scattered across the schedule, with a median around … and no drift towards the end.

**79. `Analysis:451` (47 w).**
> … sits at the cohort median on every axis, and its zoom shows what that means. **The lesion is found,** its outline follows the annotation around most of its circumference, and the prediction stops a voxel or two short of it almost everywhere (… ml predicted against … annotated).

*Reason: also removes the `concretely` calque (§5).*

**80. `Analysis:619` (47 w).**
> The worst case is not. **There the tumour is absent from the prediction entirely** and the gland itself is visibly incomplete, whereas the failure mode at the bottom of our own cohort (…) is a lesion that is found and under-segmented, with the gland and the vessels intact.

**81. `Introduction:21` (46 w).**
> This thesis is a direct follow-up to the research initiated by …, which arose from a collaboration with the Hospital Universitario Clínico San Cecilio (Granada, Spain). **The hospital provided a private dataset** of 116 CT scans of pancreatic cancer, annotated and segmented by expert radiologists.

**82. `Background-Literature:378` (46 w).**
> In the literature, this model of the segmentation problem is **referred to as** semantic segmentation, because it does not distinguish between different instances of the same class. **If there are two tumours in the same scan,** for example, they will be labelled with the same class label.

*Reason: also fixes `referred as` → `referred to as`.*

**83. `State-of-the-Art:452` (46 w).**
> The spread between the best and worst architecture is … mean Dice, which is large. **Almost all of it is accounted for by the two Transformer models** at the bottom, rather than by any fine distinction among the convolutional ones — the top five are separated by only ….

**84. `Methodology:165` (46 w).** Missing full stop before `Use the median spacing`; the last clause is an instruction, not a continuation:
> Letting nnU-Net decide is better than forcing an equal size, because it also takes into account the whole volume size (and therefore how much context we are covering), the V-RAM capacity and the batch size. **We therefore use the median spacing of the dataset and let nnU-Net decide the patch size.**

*Reason: also fixes `hole` → `whole` and the embedded question `how much context are we covering`.*

**85. `Methodology:762` (46 w).**
> It is not required by the PANTHER challenge and it does not change the submitted mask. **It is arguably the piece, though, that turns a segmentation model** into something a clinician can trust and supervise, so we considered it worth a dedicated family of experiments.

**86. `Methodology:1072` (46 w).**
> The individual fold models can be evaluated on their own validation split. **Any ensemble, however, reuses folds** that were trained on part of the training data, so evaluating an ensemble's uncertainty on training-derived cases would be optimistic — the same leakage argument already made for the ensembles.

**87. `Analysis:964` (46 w).**
> A per-class channel quadruples the maps to store and the entropies to compute. **For the one class it was designed to rescue, it does not help,** because the information that predicts a tumour error lives in the competition between classes, not within a tumour-versus-rest view.

**88. `Conclusions-Discussion:73` (46 w).**
> If that proves true, we could use them to ask the radiologist to quickly resolve those **conflicting** boundaries before the final segmentation. **The result would be closer to what the radiologist expects,** hopefully minimising or even removing the need for later corrections.

*Reason: also fixes the calque `comflictive` → `conflicting` (§5) and `the radiologist expected` → `what the radiologist expects`.*

### 1.4 The 36–45 word band (163 sentences)

I am **not** proposing rewrites for these individually, and I recommend you do not touch them
as a batch. At a mean of 21.8 and a median of 20, a 36–45 word sentence in this thesis is an
ordinary long-ish academic sentence, not a symptom; splitting all 163 would flatten the prose
rhythm and cost far more time than it returns. They are listed in
`proofread/band-36-45.md` with `file:line`, length and full text so you can scan them, and
**26** of them are worth a second look — those are the ones that chain four or more
comma-separated segments, three or more carrying their own finite verb, rather than simply
being long. They are marked `[chained]` in that file.

---

## 2. `at the same time` as a general-purpose connective — 9 instances

Genuine simultaneity (leave as is): `Methodology:22` ×2 ("rotation and scaling … are applied
at the same time"; "whose variance is at the same time sampled from"), `Results:277` ("was
testing spacing and a broken transfer at the same time"), `Experimental-Framework:605` ("we
test multiple factors at the same time").

**89. `Background-Literature:95`** — "chronic pancreatitis (which is at the same time highly
related to diabetes)" → **"which is *itself* highly related to diabetes"**. *Not simultaneity;
it means "in turn".*

**90. `Background-Literature:133`** — "almost as dense as the pancreas which at the same time
is almost as dense as the surrounding tissues" → **"which is *in turn* almost as dense as"**.
*A chain of comparisons, not two things happening together.*

**91. `Experimental-Framework:740`** — "This codebase was at the same time a fork of the
nnU-Net repository" → **"was *itself* a fork"**. *Means "in its own right".*

**92. `Methodology:267`** — "This pretrained weights were at the same time initialised with a
foundation model" → **"had *in turn* been initialised with"**. *Sequential, not simultaneous —
"in turn" also fixes the tense.*

**93. `Methodology:287`** — "stage 2 is the checkpoint, at the same time previously initialised
from the MultiTalentV2 weights" → **"which had *previously* been initialised from"**. *`at the
same time` and `previously` contradict each other in the same clause.*

---

## 3. Hedge stacking — 0 instances

No sentence in the thesis contains two or more of `maybe`, `probably`, `I think`, `I feel
like`, `I would say`, `kind of`, `somehow`, `more or less`, `I don't know`. The academic
register holds. Single hedges appear (`maybe` 6×, `probably` 11×), which is normal and
appropriate; nothing to propose.

The one register slip worth noting is not a hedge but a first-person aside:
`Conclusions-Discussion:63`, "100 % if we judge … but what I actually meant by …", handled
as item **50**.

---

## 4. Vague closers — 27 instances

`etc.` ×10, `...)` ×13, `…)` ×4. In a thesis these should be the actual enumeration or
nothing; a trailing ellipsis inside a parenthesis reads as "I ran out of examples".

**94–103. `etc.`** at `Introduction:11`, `Background-Literature:31`, `:122`,
`Methodology:80`, `:161`, `:165`, `:263`, `:569`, `Analysis:308`, `:367`.
Proposal: in each case either close the list (the sets are small and known — e.g.
`Background-Literature:31` "liver, gallbladder, kidneys, adrenal glands, etc." → name the
remaining one or two, or drop `etc.` and write "such as the liver, gallbladder, kidneys and
adrenal glands"), or replace with "among others" where the list is genuinely open.
`Analysis:367` also needs a full stop: "hyperparameters election etc. Are not (and should
never be) taken by the test results" is currently one sentence with a capitalised verb.

**104–120. Trailing `...)` / `…)`** at `Background-Literature:55` ×2, `:108`, `:125`, `:133`,
`:351`, `State-of-the-Art:6`, `:9`, `:32`, `Methodology:336`, `:518`, `:541`, `:557`, `:569`,
`Conclusions-Discussion:34`, `:110`.
Proposal: delete the ellipsis and close the parenthesis. In every one of these the list is
already representative and the ellipsis adds nothing —
e.g. `Methodology:557` "depending on their performance...)" → "depending on their
performance)". Two cases carry real information and should be completed instead:
`Methodology:336` "(batch size, momentum, weight decay, number of epochs...)" — name the full
set, since the argument depends on which heuristics were tuned; and `Methodology:541`
"(one pancreas, one tumour...)" → "(one pancreas, one tumour, one portal vein)".

---

## 5. False friends and calques — 41 instances

This is the highest-volume stylistic item in the thesis and the cheapest to fix.

**121–148. `actually` — 28 instances.** Used in the Spanish sense of *actualmente*
("currently") or as a filler where English wants *in fact* / *really* / nothing at all. It is
almost never doing work. Recommended treatment, in order of frequency:

- **Delete it** (most cases): `Introduction:29` "any mechanism that actually speeds up",
  `Methodology:605` "worth noting that actually, the two folds experiments",
  `Methodology:676` "whether using test time augmentation was actually beneficial",
  `Methodology:22` ×3 ("Actually, rotation and scaling"; "Note that actually the probability
  is"; "is actually 0.25 per sample").
- **→ *in fact*** where a genuine correction of expectation is meant:
  `Background-Literature:343` ×2, `State-of-the-Art:217`, `:288`, `:324`.
- **→ *really* / *in practice*** where it contrasts appearance with reality:
  `Methodology:72` "more anisotropic nature than it actually has", `:74` "less anatomical
  context than it actually does", `:146` "what we actually need is".
- `Methodology:567` "because of actually understanding of all of them" is ungrammatical
  regardless → **"because they genuinely understand all of them"**.

**149–151. `concretely` (3)** — `Introduction:3`, `Experimental-Framework:985`, `Analysis:451`.
Calque of *concretamente*. → **`specifically`** (`Introduction:3`, `Experimental-Framework:985`)
or **`in concrete terms` / delete** (`Analysis:451`, where "shows what that means concretely"
is better as "shows what that means").

**152. `effectivity` — `Introduction:49`.** Not standard English. → **`effectiveness`**.

**153. `quantificator` — `Titleback:17` (the abstract).** → **`quantifier`**, or better, recast:
"we formulated a voxel-level uncertainty **quantification method**". Worth fixing first — it is
in the abstract.

**154. `planification` — `Introduction:56`.** Calque of *planificación*. → **`planning`**.

**155. `orientative` — `Background-Literature:256`, `Analysis:308`.** Calque of *orientativo*.
→ **`indicative`** ("an indicative range of HU values").

**156. `equitative` — `Experimental-Framework:712`.** Calque of *equitativo*. → **`equitable`**
("the equitable use of computational resources") or **`fair`**.

**157. `continuist` — `Experimental-Framework:728`.** Calque of *continuista*. → recast:
"Because the project was a **continuation of earlier work**, the codebase was never developed
from scratch".

**158. `sensible` — `Experimental-Framework:732`.** Here the English *sensible* ("reasonable")
is actually what is meant — "seemed like the only sensible approach" — so this one is
**correct**; flagged only because it is on the watch list. No change.

**159. `trasference` — `Conclusions-Discussion:36`.** → **`transfer`** ("improve the knowledge
transfer between radiologist and machine").

**160. `comflictive` — `Conclusions-Discussion:73`.** → **`conflicting`**. Also covered by item 88.

---

## 6. Left-dislocation with resumptive pronoun — 2 genuine instances

Three of the five regex hits are correct English (`Experimental-Framework:652`,
`Results:785`, `Conclusions-Discussion:36` are subordinate clauses, not dislocations).

**161. `Background-Literature:341`** — "we can see that *they are meaningless and therefore
useless*, they are just a huge 3D matrix of density values" → drop the resumptive clause:
**"we can see that they are meaningless and therefore useless on their own: just a huge 3D
matrix of density values …"**

**162. `State-of-the-Art:536`** — "It won PANTHER, it is the backbone of the large majority of
that challenge's entries, it is the PANORAMA baseline that all but three teams failed to
beat" → three resumptive `it is` clauses in a row. Propose:
**"It won PANTHER, it is the backbone of the large majority of that challenge's entries, and
it is the PANORAMA baseline that all but three teams failed to beat."** The triple repetition
is deliberate rhetoric and works; it only needs the final `and` to stop being a comma splice.

---

## 7. Nominalisation and passive overuse

Deliberately light. The passive is correct register in `Methodology` and
`Experimental-Framework`, and I am not proposing de-passivising them.

Two places where the agent is genuinely obscured and it matters:

**163. `Background-Literature:55`** — "there have been observed and categorised some patterns
of abnormal cell growth". The existential passive hides who did the observing, in a sentence
that is making a claim about the medical literature. → **"Researchers have observed and
categorised several patterns of abnormal cell growth"** (or name the source).

**164. `Methodology:491`** — "the addition of adjacent structures labels is done to speed up
the training". Double nominalisation (`addition … is done`). → **"we add the adjacent-structure
labels to speed up training"**, which also matches the first-person voice used elsewhere in the
chapter.

One register note, not a proposal: the thesis switches between `we` (dominant) and `I`
(`Analysis:311` "I analysed case by case", `Conclusions-Discussion:63` "what I actually
meant"). Worth normalising to `we` before submission, but that is an editorial decision
rather than a style error, so I have not enumerated the instances.
