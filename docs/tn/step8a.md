# Step 8A: what caps recall, and does a non-contrastive objective fix composition?

Branch tn-step8 (code through 46d0994). User decision (2026-12-02): run the 8A plan.
- Error breakdown first.
- Main arm: literal-only grammar-tree model (no InfoNCE).
- Controls: literal + InfoNCE; an autoregressive captioner on the same image encoder.

Pass criteria, fixed before the runs:
- graph choice relabel ≥ .60 and reverse ≥ .65;
- SugarCrepe replace-relation +.03 over G1SC;
- rsum not below 355, and preferably rising.

All numbers are on the PSG pool (coco_psg, 2170 images, ground-truth panoptic graphs), with one seed unless noted. No hard
negatives are the tested change; the recipe keeps the step-5 v1 swap negatives, as every baseline does.
**Status: done.**

## 1. Summary
- **Errors are mostly arrangement, not content.**
  - For G1SC (the step-7 structural readout), 79% of text→image errors retrieve an image that contains every class the caption
    mentions.
  - A perfect content filter lifts t2i R@1 from .308 to .363.
  - So the main shortfall is arrangement, attribute and count: the composition the grammar tree is meant to carry.
- **The literal pseudo-likelihood alone does not retrieve.** The objective is P(word | rest of caption, image) over same-class
  vocabularies, read through the grammar-tree cavities.
  - rsum is 192 / 186 (2 seeds). No reading of the score rescues it: PMI sum 192, PMI mean 187, log-prob mean 166–181, log-prob
    sum 132–136.
  - It does learn relation labels (graph-choice relabel .70) and prefers smaller graphs (added relation .80, dropped relation .37,
    dropped object .42).
  - It grounds content weakly: SugarCrepe replace-object .66.
  - Likely reason (untested): most caption words can be predicted from the rest of the caption, so the image gets little gradient.
- **Literal + InfoNCE is a small, real gain over G1SC.**
  - rsum 368.3 (val 380.0) vs 363.5. Relabel rises from .55 to .64, and replace-attr from .375 to .441.
  - Reverse (.54) and replace-rel (.402) do not move.
  - The adjective-modifier factors alone (nceadj, no literal loss) give the replace-attr gain (.463). The literal loss adds relabel
    and about +6 rsum.
- **The autoregressive captioner is the strongest arm on recall and relations.** It scores log P(c | I) − log P(c | null) with the
  same image encoder, which includes object and edge tokens.
  - rsum 398.9 (val 401.3), +35 over G1SC. Both directions improve: i2t R@1 .394, t2i R@1 .434, R@10 .85 both ways.
  - SugarCrepe replace-rel .482 (+.058, passes), replace-attr .512.
  - It is worse at object swap (.248) and object replacement (.641).
  - Graph choice is at chance on relations: relabel .55, reverse .51, drop_rel .50, add_rel .55. It is weak on objects: wrong_cls
    .62, drop_obj .58. The captioner hardly reads the graph's edge labels or directions. Its relation gain on SugarCrepe must come
    from somewhere else: the object crop features (which can show the relation visually), or the prior-corrected language model.
    Check (edges removed at evaluation, `benchmark_best_noedge.json`): replace-rel .475 (vs .482), rsum 382.9 (vs 398.9). The edges
    help recall but not relation wording; the relation gain comes from the object features and the language model.
  - It bypasses the CCG text tensor network entirely: the text side is a left-to-right transformer, and the TN text gradient is 0.
- **Verdict.** No arm passes everything. No arm reaches reverse ≥ .65: direction is not identified by any of these objectives.
  The captioner passes rsum and replace-rel, but not graph choice. The literal arms pass relabel only.

| criterion | literal only | literal + InfoNCE | captioner |
|---|---|---|---|
| relabel ≥ .60 | ✓ .70 | ✓ .64 | ✗ .55 |
| reverse ≥ .65 | ✗ .56 | ✗ .54 | ✗ .51 |
| SC replace-rel +.03 (≥ .454) | ✗ .325 | ✗ .402 | ✓ .482 |
| rsum ≥ 355 | ✗ 192 | ✓ 368 | ✓ 399 |

## 2. Error breakdown (`tools/tn/s8_errors.py`)
- Caption nouns are mapped to PSG classes by lift over the train captions: P(class | noun) ≥ .5, lift ≥ 1.5, count ≥ 20.
- M(c) = the mapped classes that occur in the gold image.
- Each error (top-1 ≠ gold, M non-empty) is classified:
  - *missing*: the retrieved image lacks a class in M;
  - *present*: the retrieved image contains all of M.
- Content-filtered ceiling: candidates are restricted to images containing M, with the same model order.

G1SC: 79% of mapped errors are *present*; content-filtered t2i R@1 .363 vs .308.

Open bug: for the B0 / B0S0 checkpoints, the tool's unrestricted top-1 is .0001, against .24 in the coco5k benchmark.
- It is not text_init (results are identical with it skipped).
- It is not gold masking (masked fraction 0).
- The B0 breakdown is therefore not reported.

## 3. Arms
| arm | model | loss |
|---|---|---|
| G1SC | step-7 structural readout (pooled + γ·S), PSG graphs | InfoNCE |
| lit | grammar-tree literal readout: P(w \| cavity(w), image), PMI score | literal pseudo-likelihood only |
| litnce | as lit, plus the pooled + structural logit | literal + InfoNCE |
| nceadj | G1SC + adjective-modifier factors, no literal loss | InfoNCE |
| captioner | 2-layer transformer decoder, cross-attending to [image token, objects, edge tokens]; null image for 10% of captions | token cross-entropy |

## 4. Results
Retrieval and SugarCrepe on the PSG items (full score):

| arm | rsum | replace-rel | replace-attr | replace-obj | swap-obj |
|---|---|---|---|---|---|
| G1SC | 363.5 | .424 | .375 | .782 | .475 |
| lit s0 / s1 | 191.8 / 186.0 | .325 | .378 | .663 | .277 |
| litnce | 368.3 | .402 | .441 | .794 | .396 |
| nceadj | 362.3 | .402 | .463 | .762 | .396 |
| captioner | **398.9** | **.482** | **.512** | .641 | .248 |

Graph choice (`tools/tn/s7d_eval.py`): how often the clean gold graph outscores a corrupted copy:

| arm | relabel | reverse | add_rel | drop_rel | drop_obj | wrong_cls |
|---|---|---|---|---|---|---|
| G1SC | .552 | .525 | .583 | .457 | .548 | .717 |
| lit s0 | .698 | .558 | .806 | .371 | .424 | .567 |
| lit s1 | .697 | .553 | .802 | .386 | .420 | .581 |
| litnce | .644 | .540 | .663 | .459 | .546 | .656 |
| nceadj | .565 | .481 | .559 | .521 | .566 | .770 |
| captioner | .547 | .514 | .545 | .499 | .577 | .618 |

## 5. Prior work
- VisualGPTScore (Lin et al., ICML 2024, arXiv:2306.01879) scores image-text alignment with a generative captioner. It shows that
  P(text | image) mixes a language prior with alignment, and divides out P(text) to get a PMI-style score. That is the same
  correction used here (log P(c | I) − log P(c | null)).
- Lin et al. also report that generative scores beat contrastive ones on compositional benchmarks.
- Our captioner result agrees with that. What is new here is the comparison against a grammar-tree TN on the same image graph
  encoder.

## 6. What it says for the thesis
- **Readout and objective axis.** On the same image graph, a generative objective beats contrastive training on recall (+35 rsum)
  and on SugarCrepe relation replacement (+.06). So one model can improve both, though not yet with the compositional text side.
  The graph's relation labels and directions are still unidentified, under every objective tried here (requirement I).
- The literal objective, a pseudo-likelihood through the grammar-tree cavities, is generative in form, yet it fails as a retrieval
  score.
- The difference from the captioner: the captioner conditions every word on all previous words and the image. The literal model
  conditions on the cavity, so most of each word's information comes from the text.
- **Next test (step 8B proposal): prediction in a shared word/phrase space.**
  - Starting point: the model already separates words from composition (`text.decouple`: one 128-d vector per word, one shared
    tensor per complex type).
  - Missing piece: the composed wires (n, s) are not in the word space.
  - Step 8B ties them, so every subtree outputs one wire that can be compared with word vectors. Image objects are mapped into the
    same space.
  - The model is then trained by prediction instead of contrast.
  - It must avoid the literal arm's failure, where the text alone predicts the word. Three steps, in order:
    - (a) Cheap test, no refactor: the literal arm with a high mask ratio (whole subtrees, or 50–80% of the words replaced by a
      learned unknown vector).
    - (b) The shared-space tie.
    - (c) Two objectives:
      - image-conditioned masked-subtree prediction, with the prior divided out;
      - top-down generation, where the image sets the root and the transposed rule tensors expand it to the leaves.
  - With a Born readout, the caption likelihood is a post-selection success probability, which links this to M1.
  - The captioner stays the upper reference. The pass criteria are those of 8A.
