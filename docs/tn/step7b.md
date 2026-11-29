# Step 7B: relation-sensitive training, REACT++ graphs, soft gates and message-passing refinement

Branches: tn-step7 (part 1, code fd3a39e) and tn-step7b (part 2, code 58d64d8). Plan: `~/.claude/plans/shiny-doodling-aurora.md`.
**Status: B1/B2 seed 1 finished but sat on a long chance-level plateau (section 5b); the B table uses seed 0. 7C done (section 5c).**

## 1. Summary
- **Graph-perturbation negatives identify the relations (part 1, PSG ground-truth graphs).**
  - The negative is the same image with one relation relabelled or reversed, scored against its own captions.
  - Graph choice (true graph vs one corrupted relation, chance 0.5): relabel 0.59 → 0.91, reverse 0.51 → 0.84 (G1 → G1N, 2 seeds).
  - A wrong predicate now costs 0.28-0.30 t2i R@10 (was 0.02), a reversed relation 0.16-0.19 (was 0), a spurious relation
    0.28-0.31 (was 0.03).
  - Cost: retrieval 332.4 → 318.2 rsum. SugarCrepe on the PSG-graph items is unchanged; relation sensitivity on the image side
    does not by itself fix caption-side relation tests.
- **Generated graphs are much worse than ground truth on relations.**
  - REACT++ on the PSG test images: object recall 0.73, precision 0.62, triplet recall 0.25 (the treewidth-1 forests used here;
    0.31 before capping).
  - Ground-truth-trained models lose 11 rsum (objects only), 26 (G1N) and 33 (G1) when given REACT++ graphs. The more a model uses
    relations, the more generator errors cost.
- **Full COCO with soft REACT++ graphs (B1) and message-passing refinement (B2), seed 0:**
  - Object-grounded SugarCrepe tests improve: replace-object 0.747 → 0.80-0.81, swap-object 0.371 → 0.42-0.44.
  - ARO, SVO and Winoground are at the step-5 TN level. Retrieval is 12-14 rsum lower.
  - B2 = B1 within one seed. The targets are not met.
  - The learned edge gates trust the detector less: the score weight falls from 1 to 0.35.

## 2. Part 1: graph-perturbation negatives (PSG subset, G1N = G1 + vision.graph_negatives 4)
| | G1 (7A) | G1N |
|---|---|---|
| rsum (2,170-image PSG pool) | 332.4 (335.6 / 329.2) | 318.2 (323.3 / 313.1) |
| graph choice relabel / reverse | .59 / .51 | .91 / .84 (s0), .90 / .83 (s1) |
| per-error t2i R@10: relabel / reverse / add relation / drop relation | .022 / .002 / .030 / −.002 | .28-.30 / .16-.19 / .28-.31 / ~0 |
| per-error: wrong class / drop object | .059 / .031 | .07-.08 / .02 |
| SugarCrepe PSG items: replace-obj / replace-rel / replace-att | .776 / .405 / .427 | .780 / .401 / .425 |

Tools: `tools/tn/s7_graphchoice.py`, `s7_corrupt.py`; results `results/tn/step7/g1n_cluster/`.

## 3. Part 2 data: REACT++ (PSG, yolo12m, ONNX)
- `tools/tn/s7_react_infer.py` (throwaway onnxruntime-gpu venv in node-local /tmp, about 13 ms per image) ran on COCO train2017 /
  val2017, ARO, SVO and Winoground: 142k images.
- `tools/tn/s7_react_graphs.py`: top 40 relations per image, treewidth ≤ 2 by score. Train: 118,287 graphs, about 11 objects and
  24 relations each.
- At D = 32, A = 128, treewidth-2 REACT graphs (96% of them) do not fit a 512-image batch in 24 GB. `tools/tn/s7_forest.py` keeps a
  maximum-score spanning forest (treewidth 1, about 13 relations per image) on unchanged objects and crops.
- Graph family for part 2: forests + apex.
- Quality vs PSG ground truth (`tools/tn/s7_react_quality.py`): object recall .73, precision .62; triplet recall .245 (forest) /
  .314 (top 40).

## 4. Part 2 model (modules/models/vision/graph_tn_soft.py)
- Candidate edge: T_e = (1 − w_e)J + w_e R_p, i.e. the CP chain A' diag([w_e m_p, 1 − w_e]) B' with A' = [A | 1], B' = [B; 1ᵀ]. Still
  multilinear and exactly contracted.
- Node: o_i = base + v_i h_i.
- Gates: w_e = σ(a_e logit(score) + b_e + β_p + η⟨h_s, R_p h_o⟩) and v_i = σ(a_n logit(score) + b_n + ⟨h_i, u⟩), initialised to
  the detector scores.
- Refinement (B2, K = 2): h_i ← h_i + γ·mean_e w_e (R_p h_o or R_pᵀ h_s), through the network's own R_p. Initialised at γ = 0,
  bit-identical to K = 0.
- Checks (`tools/tn/s7_soft_check.py`, ALL OK):
  - engine output = explicit reference (8·10⁻⁶);
  - gates → 1 gives the hard graph, edge gates → 0 gives the no-relations model;
  - every parameter gets a gradient.
- NB: B1's gates also use node content (the η and u terms), so B1 vs B2 isolates the message-passing updates only.

## 5. Full-COCO results (seed 0; seed 1 pending)
(table from `python3 tools/tn/s7b_table.py tn_s7b_b1_s0,tn_s7b_b1_s1 tn_s7b_b2_s0,tn_s7b_b2_s1`)

| | step-5 TN (ltneg, 2 seeds) | B1 | B2 | target |
|---|---|---|---|---|
| rsum | 325.1 | 311.0 | 313.2 | 370 |
| ARO-Rel / ARO-Att | .576 / .725 | .576 / .705 | .567 / .692 | .60 / .70 |
| SVO / swap_full | .845 / .996 | .834 / .989 | .831 / .993 | .85 |
| SC replace obj / att / rel | .747 / .503 / .448 | .799 / .455 / .454 | .811 / .464 / .451 | |
| SC swap obj / att | .371 / .425 | .418 / .474 | .443 / .431 | |
| SC++ mean | .499 | .520 | .520 | .75 |
| Winoground text / image / group | .169 / .077 / .042 | .146 / .077 / .046 | .169 / .069 / .033 | .287 |

Learned gates (B1 s0): a_e 0.35, b_e 0.42 (detector relation scores down-weighted), β_p in [−0.41, 0.13], η −4.7, |u| 3.8.

## 5b. Seed 1: a long dead start (trainability)
Both seed-1 runs (cluster, same code and config) stayed at chance-level loss (6.93) before escaping: B1 for about 24 epochs, B2 for
about 119 (seed 0: about 2 epochs on the pool). Final train loss: B1 2.02 vs 1.23, B2 3.25 vs 1.23. Best rsum: B1 248.6, B2 75.7
(seed 0: 311.0 / 313.2). Both still improving at epoch 149.

| run | plateau (epochs at loss ≈ 6.93) | final train loss | rsum |
|---|---|---|---|
| B1 s0 / s1 | ~2 / ~24 | 1.23 / 2.02 | 311.0 / 248.6 |
| B2 s0 / s1 | ~2 / ~119 | 1.23 / 3.25 | 313.2 / 75.7 |

G1N on PSG had a short plateau too (epochs 0-3). So the seed-1 rows measure the escape time from a degenerate start, not the
models. Hypothesis (untested): each image vector is an elementwise product over up to ~50 object messages (Sᵀ o_i). At random
init such products are nearly the same direction for every image, so the contrastive loss sees identical images until the symmetry
breaks. Cheapest test: cosine similarity of image embeddings across a batch at init, soft REACT graphs vs PSG graphs vs objects only.
Candidate fix in the spirit of step 6n: initialise so that every object message starts at the neutral element (Sᵀ base = 1, small
deviations), making the product ≈ 1 + Σ_i deviations (bag-of-objects) at init.

## 5c. 7C: relation contrasts on both sides (PSG ground-truth graphs, 2 seeds each)
Text-side contrasts are the step-5d v2 caption negatives (`tools/tn/s5_make_negs.py`, policy prefer_rel: relation > modifier >
noun), filtered to the PSG images (data/psg/splits/train_negs_v2_psg.pkl). G1NT = G1N + v2 caption negatives; R0T = frozen CLIP +
v2 caption negatives. Short start plateaus only: 4-5 epochs (G1NT), 1-2 (R0T).

| run | rsum (PSG pool) | SC replace rel / obj / att | SC swap att / obj | graph choice relabel / reverse |
|---|---|---|---|---|
| R0 frozen CLIP | 340.6 | .371 / .692 / .389 | .348 / .426 | n/a |
| R0T + caption negatives | 342.8 (342.4 / 343.1) | **.413** / .671 / .400 | .315 / .421 | n/a |
| G1 graph | 332.4 | .405 / .776 / .427 | .372 / .371 | .59 / .51 |
| G1N + graph negatives | 318.2 | .401 / .780 / .425 | .383 / .465 | .91 / .84 |
| G1NT both | 323.5 (328.7 / 318.3) | .411 / .780 / .381 | .350 / .406 | .91 / .83 |

(SugarCrepe on the PSG-graph items, n = 627 for replace-relation, SE ~0.02. G1NT per-error: relabel .24-.28, add relation .25-.30,
reverse .11-.15 t2i R@10, as G1N.)
- **Contrasts on both sides do not beat caption negatives alone on caption relation tests:** replace-relation .411 vs .413.
  Caption negatives lift the frozen-CLIP model by +.04; the graph image side, relation-identified or not, adds nothing on top.
- The graph image side keeps its object advantage: replace-object .78 vs .67-.69.
- **Reading:** each side learns its own relation code, and nothing ties them. The image predicates R_p (56 PSG classes) and the
  caption's relation words (type tensors of prepositions and verbs) are separate parameters. They are aligned only through the
  final vectors, which is evidently too weak for one-word relation swaps. Identification on each side is not identification
  across sides.
- **Proposed next (a fundamental change, not a fix):** share relation generators across the two modalities. Map each PSG predicate
  to its caption words ('on', 'holding', 'riding', ...) and tie the image R_p to the text relation tensors (or a common factor of
  both), so a caption relation and an image relation are the same tensor. That directly tests cross-modal identifiability (I) for
  a shared-generator family, the thesis object, and needs no new data.

## 6. What it means
- **Identifiability (requirement I) is a property of the training diagrams, not of the generator family.** The same model and
  generators are unidentified under retrieval and identified once the loss contains graph-level contrasts. The fix was in the
  data of the loss, not in the architecture.
- **Relation sensitivity is double-edged.** A model that uses relations pays for every wrong one. With a generator at triplet
  recall 0.25, the relation channel adds as much noise as signal. This fits B ≈ baseline on the relation benchmarks.
- **Soft gates and refinement do not overcome the generator's relation errors here.** The model learns to trust detector
  relation scores less (a_e 0.35), and message passing adds nothing measurable (one seed). The object channel is what helps
  (SugarCrepe object tests).
- **Graph family:** generated scene graphs are dense (treewidth 2 for 96% after capping at 2), and at D = 32 only forests fit a
  batch. The memory bound D^(tw+1)·A is what forced the family to forests: the M2 cost picture as a practical constraint.

## 7. Next (proposed)
- Graph negatives on the text side as well (caption with a relation swapped, against the same image), so both sides of the
  readout see relation contrasts. SugarCrepe replace-relation tests exactly this, and the image-side contrast alone did not move it.
- A better relation source than REACT++ top-k (triplet recall 0.25). For example, train the gates and refinement on PSG
  ground-truth graphs with injected generator-like noise, matched to the measured error rates, before applying them to generated
  graphs.
