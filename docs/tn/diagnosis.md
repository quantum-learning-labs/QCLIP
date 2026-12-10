# TN diagnosis: formal model, signals, problems, solutions

Branch `tn-diagnosis` (from tn-step8 aa29483). Read-only diagnostics on existing checkpoints, 2026-12-08: `tools/tn/diag_run.py`,
outputs in `results/tn/diag/`. Page: see NOTES.md. No training was run.

Checkpoints: G1SP = `tn_s7e_g1sp_s0c` (PSG, image graph TN + structural readout, pmi ψ tied), text-only reference =
`tn_s5d_ltneg_s0` (learned T + v1 negatives, COCO5k rsum 325.1), G1 = `tn_s7_g1_s0`, B0 = `tn_s7e_b0s0_s0`.

## 0. Summary

1. **The text TN does compose, but its first-order (lexical) channel is weak.** 45 % (text-only model) to 64 % (G1SP) of the centred
   sentence vector is word-interaction terms, growing with caption length. Linearising the text-only model drops COCO5k rsum from 325.9
   to 275.6, so interactions are worth about +50. The word vectors themselves are free (decoupling, step 3: one 128-d vector per word,
   the same vectors the BoW control uses), but in the TN a word reaches the sentence vector only through the rest of the caption's
   grammar tensors (x₁ = Σ_w J_w(c) d_w, J_w fixed by position and types), while BoW sends it straight through one shared map. That
   first-order route reaches 275.6 vs BoW 370.5: **the recall gap to BoW is the route from word to output, not a lack of composition
   and not missing word vectors.**
2. **Relations are not identified by the objective, and the pmi normalisation biases what is learned.** Relation parameters stop
   moving after ~10 epochs; their effect on the loss is ~0.04 nats; the relation incentive is 0.005 in random batches and only 20 %
   larger in class-overlap batches. The learned ψ has the right *row preferences* (sitting → sitting on, riding → riding; corr with
   data PMI .33) but a prior bias (corr(log π, mean log ψ) = −.66): rare predicates get a bonus, so random relabelling of a graph raises
   S. On SC-PSG the relation term is larger for the *wrong* relation in 59 % of replace-relation pairs, and switching it off is ≥ full
   on all five subsets.
3. **ARO and SVO-swap are solved by the text prior.** The text-only model with the image ignored scores ARO-Rel .572 vs .575 with the
   image, ARO-Att .764 vs .737, SVO swap .993 vs .995. Only SugarCrepe replace-* (.47–.53 text-only → .75–.89) and Winoground measure
   grounding. Our ARO-Att/SVO targets are met by a caption plausibility prior; they cannot show a model improvement.
4. **In G1SP the cosine channel is not a standalone embedding.** Cosine alone gives rsum 48 on the PSG pool (loss 14.8 > ln 512);
   all ranking passes through sim + γS jointly (alignment U grows 0.57 → 32; γ peaks .88 at ep 10, ends .32).
5. Secondary: the caption-graph heuristic links filler nouns ("side of ramp", "kind of tail", "bears on it"; "of" and "with" are
   the two most frequent relation words), the image leaves are content-limited (probe .70 vs CLIP crops .93), and the readout prior π
   is estimated on all graphs including test (leak; measured effect ≤ 0.1 rsum).
6. **Eval-only fix checks (§5.1):** re-normalising the frozen ψ by κ log π lifts relabel choice .46 → .91 but is a frequency prior
   (reverse .59 → .42, replace-rel unchanged, val rsum −17 to −29); cleaned caption graphs at eval time cost 8 val rsum; class-overlap
   batches raise the relation incentive only ×1.9. None is a fix on its own; runs 1 (direct word path) and 2 (pos_ml) stay first.
7. **Training runs (§5.2):** the direct word path closes the recall gap (373.0 > BoW 370.5) with swap_full .995, but the tree
   path then carries no image information (rsum 3.6 alone): order is learned as a caption prior from the text-side negatives. Step 9
   pos_ml (2 seeds): relabel choice stays at chance, the model switches the structural term off (γ ≈ .01) and rsum drops 12–28.
8. **The loss is not the binding limit; the data is (§5.3).** Likelihood, captioner and positive-only ML objectives (8A, 8B, 8D, 9)
   ground relation direction no better than InfoNCE. In the training data the two nouns already fix direction in 80–89 % of
   edges and remove 23–44 % of the relation entropy, so any objective sees almost no image-side direction signal. Only image-side
   graph negatives (7B) supply it (requirement I).

## 1. The model as implemented

Notation: c caption, I image, batch B = 512, word dim 128, object leaf 32, apex 128, embedding 512.

### 1.1 Text tower t(c)
- Words u_w = b + d_w (b shared `word_base`; init ‖d_w‖ ≈ 0.3‖b‖).
- Types (decoupled CP-128, shared argument factors): T_w[i_o, i_1..i_K] = Σ_r λ_r(w) A_o[i_o, r] Π_k A_k[i_k, r], λ(w) = W_τᵀ u_w.
  The A factors are shared by (leg type, side, distance); only W_τ is per type: a word is a diagonal gate in one rank-128 space,
  out = A_o (λ ⊙ Π_k A_kᵀ arg_k).
- Root R1: the free wire is atomic X ∈ {n, s, p}; y = M_Xᵀ h_X ∈ R^512.
- Centring x(c) = TN(c; u) − TN(c; u ≡ b) (scale-free, log scales tracked); t = ℓ2(LN_g(ℓ2(x))), LayerNorm with gain, no bias.
- Multilinearity (each word appears once): x = Σ_{A ≠ ∅} T_A(d_A; b elsewhere) = x₁ + x₂ + …, with **x₁ = Σ_w J_w(c) d_w**, J_w the
  network with every other word at b. J_w depends on w's position and the caption's types, not on the other words' identities.

### 1.2 Image tower v(I) (ImageGraphTN, PSG ground-truth graph)
- Leaves o_j = base + P·crop_j + E[cls_j] ∈ R^32; relation R_p = A diag(m_p) B (identity at init); apex g ∈ R^128, objects join it
  through S ∈ R^{32×128}; Z[z] = g[z] Σ_k Π_j o_j[k_j] S[k_j, z] Π_e R_{p_e}[k_s, k_o]; v = ℓ2(W_h Z), rank ≤ 128. Edges beyond
  treewidth 2 dropped. Without edges Z = g ⊙ Π_j Sᵀo_j (log-additive in objects).

### 1.3 Structural readout S(c, I)
- Caption graph: head nouns, triples (s, r, o) from the nearest-noun heuristic, forest.
- S = (1/N_n) log E_{a ~ U({∅,1..M}^{N_n})} [Π_n φ(n, a_n) Π_(s,r,o) ψ(r, ℓ(a_s, a_o))], log φ(n, j) = ⟨U u_n, o_j⟩/√32,
  log φ(n, ∅) = ν; ψ(r, ℓ) = e^{s(r,ℓ)} / Σ_ℓ' π(ℓ') e^{s(r,ℓ')} (so E_π ψ = 1), s = ⟨V u_r, q_ℓ⟩, q_p = W_t(m_p − m̄) (tied).
  Exact message passing on the forest. π from `set_prior` over all graph rows (includes test images: leak).

### 1.4 Score and loss
- Eval score sim + γS, sim = ⟨t, v⟩. Training logits e^σ(sim + γS); loss ½[CE_t2i + CE_i2t with swap negatives on the i2t side only].
  Adam lr 1e-3 constant, 150 epochs, EMA 0.999, batch 512.

## 2. Derived behaviour (propositions) and the checks

| | proposition | prediction | check | verdict |
|---|---|---|---|---|
| P1 | text composition is near-additive (x ≈ x₁) | small interaction share; TN ≈ constrained BoW | d1: share ‖x−x₁‖/‖x‖ | **rejected**: median .45 (text-only), .65 (G1SP), rises 0.37→0.70 with length; linear-only rsum 275.6 vs full 325.9 |
| P1' | (revised) the first-order route J_w is the constraint (word vectors are free since decoupling) | linear part < BoW with the same vectors | d1 linear rsum vs BoW | **supported**: 275.6 vs 370.5; step 5e also saw the gap on train images (412 vs 451) and the TN still rising at ep 150, so part is fit speed |
| P2 | random batches give relations no incentive | relation params stall; small loss effect; larger in class-overlap batches | gamma trajectory, d2 | **supported (weak form)**: V stalls at ep 10; Δloss .04 nats; incentive .0053 random vs .0063 hard (Jaccard .09 vs .19) |
| P3 | the image side loses content first | leaf probe < crops; errors with all classes present | 8C probe, 8A | supported (prior evidence); wider leaves (8D) did not help recall, so not the binding constraint |
| P4 | ψ is identified only up to π / batch differences | learned ψ = shared profile, weakly tied to data PMI | d3 | **revised**: row-specific std .41 ≫ shared .09, corr with PMI .33 (preferences learned), but corr(log π, mean log ψ) = −.66: the pmi gauge E_π ψ = 1 turns into a rare-predicate bonus; random relabels score higher than true labels for 65 % of words |
| P5 | ARO/SVO swap are solvable by a text prior | text-only ≈ full there, lower on SugarCrepe | pairs | **supported**: ARO-Rel .572/.575, ARO-Att .764/.737, SVO .993/.995; SC replace-obj .465/.893 |
| P6 | scale, mean and length are removed; no confidence quantity | — | by construction | holds; no p₀-like quantity for an M1 readout |

Mechanism behind P4 (why pmi rewards rare labels). With ψ = e^s / E_π e^s, a label ℓ's contribution to S is s(r,ℓ) − log E_π e^s.
Under InfoNCE only differences across batch images matter; frequent predicates (on, beside, over) appear in almost every image graph,
so raising their s cannot separate images, while rare ones can; and normalisation over π then forces the frequent ones down. The fixed
point is a predicate-frequency prior inside ψ, which is exactly what a graph-relabel test punishes. This is a concrete instance of
"the normalisation of a readout decides what is identifiable" (requirements I and R; M1 renormalisation).

## 3. Signals

Pools never mixed: COCO5k (5k images, 25k captions), PSG pool (coco_psg, 2163 images), SC-PSG (SugarCrepe subsets on PSG images).

### Healthy
| signal | value | source |
|---|---|---|
| text TN composes (non-additive share) | .45–.65, rises with length | d1 (this doc) |
| interactions help retrieval | 325.9 vs 275.6 linearised | d1 ltneg |
| alignment readout beats frozen CLIP | G1S0 355.3, G1SP 359.7 vs 340.6 (PSG, 2 seeds) | step 7D/7E |
| learned word → predicate preferences are semantically right | sitting→sitting on, riding→riding, looking→looking at, parked→parked on | d3 |
| SC-PSG replace-object uses the structure | .639 pooled → .875 full (structure-only .895) | pairs |
| SugarCrepe replace-* are image-dependent | text-only .47–.53 → .75–.89 | pairs ltneg |
| numerics stable | scale-free contraction, no NaNs since step 4; equivalence checks bit-identical | steps 3–9 |

### Unhealthy
| signal | value | source |
|---|---|---|
| TN below BoW on COCO5k | 325 vs 370.5 (CLIP text 359.6) | step 5d, inventory |
| first-order (lexical) channel weak | typed-BoW part 275.6 | d1 |
| relation parameters stop learning early | V 0.57→4.7 by ep 10, 5.1 at 144; Wt barely moves | gamma |
| relation term ~5 % of structural spread | dS spread .008 vs S0 .128, sim .159 | d2 |
| relation term prefers the wrong relation | larger for the negative in 59 % of SC-PSG replace-rel pairs; rel-off ≥ full on 5/5 subsets | pairs |
| ψ has a rare-predicate bias | corr(log π, mean log ψ) −.66; relabel graph choice .36–.48 | d3, 7E |
| ARO/SVO blind-solvable | text-only = full | pairs |
| cosine channel unusable alone (G1SP) | rsum 48; pooled loss 14.8 > ln 512 | d1, d2 |
| caption graph links filler nouns | "side of ramp", "kind of tail", "family of swans", "bears on it"; "of" (31k) and "with" (26k) top relation words | examples, d3 |
| direction never identified | reverse ≤ .51–.55 for every arm | 7E, 8A |
| Winoground near/below chance | text ≤ .21 | 5c–8C |
| prepositions ignored in t(c) | influence ~.01 | step 6 |
| generative objectives collapse the image | 8B/8C/8D | step 8 |

### Contradictions settled
- G1 reference: 332.4 is the 2-seed mean, 335.6 is seed 0 only; quote 332.4 ± spread.
- MLP-tree bar: 333 (not ~320); the matched MLP control itself was dropped by the user (2026-11-25).
- Temperature: the user's "no learnt temperature" rule conflicts with the learned scale e^σ used from step 5d on (5d showed it
  removes the CSLS/hubness gap). Flagged for the user to confirm which rule stands.
- NOTES lines on 6n/T2 superseded by step6.md §5 (fragility claim retracted).

## 4. Problems (ranked)

| # | problem | kind | evidence | thesis link |
|---|---|---|---|---|
| 1 | weak first-order route: free word vectors (decoupled) reach the output only through J_w, the product of the other words' grammar tensors along the path to the root (rank ≤ 128, attenuated with depth) → TN below BoW, which uses the same word vectors with a direct map | theory + data | P1', d1 | generator family: shared CP factors trade lexical capacity for identifiability |
| 2 | the objective does not identify relations, and the pmi gauge converts the prior into a rare-label bonus | theory | P2, P4, d2, d3, pairs | requirement I, R; readout normalisation (M1) |
| 3 | benchmarks partly blind: ARO/SVO measure the text prior | data | P5, pairs | R: ordering rank includes caption-only terms |
| 4 | channel entanglement: cosine meaningless without S in G1SP; composition in t(c) reaches the score only through a co-adapted residual | data | d1, d2 | L: gradient routes |
| 5 | caption graph heuristic produces non-predicate triples (of/with/pronouns/measure nouns) | heuristic | examples, d3 | graph family G (text side) |
| 6 | image content bottleneck (32-d leaves) | data | 8C/8D | G × F on the image side |
| 7 | π leak (test graphs in the prior) | bug | code | — |
| 8 | no confidence/p₀ quantity; scale and mean are gauged away | theory | P6 | M1 |

## 5. Solutions (ranked; new candidates merged with every untried original-plan step)

Cost: S = eval-only or < 2 GPU-h; M = one 150-epoch run (~1 pool day); L = code + several runs.

| rank | solution | problem | predicted effect | cheapest falsifying test | cost | thesis link |
|---|---|---|---|---|---|---|
| 1 | **Direct word path**: the existing decoupled vectors u_w also feed the output through one shared map, t = LN(x_TN + M Σ_w u_w). **Already run in step 4c** (V1 learned mix, R2 mix fixed 1; no negatives): recall = BoW (R@10 .75/.58) but swap_full .49–.51 (chance): the TN path stopped carrying word order. Re-run only with a change that addresses that atrophy (e.g. swap negatives, which the 5d recipe has, or a stop-gradient from the lexical path into u_w) | 1 | if the atrophy is prevented: COCO5k rsum → BoW (370) with order kept; otherwise repeats 4c | 1 run; pass = rsum > 360 and swap_full > .9 and interaction share > .3 | M | does composition add on top of full lexical capacity? (ordering rank) |
| 2 | **Step 9 pos_ml** (positive-only ML of p(l\|r), ready and equivalence-checked) | 2 | removes the prior bias (identified up to π by construction); relabel choice > .5, SC-PSG replace-rel up; retrieval ±2 (oracle ≤ +2.4) | the 2 paused runs | M | I: identifiability from positives |
| 3 | **Prior-calibrated ψ** (rejected as an eval-time fix, §5.1): ψ = e^{s(r,ℓ) − s(r,none)} with a per-label bias b_ℓ shared across words, or likelihood vs uniform rather than π | 2 | same as 2 inside InfoNCE; cheaper to keep | eval: refit only b_ℓ on frozen G1SP (minutes), then 1 run | S → M | readout normalisation as a design variable (M1) |
| 4 | **Caption-graph cleanup** (new): "N1 of N2" → N2 when N1 is a measure/part/collective noun; drop pronouns; "with" as attribute edge | 5 | fewer junk triples; relation term usable; SC-PSG replace-rel up | eval-only rescoring of G1SP with the new graphs; then 1 run | S → M | text graph family |
| 5 | **Benchmark hygiene** (new): report text-only next to every compositional score; primary = SugarCrepe/SC-PSG replace-*, Winoground; ARO/SVO as text-prior diagnostics | 3 | no model change; honest targets | none (reporting) | S | R |
| 6 | **Channel decoupling** (new): auxiliary InfoNCE on sim alone (weight .5) | 4 | sim-alone rsum 48 → ~330 while full ≥ 359; composition in t(c) reaches the score | 1 run | M | L |
| 7 | **Hard-competitor batch sampler** (new; may count as data prep → your decision) | 2 | offline §5.1: incentive ×1.9 at Jaccard .25, dS spread unchanged (weak) | offline d2 with Jaccard ≥ .5 batches (S); then 1 run | S → M | I: which competitors identify which generators |
| 8 | **C4 modifiers / C2 attribute binding** (already run: 8A `nceadj`, replace-att .463 vs .375, §5.3): adjective → object factors in the readout (adjectives are off; centring suppresses them) | 2, 5 | SC-PSG swap/replace-att (.68/.64 = pooled) up | 1 run | M | G (attribute edges) |
| 9 | **A1 ceiling**: CLIP text tower fine-tuned against our frozen image side | bar | sets the text-side headroom on the same image side | 1 run | M | reference row |
| 10 | **π-leak fix** behind a flag (new) | 7 | measured: ≤ 0.1 rsum (§5.1) | eval-only | S | hygiene |
| 11 | **Effects / post-selection readout** T = Σ π tr(Eρ) = p₀ (step-8 plan) | 8, 2 | gives a normalised, budgeted relation readout; p₀ as confidence | after 2/3 settle the gauge question | L | M1 directly |
| 12 | **PSG vs REACT++ graph separation** (already run in 7B, §5.3) | 6 | splits graph quality from TN capacity | eval-only | S | G |
| 13 | **Crop-based φ** (new): log φ uses the CLIP crop through a learned map, not the 32-d leaf | 6 | alignment content .70 → ~.9; recall up a few points | 1 run | M | — |
| 14 | **B6 type-raising** (root types → one sentence space) | 1 | replaces root collapse; small recall effect | 1 run | M | generator family |
| 15 | **Step 11 soft composition** (inside algorithm over parses) | parse brittleness | robustness, not identifiability; M2 data point (projective tractability boundary) | design exists; L | L | M2 |
| 16 | **Large batch** (1024–2048) | 2 | weak: random batches rarely hold same-noun competitors (d2) | 1 run, memory permitting | M | — |
| 17 | **Compositional-vision models A (pose group) / B (conceptual space)** (7E) | direction (reverse) | could identify direction; only after 2/3 | L | L | I |
| 18 | **Multi-seed reruns of 8A–8D** | hygiene | negative results stay negative | 2× each | M×4 | — |
| 19 | **8B-(b) shared space / full top-down generation** | — | low prior: every generative arm collapsed the image (8B–8D) | — | L | M1 (Born likelihood) |
| — | **Less additive composition** (planned candidate) | — | rejected: d1 shows the TN is already 45–65 % non-additive | — | — | — |
| — | **E2 Frobenius** | — | done: R1 adopted, R2–R6 neutral | — | — | — |
| — | **Matched MLP control** | — | dropped by the user 2026-11-25; listed for completeness | — | — | — |
| — | **Distillation, extra data** | — | need your decision (out of scope rules) | — | — | — |

Proposed order (updated after §5.1): 5 and 10 done/free; 3, 4 and 7 checked eval-only (below); runs 1 and 2 done (§5.2): both negative as grounding fixes; 6 next only if it targets the grounding of order (see §5.2). Nothing launched without approval.

### 5.1 Eval-only checks of solutions 3, 4, 7, 10 (frozen G1SP, 2026-12-09)

`tools/tn/diag_fix.py`, `results/tn/diag/fix_g1sp.json`. Retrieval = PSG-pool rsum of sim + γS; relabel / reverse = graph choice
with the caption's own image (chance .5); SC-PSG = full / structural-term-only accuracy. Selection on val; test shown for reference.

| ψ variant (orig graphs) | val rsum | val relabel | val reverse | test rsum | SC swap-obj | SC replace-rel |
|---|---|---|---|---|---|---|
| base (as trained) | **375.3** | .46 | **.59** | **361.6** | .614 / .371 | .667 / .486 |
| train-only prior (π-leak fix, #10) | 375.2 | .46 | .59 | 361.6 | .614 / .371 | .667 / .490 |
| uniform normaliser | 362.3 | .46 | .59 | 351.1 | .604 / .361 | .644 / .431 |
| s + 0.25 log π (#3) | 358.0 | .88 | .42 | 341.7 | .644 / .569 | .663 / .472 |
| s + 0.5 log π | 349.7 | .91 | .42 | 328.3 | .644 / .599 | .668 / .474 |
| s + 1.0 log π | 346.4 | **.91** | .42 | 323.9 | .634 / .599 | .667 / .465 |
| column-centred s | 373.8 | .56 | .56 | 359.8 | .634 / .470 | .662 / .488 |
| cleaned caption graphs, base ψ (#4) | 367.2 | .45 | .59 | 351.1 | .604 / .361 | .659 / .482 |

- **#10 π leak: no effect** (≤ 0.1 rsum). Keep the train-only prior for hygiene; it explains nothing.
- **#3 prior calibration moves graph choice, not grounding.** Adding κ log π takes relabel choice from .46 to .88–.91, so the
  base model's below-chance relabel score was the pmi rare-predicate bonus (§0 item 2). But the same correction drops reverse choice
  to .42 (below chance), costs 17–29 val rsum, and leaves SC-PSG replace-rel unchanged (full .663–.668, structural .47). A random
  relabel mostly swaps in a rarer predicate, so a frequency prior wins that test without reading the image. No ψ variant beats
  base on val retrieval; column centring is the only near-neutral one (−1.5 val rsum, relabel .56). **Conclusion: the frozen ψ holds
  no image-grounded relation signal that a re-normalisation can expose; #3 as an eval-time fix is rejected, and the case for #2
  (training ψ on positives) rests on changing what is learned, not how it is normalised.**
- **#4 graph cleanup (eval-only) hurts**: "of"-triples 16 % → 4.9 %, mean triples 1.97 → 1.63, but val rsum −8 and no SC gain. The
  model was trained on the uncleaned graphs, so this is a train/test mismatch; it does not test cleaned-graph training. Low
  priority; fold it into run 2 only if that run is approved.
- **#7 batch sampler, offline (train images, 40 batches of 512 per cell):**

| pool | batches | mean Jaccard | relation incentive | Δloss (rel-off − full) | in-batch R@1 full / rel-off | dS spread |
|---|---|---|---|---|---|---|
| 2k | random | .095 | .0029 | .040 | .723 / .711 | .0068 |
| 2k | class-kNN | .185 | .0036 | .050 | .619 / .606 | .0066 |
| 8k | random | .091 | .0029 | .046 | .723 / .711 | .0068 |
| 8k | class-kNN | .250 | .0055 | .060 | .510 / .493 | .0073 |

kNN batches from an 8k pool reach Jaccard .25 (not the .5 the plan asked for) and raise the incentive ×1.9, but the relation term's
  score spread stays ~.007 and it is worth ~1.5 R@1 points in every batch type. Predicted effect of a sampler run: **weak** (well
  below the ×3–10 hoped for); larger pools would raise the Jaccard further. Demoted below runs 1, 2 and 6.


### 5.2 Training runs: direct word path (#1) and step 9 pos_ml (#2), 2026-12-09

**#1 direct word path** (`tn_s9_hyb_s0`, 1 seed: 5d text-only recipe incl. swapped-caption negatives + `text.compose: hybrid`,
mix fixed 1; HPC). Paths switched off at eval with `tools/tn/bench_ablate.py`; caption-only = image ignored (diag pairs).

| | TN alone (5d) | BoW control | **hybrid** | hybrid, tree path only | hybrid, word path only |
|---|---|---|---|---|---|
| COCO5k rsum | 325.8 | 370.5 | **373.0** | 3.6 | 361.9 |
| swap_full | .995 | .222 | .995 | .996 | .220 |
| ARO-Att / Rel | .737 / .575 | .262 / .277 | .790 / .587 | .776 / .584 | .267 / .283 |
| SC swap-obj / swap-att | .377 / .428 | .152 / .238 | .414 / .460 | .365 / .378 | .172 / .290 |
| SC replace obj / att / rel | .743 / .514 / .452 | .865 / .689 / .596 | .837 / .645 / .520 | .251 / .221 / .277 | .876 / .724 / .594 |
| SVO swap-animate | .964 | .164 | .836 | .891 | .236 |
| Winoground text | .159 | .079 | .082 | .069 | .064 |

Caption-only (image ignored) on the hybrid: ARO-Att .801 vs .790 with image, swap_full .992 vs .995, SC swap-obj .627 vs .627.
Interaction share of the tree path .57 (median; ltneg .45).

- The step-4c failure (word order lost) did **not** recur: with swapped-caption negatives the tree keeps order (swap_full .995).
- But the two paths **factorise**: the word path carries all image grounding (rsum 361.9 alone); the tree path carries no image
  information (rsum 3.6 alone) and acts as a caption-plausibility scorer: it alone gets swap_full .996 and ARO-Att .776, and picks
  the wrong caption on replace-* (.22–.28, below chance). Adding it buys +11 rsum and the order tests, and costs 4–8 points on the
  grounded replace-* tests. Every order-sensitive score of the hybrid is reproduced without the image.
- **Reading (P2, P5):** under InfoNCE, word order reaches the model only through the text-side swap negatives, so it is learned
  as a text prior, not grounded in the image. The direct word path removes the recall gap but does not make composition
  image-grounded. Passes rsum and swap_full, but the swap_full pass is a text prior; not adopted as "composition that grounds".
  Thesis link: a contrastive readout over (text graph) x (image) identifies order only where the negatives vary it on the image
  side (requirement I) — none of our image-side negatives does.

**#2 step 9 pos_ml** (G1SP recipe + positive-only ML of p(l|r), weight 1; 2 seeds; seed 0 re-run on HPC after an OOM):

| | G1SP s0c | G1SP s1b | **pos_ml s0** | **pos_ml s1** |
|---|---|---|---|---|
| PSG rsum | 361.5 | 357.8 | 333.1 | 345.4 |
| γ (structural weight) | .318 | .653 | **.015** | **.011** |
| graph choice, structural term: relabel / reverse / wrong class | .475 / .549 / .737 | .443 / .535 / .752 | .439 / .410 / .472 | .505 / .416 / .482 |
| SC-PSG (ties wrong) swap-obj / replace-rel; rel-off replace-rel | .396 / .380; .381 | .337 / .415; .416 | .376 / .389; .391 | .446 / .380; .381 |

- pos_ml does not lift relabel choice above chance (.44 / .51 vs G1SP .44–.48); reverse falls to .41–.42.
- The contrastive loss answers the ML term by switching the structural term off (γ .32–.65 → .011–.015, both seeds) and object alignment degrades
  (wrong-class choice .74 → .48): the struct readout stops contributing (rel-off = full), retrieval −12 to −28.
- Verdict (2 seeds): **negative**. ML on positives does not ground relations inside this readout; the contrastive loss drops the readout instead.

### 5.3 Is the contrastive loss the limit? (2026-12-10)

Objectives other than in-batch contrast have already been tried, and none grounded relation direction:

| objective (step) | rsum PSG | relabel | reverse |
|---|---|---|---|
| InfoNCE, G1SP (7E) | 361.5 | .44–.48 (struct) | .54–.55 (struct) |
| literal likelihood P(w given rest, I), no contrast (8A) | 191.8 | .70 | .56 |
| transformer captioner P(c given I), no contrast (8A control) | 398.9 | .55 | .51 |
| prediction / left-to-right likelihood through the CCG TN (8B, 8D) | image collapses or language prior only | – | – |
| positive-only ML on ψ (step 9; ψ gets the ML gradient whatever γ is) | 333–345 | .44–.51 (struct) | .41–.42 |

New measurement (`tools/tn/s10_relinfo.py`, `results/tn/diag/s10_relinfo.json`): how much the two nouns already determine, train counts → test.

| | prior | from the noun / class pair | direction from nouns (+ relation) |
|---|---|---|---|
| PSG image edges (56 predicates): top-1 / cross-entropy | .20 / 2.97 nats | .51 / 1.67 nats | .89 |
| caption triples (5021 relation words): top-1 / cross-entropy | .16 / 4.16 nats | .42 / 3.20 nats | .80 |

- Direction is 80–89 % fixed by which noun is which. Only the remaining ~11–20 % of edges can carry an image-side direction signal, under any objective.
- Under InfoNCE that signal needs same-noun competitors in the batch (P2). Under likelihood the caption context predicts the word, so the gradient goes into the
  language prior (8A, 8D). Same cause, two symptoms: the natural data does not identify direction (requirement I), whatever the loss.
- That is why image-side graph negatives (7B G1N: relabel .91, reverse .84) are the only thing that has worked: they supply exactly the missing counterfactual
  (same nouns, different relation or direction).
- Coarse box geometry did not add predictive power over the class pair here (sparse bins; a lower bound only, not a trained classifier).
- Prior work: frequency bias in scene graphs (Zellers et al. 2018, Neural Motifs); bag-of-words behaviour of contrastive VLMs (Yuksekgonul et al. 2023).
  The statement across objectives, as an identifiability condition on the training graphs, still needs a literature check before calling it new.
- History corrections: solution 8 (adjective factors) was run in 8A as `tn_s8_nceadj_s0` (SC-PSG replace-att .463 vs .375, one seed; not carried into G1SP);
  solution 12 (PSG vs REACT++) was run in 7B (GT-trained models on REACT graphs: G1 332.4 → 299.1; REACT triplet recall .245).

### 5.4 Go/no-go probe: what do the images add beyond the nouns? (2026-12-10)

Small trained classifiers (`tools/tn/s11_relprobe.py`, tn-step10 61fadab; `results/tn/step10/s11_relprobe.json`), PSG train images, test on coco_psg
images (13.6k edges, 21k caption triples; dev = 10 % of train images). Cross-entropy in nats / accuracy.

| probe | nouns only | + box geometry | + geometry + CLIP crops | image gain |
|---|---|---|---|---|
| A image predicate (56) | 1.568 / .506 | 1.467 / .539 | 1.387 / .565 | −.18 nats, +6 pts |
| D image direction (given predicate), all | .253 / .868 | .230 / .894 | .235 / .894 | +2.6 pts |
| D image direction, ambiguous edges (44 %) | .482 / .741 | .444 / .791 | .449 / .792 | +5 pts (geometry) |
| B caption relation word (top 300, 94 % of triples) | 2.108 / .497 | – | + whole-image CLIP: 1.978 / .520 | −.13 nats, +2 pts |
| C caption direction (given relation word) | .159 / .936 | – | + whole-image CLIP: .154 / .939 | +.3 pts |

- Captions, the only supervision the model gets, fix role order from the nouns and the relation word in 94 % of triples, and the image adds +.3 pts:
  **there is no direction signal in the training captions for any readout to learn.** Reverse ≥ .65 is out of reach from caption supervision.
- Relation labels: the image adds a real but small amount (.13–.18 nats; most of it geometry + crops, not class pairs). The whole-image probe B has no
  localisation, so it is a lower bound.
- Against the go/no-go rule (≥ .3 nats or ≥ 5 pts on ambiguous directions): image-side direction just meets 5 pts, but on PSG labels, not on captions;
  predicate info is below .3 nats. Verdict: **no-go for direction; weak for relation labels** (expected effect on SC replace-rel small).

## 6. Data and code
- `tools/tn/diag_run.py` parts: gamma, d1 (exact interaction share via a null word and per-word variants), d2 (batch losses,
  incentive, gradient norms), d3 (ψ heatmap vs image-level PMI), pairs (text-only / pooled / full / rel-off per item), examples.
- `results/tn/diag/*.json`; configs `results/tn/diag/{g1sp_scpsg,ltneg_pairs}.yaml`; chains `chain.sh`, `chainC.sh`, `chainD.sh`; `tools/tn/diag_fix.py` → `fix_g1sp.json` (§5.1).
- Sanity: d1 all-null caption → 0 exactly; head vs encoder max diff 7.7e-7; d1 ltneg full rsum 325.9 reproduces the logged 325.1
  (tie handling).

## 7. Report: why relations are not identifiable (2026-12-10)


Report, 2026-12-10. Evidence: diagnosis §5.2–5.4 (`docs/tn/diagnosis.md`), steps 7B–9. Branches tn-diagnosis, tn-step10.

### 1. Claim (corrected 2026-12-10, after the geometry-only probe)

On COCO captions with PSG graphs, **no training loss can choose** a role-based reading of relations (for "riding": subject above object) over a
noun-based one (a person on an animal). Both explain the training pairs equally well, because the nouns already fix the roles: the image
carries almost no information about the relation beyond the nouns. The two readings differ only on arrangements the data does not contain,
which is what ARO, SVO-swap and Winoground test. **The choice must come from the architecture.** Our model makes the noun-based shortcut
available, so it takes it. The earlier wording ("no architecture can ground relations") was wrong: a relation head that cannot see the
nouns can learn the role-based reading from ordinary data. Geometry alone predicts direction as well as the nouns do (§3).

### 2. Argument

**Optimal scores factorise.** Write a caption as nouns n plus relation r (word and role order).
- Likelihood objectives (captioner, literal, left-to-right) are optimised by p(c | I) = p(n | I) · p(r | n, I).
- InfoNCE is optimised, up to a per-caption constant, by the critic PMI(c; I) = log p(c | I) / p(c) (van den Oord et al. 2018;
  Poole et al. 2019).
- In both cases the image-dependent relation term is log p(r | n, I) / p(r | n). Its expected size is the conditional mutual information
  I(r; I | n).
- So **the loss improvement that relation-aware scoring can give over relation-blind scoring is bounded by I(r; I | n) in the training
  distribution**: exactly for likelihood, and through the InfoNCE ≤ MI bound for contrastive training. If I(r; I | n) ≈ 0, relation-blind
  and relation-aware models are observationally equivalent on the training data. This is non-identifiability in the strict sense.

**Mechanism per objective.**
- InfoNCE: the gradient on a relation parameter θ is Σ_j (p_ij − δ_ij) ∂s(c_i, I_j)/∂θ. It is non-zero only when an image in the batch
  competes on the nouns and differs in the relation. Measured relation share of the gradient: 0.005 (random batches), ×1.9 with
  class-overlap batches. Relation parameters stop moving after ~10 epochs.
- Likelihood: the caption context predicts the relation word, so the gradient goes into the language prior and not into image use.

### 3. Evidence

**The data (training pairs → held-out test).**

| quantity | given the nouns (+ relation word) | what the image adds |
|---|---|---|
| caption direction (who is subject), trained probe | 93.6 % fixed | +0.3 pts |
| caption direction, count estimate | 80 % fixed | – |
| PSG image-graph direction, given predicate | 87–89 % fixed | +2.6 pts (+5 on the 44 % ambiguous edges; geometry) |
| caption relation word (top 300) | top-1 .50, 2.11 nats | −0.13 nats (whole-image CLIP; no localisation) |
| PSG predicate (56) | top-1 .51, 1.57 nats | −0.18 nats (geometry + crops) |

**Every objective fails on direction.** Graph choice from the structural term (.5 = chance):

| objective | rsum PSG | relabel | reverse |
|---|---|---|---|
| InfoNCE, G1SP (7E) | 361.5 | .44–.48 | .54–.55 |
| literal likelihood, no contrast (8A) | 191.8 | .70 | .56 |
| transformer captioner, no contrast (8A) | 398.9 | .55 | .51 |
| prediction / left-to-right likelihood through the CCG TN (8B, 8D) | image collapses or language prior | – | – |
| positive-only ML of the relation factor (step 9, 2 seeds) | 333–345 | .44–.51 | .41–.42 |

**What the model learns instead.**
- The text TN learns order from the swapped-caption negatives, which vary order on the text side only. Order therefore becomes a
  caption-plausibility prior: with the image ignored, ARO-Rel .572 vs .575, ARO-Att .764 vs .737, SVO swap .993 vs .995. In the direct
  word path model (step 4c / run 1), the tree half alone scores rsum 3.6 but swap_full .996.
- The readout learns edge presence and label frequencies: corr(log π, mean log ψ) = −.66.

**Geometry alone carries the roles** (`tools/tn/s12_geomdir.py`, tn-step10; no class input; PSG test edges, direction given predicate):
geometry 85.4 % (geometry + crops 86.7 %) vs nouns 86.8 %; on the 44 % noun-ambiguous edges 75.9 % vs nouns 74.1 %. Per predicate: on .92,
over .94, standing on .98, sitting on .93, holding .93, parked/driving/walking on .98–1.0, looking at .78. Symmetric predicates are near
chance, as expected: beside .63, attached to .64. So the role-based hypothesis is in the data, carried by the image geometry; what is
missing is any loss pressure to prefer it over the noun shortcut.

**The one thing that worked supplies the missing information.** Image-side graph negatives (7B G1N: relabel .91, reverse .84, rsum −9)
are the true graph with one relation relabelled or reversed and the nouns kept. They make I(r; I | n) large in the training set by
construction. That is data, not a model fix (user decision 2026-12-10).

### 4. Thesis reading

- **Requirement I made concrete.** Shared relation generators are identified only on training diagrams whose noun context does not
  already fix them: ~6 % of caption triples for direction. This is a property of the graph family's training distribution. It is
  independent of the generator family (tensor network, CLIP, transformer captioner) and of the readout.
- **Requirement R.** Benchmarks that ask the counterfactual (ARO, SVO-swap, Winoground) test a distribution the training data never
  contains. Where a text prior can answer them (ARO, SVO), they measure the prior.
- **Earlier conclusions.** This supports "structure, not quantumness, drives accuracy" and sharpens it: structure helps only where the
  data identifies it.

### 5. Prior work and what may be new

Known:
- Contrastive retrieval does not need word order (Yuksekgonul et al. 2023, ARO/NegCLIP).
- The predicate given the object classes is dominated by frequency (Zellers et al. 2018 Neural Motifs; Tang et al. 2020 TDE).
- Many benchmarks are solvable blind (Hsieh et al. 2023 SugarCrepe; Lin et al. 2023/24 VisualGPTScore; Udandarao et al. 2025).
- The second modality often adds little beyond unimodal evidence (Hessel & Lee 2020).
- Spatial words are rare and ambiguous in captions (Kamath et al. 2023 "What's up").
- Multimodal contrastive learning identifies the shared latent block (Daunhawer et al. 2023).

Closest work: Chen et al. 2025, "Understanding Hardness of Vision-Language Compositionality from a Token-level Causal Lens"
(arXiv:2510.26302, preprint).
- They prove that the CLIP objective admits pseudo-optimal text encoders that are insensitive to SWAP/REPLACE/ADD ("composition
  nonidentifiability") and propose iterated negative mining.
- Their argument is about the solution set of the contrastive objective.

Plausibly new here (no paper found that states it; this is a negative search, not proof of absence):
1. The bound is loss-independent: relation-aware gain ≤ I(r; I | n), covering likelihood and captioning objectives as well as InfoNCE.
2. That conditional information is *measured* on a real training corpus with trained probes: +0.3 pts for caption direction, 0.13–0.18
   nats for relation labels.
3. A matched controlled comparison across five objectives, plus text-side vs image-side counterfactuals: text-side ones teach a prior,
   image-side ones ground.

Counterpoints to address: Li et al. 2025 (generative MLLMs beat CLIP with the same encoder; they attribute it to architecture) and
Kamath et al. 2023 (the text encoder is the bottleneck).

### 6. Caveats

- One corpus (COCO captions, PSG graphs, our CCG caption-graph heuristic).
- The probes are lower bounds on I(r; I | n): small MLPs; the caption probe uses the whole image without localising objects.
- The bound concerns what the training loss rewards, not what an architecture can represent. A noun-blind relation head (geometry + crops of
  the aligned boxes, shared over classes) removes the shortcut. Then the role-based reading is the only one that explains the relation words,
  and it transfers to reversed scenes by construction. This is the model change the result points to (thesis: requirement I fails for the
  data, so the generator family must supply the bias). Risk: in step 9 the contrastive loss switched the structural term off (γ ≈ .01).
  The head needs its own positive-only term and must be evaluated on its own, not only through γ.

### 7. Cheapest next tests

0. **Model change:** a noun-blind geometry/crop relation head in the structural readout, trained by positive-only likelihood of the caption
   relation words. One seed vs G1SP; pass: reverse ≥ .65, relabel ≥ .60, SC-PSG replace-rel +.03.

1. The same probes on a second corpus (Visual Genome region descriptions; a LAION subset). Do they show the bound is a property of
   caption data and not of COCO?
2. A localised caption probe, aligning caption nouns to PSG objects. Is the +0.3 pts an artefact of using the whole image?
3. Dose–response: train G1SP with image-side counterfactuals mixed at rates that set I(r; I | n) to chosen values. Does relabel and
   reverse accuracy track the measured information? This is an analysis of the bound, not a model fix.

References (verified to exist; author lists partly from memory where marked in the literature check): arXiv:2210.01936, 1711.06640,
2002.11949, 2306.14610, 2306.01879, 2506.08227, 2010.06572, 2310.19785, 2303.09166, 2510.26302, 2411.05195, 2305.14897; van den Oord et
al. 2018 (arXiv:1807.03748); Poole et al. 2019 (arXiv:1905.06922).

