# Step 7E: centred, generator-tied relation readout; is composition vs recall a trade-off?

**Status: PSG part done (G1SP 2 seeds, G1SC 1 seed, oracle). REACT++ full-COCO port (B0 / B0S0) running on the cluster.**
Code: tn-step7b f50d44f (PMI form, tie, rel_off), 8c2e256 (soft-graph port, oracle tool). Plan: user approval 2026-11-30.

## 1. Questions
1. Make relations actually used by the structural readout (7D), without hard negatives: remove the learned "more edges is better"
   bias (centring) and share the predicate embedding with the image TN's relation generator (tying).
2. Is there a real trade-off between composition and recall, or is it this setting?

## 2. Model change
Each ordered object pair carries a label l in {none, predicates}. The relation factor is a likelihood ratio,
  psi(r, j, j') = p(l | r) / pi(l),   log psi = s(r, l) - log sum_l' pi(l') e^{s(r, l')},
with pi the label frequencies over ordered object pairs of the graphs and s(r, l) = <V w_r, q_l> (q_none learned). Then
E_pi[psi] = 1 for every relation word: a random object pair is neutral; a matching edge gains and a mismatch costs by the same
normalisation. Pairs involving the empty object have psi = 1; parallel edges average.
Tie: q_p = W_t (m_p - mean m), m_p = the image TN's own modifier (R_p = A diag(m_p) B); no free q_p, readout gradients reach m_p.
Checks (tools/tn/s7d_check.py, ALL OK): message passing = brute force (2e-7), E_pi[psi] = 1 (2e-7), gradients reach m_p,
rel_off = alignment only exactly, gate-weighted soft objects = brute force (9e-7); old v2 readout bit-identical to 5b699c5.

## 3. Oracle: does correct relation identity pay on this retrieval data? (`tools/tn/s7e_oracle.py`, eval only)
On the trained alignment-only checkpoints (G1S0), add a perfect relation compatibility s(r, p) = beta * match(word, GT predicate)
in the PMI form. rsum on the 2,170-image PSG pool, seed 0 / seed 1:

| beta | correct predicate | any edge (identity ignored) | shuffled predicate names |
|---|---|---|---|
| 0 | 356.6 / 354.0 | — | — |
| 0.5 | **359.0 / 355.0** | 356.0 / 350.7 | 356.5 / 353.7 |
| 1 | 356.5 / 354.1 | 350.9 / 329.6 | 356.1 / 352.8 |
| 2 | 347.4 / 333.8 | 319.9 / 252.9 | 350.1 / 341.4 |
| 4 | 287.1 / 207.3 | 246.4 / 162.4 | 310.8 / 244.8 |

- Correct identity beats both controls, so it carries real signal, but at most +1 to +2.4 rsum (seed noise level).
- Strong relation weights hurt: the GT image graphs miss many relations the captions mention, so positives pay no-edge costs.
- Literature agrees that COCO-style retrieval is solvable as a bag of words (Yuksekgonul et al., ICLR 2023, arXiv 2210.01936);
  trade-offs are reported for some fine-tuned models, not as a law (arXiv 2406.09388); CLIC (NeurIPS 2025, arXiv 2505.24424)
  improves both.

## 4. Results (PSG ground-truth graphs, G1 recipe, no graph negatives)
rel_off = the same checkpoint with psi = 1 at evaluation. SC = SugarCrepe on the PSG-graph items.

| run | readout | rsum | rsum rel_off | γ | SC repl rel / obj / att | SC swap obj / att |
|---|---|---|---|---|---|---|
| R0 | frozen CLIP | 340.6 | — | — | .371 / .692 / .389 | .426 / .348 |
| G1 | graph TN, pooled | 332.4 | — | — | .405 / .776 / .427 | .371 / .372 |
| G1S0 (7D) | alignment only | 355.3 (356.6 / 354.0) | — | .31 / .84 | .421 / .764 / .339 | .411 / .475 |
| G1S (7D) | relations, v2 | 332.2 (301.4 / 363.0) | — | .49 / .37 | .362 / .791 / .314 | .347 / .379 |
| G1SP | relations, PMI + tie | **359.7** (361.5 / 357.8) | 352.1 / 351.1 | .32 / .65 | .398 / .763 / .358 | .367 / .455 |
| G1SC | relations, PMI, untied | **363.5** (1 seed) | 353.9 | .34 | .424 / .782 / .375 | .475 / .443 |

Graph choice on the structural term alone (P(clean graph beats corrupted)), G1SP s0 / s1, G1SC:

| corruption | G1SP s0 | G1SP s1 | G1SC |
|---|---|---|---|
| relabel predicate | .48 | .44 | .36 |
| reverse relation | .55 | .54 | .55 |
| drop relation | .80 | .83 | .84 |
| add random relation | .19 | .16 | .10 |
| wrong object class | .74 | .75 | .73 |

## 5. What it means
- **Centring makes the relation readout trainable and seed-stable.** Seed spread 3.7 rsum (G1SP) vs 61 (G1S v2), and both PMI runs
  beat the alignment-only readout (+4.4 G1SP mean, +8.2 G1SC). The relation term is used: switching it off costs 7.6 to 9.6 rsum.
- **What is used is edge presence, not predicate identity or direction.** The structural term prefers graphs with more (random)
  edges (add-relation .10-.19) and does not prefer the true predicate (relabel .36-.48) or direction (reverse ~.55). SugarCrepe
  replace-relation does not improve (.398 / .424 vs .421 alignment-only). The likelihood-ratio form removes the size bias but not the
  "related vs unrelated" reading: a caption relation does imply that its two objects are related, which retrieval rewards.
- **Tying to the image generator does not help** (359.7 vs 363.5 untied, 1 seed): sharing m_p constrains the readout without adding
  training signal for predicate identity.
- **Composition vs recall is not intrinsic.** The oracle shows correct relation identity helps recall slightly; it never costs
  recall at a calibrated weight. In our setting, retrieval on COCO/PSG barely rewards relation identity (<= +2.4 rsum even when
  perfect), so the contrastive loss cannot identify it (thesis requirement I: the training objective, not the architecture, is the
  bottleneck for relation generators). Earlier "trade-offs" came from over-weighted or noisy relation evidence, not from
  composition itself.
- **Next (needs approval):** train p(l | r) by maximum likelihood on positive pairs (the image's own predicate between the objects the
  caption nouns align to, under the readout's posterior alignment): positive-only, no negatives, and it targets exactly the part
  retrieval leaves unidentified.
