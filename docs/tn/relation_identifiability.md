# Why the TN model cannot identify relations from COCO/PSG captions

Report, 2026-12-10. Evidence: diagnosis §5.2–5.4 (`docs/tn/diagnosis.md`), steps 7B–9. Branches tn-diagnosis, tn-step10.

## 1. Claim (corrected 2026-12-10, after the geometry-only probe)

On COCO captions with PSG graphs, **no training loss can choose** a role-based reading of relations (for "riding": subject above object) over a
noun-based one (a person on an animal). Both explain the training pairs equally well, because the nouns already fix the roles: the image
carries almost no information about the relation beyond the nouns. The two readings differ only on arrangements the data does not contain,
which is what ARO, SVO-swap and Winoground test. **The choice must come from the architecture.** Our model makes the noun-based shortcut
available, so it takes it. The earlier wording ("no architecture can ground relations") was wrong: a relation head that cannot see the
nouns can learn the role-based reading from ordinary data. Geometry alone predicts direction as well as the nouns do (§3).

## 2. Argument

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

## 3. Evidence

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

## 4. Thesis reading

- **Requirement I made concrete.** Shared relation generators are identified only on training diagrams whose noun context does not
  already fix them: ~6 % of caption triples for direction. This is a property of the graph family's training distribution. It is
  independent of the generator family (tensor network, CLIP, transformer captioner) and of the readout.
- **Requirement R.** Benchmarks that ask the counterfactual (ARO, SVO-swap, Winoground) test a distribution the training data never
  contains. Where a text prior can answer them (ARO, SVO), they measure the prior.
- **Earlier conclusions.** This supports "structure, not quantumness, drives accuracy" and sharpens it: structure helps only where the
  data identifies it.

## 5. Prior work and what may be new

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

## 6. Caveats

- One corpus (COCO captions, PSG graphs, our CCG caption-graph heuristic).
- The probes are lower bounds on I(r; I | n): small MLPs; the caption probe uses the whole image without localising objects.
- The bound concerns what the training loss rewards, not what an architecture can represent. A noun-blind relation head (geometry + crops of
  the aligned boxes, shared over classes) removes the shortcut. Then the role-based reading is the only one that explains the relation words,
  and it transfers to reversed scenes by construction. This is the model change the result points to (thesis: requirement I fails for the
  data, so the generator family must supply the bias). Risk: in step 9 the contrastive loss switched the structural term off (γ ≈ .01).
  The head needs its own positive-only term and must be evaluated on its own, not only through γ.

## 7. Cheapest next tests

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
