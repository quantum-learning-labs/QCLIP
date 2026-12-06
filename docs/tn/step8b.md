# Step 8B: training the decoupled TN by word prediction instead of contrast

## What was tested
- **Model**: the step-8A decoupled text TN. Word vectors `w:<word>` sit in the same 128-d space as phrase outputs. CP rank-128 type tensors do the composition. The output is centred: an all-neutral caption gives 0.
- **Readout: cavity prediction** (`modules/models/fusion/cavity.py`).
  - Mask a word slot (its leaf becomes word_base) and linearise the sentence output in that slot (norms detached).
  - The cavity is c = ∂⟨s_lin, v_I⟩/∂z.
  - P(w | rest, I) = softmax over same-class vocabulary of exp(log_scale)·⟨u_w, c⟩ + b_w.
  - The caption score is the PMI Σ log P(w|I) − log P(w|null), with a learned null image.
- **Two masking regimes, both approved**:
  - single-slot masking (8B-1);
  - `ctx_free`: every word is neutral, so each word is predicted from the image and its tree position only. The backward pass is top-down propagation of the image through the transposed rule tensors (8B-2, cheap form).
- **Exact ctx-free evaluation** (`tools/tn/s8b_ctxfree_eval.py`).
  - Per-slot Jacobians G_i = ∂s_lin/∂z_i at the all-neutral point.
  - The cavity for any image is normalize(G_i^T v).
  - PMI retrieval is computed over the PSG test pool: 2170 images, 10813 captions, tie-neutral.

## Bug found on the way (fixed in f828a12)
- `TNConstraints(init_orth)` re-orthogonalised the weights on every start, including `--init_from` warm starts.
- That scrambled G1's text TN: cosine t2i R@10 went from .724 to .034.
- Runs p1w/p1f/p1s were affected, so their conclusions are void. No other checkpoint config combines init_from with init_orth.

## Results (PSG test pool; reference G1 cosine rsum 332.4)
| run | setup | rsum | t2i R@10 | i2t R@10 | log P/word | PMI/word (nats) |
|---|---|---|---|---|---|---|
| P1 | cold, prediction only | chance | | | | |
| P2 | cold, InfoNCE + prediction (scale 10) | 79.0 | .217 | .244 | | |
| P2s | cold, InfoNCE + prediction (scale 2), ep29 | (R@10 only) | .10 | .11 | | |
| P1s2 | warm G1, single mask, image trainable | collapse | .006 | .004 | | |
| P1c | warm G1, ctx_free, image trainable | collapse | | | | |
| G1 + untrained readout | ctx_free, zero-shot | 119.1 | .517 | .099 | −5.54 | .85 |
| P1cf ep20 | warm G1, ctx_free, image frozen, lr 1e-3 | **158.8** | .559 | .298 | −2.12 | .82 |
| P1cf ep70 / ep150 | same, after divergence (from ep28) | 1.6 / 1.8 | chance | chance | −3.93 / −3.75 | .00 |
| P1cf2 ep59 | same, lr 3e-4, grad clip 1.0 (stable) | 142.3 | .538 | .219 | −2.36 | .77 |

Retrieval score = pmi_sum. P1s2/P2s rows show in-training cosine R@10.

## Findings
1. **Prediction alone collapses a trainable image encoder to the null vector.** This holds from a true G1 start, with and without context (P1s2, P1c).
   - With the image trainable, the cheapest way to lower the loss is a constant image: the text and the bias b_w absorb the language prior.
   - This matches the literature: VL masked-word models under-use the image (Frank et al. EMNLP 2021; Bitton et al. EMNLP 2021). Generative scores need a PMI or null-image correction (Lin et al., VisualGPTScore, ICML 2024).
2. **With the image frozen, all of the training gain is language modelling, not image use.**
   - log P/word improves from −5.54 to −2.1/−2.4.
   - Image information per word (PMI) stays flat or falls: .85 → .82 → .77.
   - The retrieval gain over the zero-shot readout (119 → 142–159) is cross-caption calibration of the language model, not new visual information. The longer, stable run (P1cf2) has lower PMI and lower rsum than the unstable run's ep20 peak.
3. **Zero-shot**: the untrained generative TN readout already scores G1's image space at t2i R@10 .517 (cosine: .724). The tree-structured top-down cavity is a usable score with no training at all.
4. **Prediction added to InfoNCE slows or harms it**: P2 rsum 79 and P2s .11/.10 at ep29, against G1 at .70/.68.

## Verdict
- The prediction objective is no route past contrastive training for this model.
  - It cannot train the image side (collapse).
  - On a frozen image it teaches the text side the prior, not the image.
- Thesis framing (requirement R / I):
  - a likelihood readout is identifiable for the text generators only up to the language prior;
  - its image-dependent part (PMI ≈ .8 nats/word) is fixed by the contrastively trained encoder and does not grow under prediction.
- An image-sensitive generative objective needs an explicit image-contrast term (e.g. the PMI against the null image or other images) in the loss, which is InfoNCE again in another form.

## Artefacts
- Checkpoints: `checkpoints/mscoco/tn/tn_s8b_*`. Evals: `ctxfree_eval_*.json` in each run dir.
- Logs: comp_bridge/logs `tn_s8b_*`, `s8b_cfeval_*`.
