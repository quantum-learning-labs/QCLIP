# Step 8C: generative readout on the benchmarks, and three fixes for what 8B found

Step 8B (docs/tn/step8b.md) trained the CCG-tree text TN by word prediction through the cavity readout instead of by contrast.
It found two problems:
- With a trainable image encoder, the image collapses onto one direction (the readout becomes a text-only language model).
- With a frozen image, only the language prior is learned.

8C asks two questions:
- Is the zero-shot generative score useful on the compositional benchmarks anyway?
- Do three targeted fixes remove the problems?

All runs are on the PSG pool (G1 recipe), unless the B0 rows say REACT++. They are single seeds.

## 8C-0: zero-shot generative score on the benchmarks (tools/tn/s8c_gen_bench.py)

Setup:
- Model: a trained contrastive model plus an untrained cavity readout.
- Score: PMI of the caption words under the image against a null image, either in context (one word masked) or context-free.
- Combination: combo = z(cos) + z(PMI).
- Gotcha: REACT models must be scored with the eval graph files (`--set vision.graph_path=data/react/graphs_eval_tw1.pt --set vision.crops_path=data/react/crops_eval.pt`). Without them, test images index training graphs and every score is at chance.

| model / test | cosine | best generative | combo |
|---|---|---|---|
| G1, SC-PSG swap-object | .356 | .436 (n 101) | .396 |
| G1, SC-PSG replace-object | .782 | .677 | .805 |
| G1, SC-PSG replace-relation | .426 | .367 | .419 |
| B0, ARO-Att (1000) | .704 | .717 | .725 |
| B0, ARO-Rel (1000) | .573 | below cos | blind prior .593 |
| B0, SVO-std | .829 | .779 | |
| B0, SC swap-object | .410 | | .451 |
| B0, SC replace-attribute | .468 | | .497 |
| B0, Winoground text | .149 | | .162 |

Verdict:
- The generative score alone is below cosine almost everywhere.
- Combinations add +.01 to +.04, and no single one is beyond about 2 SE.
- The mean-image null breaks on swap tasks.

## Fix 1: product of experts, splitting the language prior from the image (cavity.py `poe=True`)

8B's collapse comes from a constant image turning the readout into a language model. Fix 1 separates the two:
- **Prior expert:** sees a fixed probe direction only. Its parameters are trained by their own cross-entropy, and it is detached from the shared TN.
- **Residual expert:** reads the image centred on the batch mean, scaled by 1/‖G^T v_I‖. A constant image therefore contributes exactly 0, so the residual cannot become a language model.
- **Loss:** CE(sg(prior) + residual) + CE(prior), as in RUBi (Cadene et al., 2019) and Clark et al. (EMNLP 2019).

Run tn_s8c_poe_s0: G1 warm start, image trainable, ctx-free, 60 epochs.

| ctx-free eval | epoch_init | last |
|---|---|---|
| image effective rank | 10.64 | 8.09 |
| length of the mean unit image vector | .284 | .741 |
| PMI per word | .22 | .31 (frozen-image P1cf2: .77) |
| PMI-sum retrieval rsum | 68 | 15.9 |

**Negative.** The image still collapses:
- The residual is invariant to the direction all images share, so nothing anchors it, and the images drift onto it.
- Prediction through the cavity remains too weak a signal to keep images apart.

## Fix 3 diagnostic: do InfoNCE and prediction gradients conflict? (tools/tn/s8c_gradconf.py)

Method: cosines between the per-batch gradients of InfoNCE and of the prediction losses on the shared parameters (text banks densified, other text parameters, image encoder), over 8 batches.

| start | cos(nce, pred) | cos(nce, poe) | ratio pred / nce | ratio poe / nce |
|---|---|---|---|---|
| cold | +.25 ± .19 | +.47 ± .17 (image +.88) | .22 | .34 |
| trained G1 | −.005 ± .07 | −.009 ± .06 | 1.57 | 1.52 |

**No conflict.** The prediction gradients are aligned with InfoNCE at initialisation and orthogonal to it at the contrastive optimum.

So the cold joint run P2 (InfoNCE + prediction, rsum 79, about 6× slower) did not fail through an initial gradient conflict. The damage builds up along the trajectory, plausibly through the same collapse direction as fix 1.

## Fix 2: does the image hold word information that the pooled state loses? (tools/tn/s8c_objprobe.py)

Setup:
- Frozen G1 features, linear probes, softmax within each word class of the cavity vocabulary.
- Trained on the train split, scored on the coco_psg pool.
- PMI against the train unigram; rsum by PMI-sum retrieval.

| features | PMI / word | PMI-sum rsum |
|---|---|---|
| CLIP global (512) | .974 | 280.2 |
| CLIP object crops, mean + max (512) | .927 | 263.5 |
| pooled TN image vector (128) | .852 | 212.7 |
| TN object leaves, mean + max (32) | .702 | 158.9 |
| TN object leaves, mixture over objects | .668 | 183.1 |

**Fix 2 is not supported:**
- The TN's object leaves carry *less* word information than the pooled state, because the 512→32 projection discards it.
- The trained cavity readout on the frozen G1 image (.77) is close to the best linear readout of the pooled vector (.85), so the readout is not the bottleneck either.

**Fundamental point:** with the information held fixed, a per-word generative score is a weaker retrieval score than the contrastive cosine. Even a free readout of the CLIP global vector reaches PMI-sum rsum 280, against G1's cosine 332.

## Fix 3 training test: warm G1 + InfoNCE + PoE vs InfoNCE only

Runs, both from G1 with lr 3e-4, gradient clip 1, 60 epochs, on the same schedule:
- tn_s8c_ncepoe_s0r: InfoNCE + PoE (ctx-free, weight 1);
- tn_s8c_nceonly_s0r2: InfoNCE only (the control).

Scores:
- Retrieval: coco_psg test rsum at best.pt (selected by val mrr).
- SC on the PSG items: cosine score; the PoE readout adds no logit under `nce: true`.

| run | rsum (best epoch) | swap-obj | swap-att | replace-obj | replace-att | replace-rel |
|---|---|---|---|---|---|---|
| G1 | 335.6 (137) | .356 | .388 | .782 | .422 | .426 |
| InfoNCE only, best | 329.9 (39) | .366 | .399 | .759 | .419 | .404 |
| InfoNCE only, last | | .366 | .377 | .762 | .388 | .416 |
| InfoNCE + PoE, best | 329.2 (9) | .356 | .348 | .777 | .375 | .416 |
| InfoNCE + PoE, last | | .406 | .315 | .753 | .344 | .413 |

**Negative:**
- PoE leaves retrieval where the control is: val rsum at epoch 59 is 340.0 vs 345.3.
- PoE gives no compositional gain. At the last epoch, against the control:
  - swap-attribute −.06 and replace-attribute −.04;
  - replace-relation and replace-object unchanged;
  - swap-object +.04, on n = 101, which is within noise.
- The orthogonal prediction gradient moves the model without improving the ordering the benchmarks test, and it slightly hurts attribute binding.

## What 8C says

- **Word prediction through the cavity readout is not a usable training signal for the image side of this model.**
  - It collapses the image with or without a separate prior expert.
  - It brings no zero-shot benchmark gain over cosine beyond noise.
  - The limit lies in the score itself (bag-of-words PMI vs contrast), not in the readout or the object detail.
- **For the thesis table (readout axis):**
  - The generative cavity readout is evaluable exactly and cheaply on CCG trees. It is learnable only for the language prior.
  - Under contrast it adds nothing to the ordering, which is consistent with requirement R: contrastive losses see orderings only.
- **Gradient conflict is not the problem:** the losses are aligned at the start and orthogonal at the optimum. Joint training adds no ordering information.
- **The object-level route needs a richer leaf than the current 32-d projection before it can matter.**
