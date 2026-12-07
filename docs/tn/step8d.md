# Step 8D: wider object leaves, and a left-to-right caption likelihood trained through the CCG text TN

8C ended on two open routes (docs/tn/step8c.md). Both were tried here:
- **A, richer object leaves:** the 512→32 projection of the object crops discarded word information (fix-2 probe).
- **B, a sequence-level generative score with the gradient going into the CCG text TN:** the earlier captioner left the TN untrained, because its transformer decoder did the work.

All runs are on the PSG pool (G1 recipe), single seed. Retrieval is coco_psg rsum at best.pt (selected by val mrr). SC-PSG means the SugarCrepe items on PSG graphs, scored by cosine.

## 8D-A: wider object leaves

**Projection probe** (`tools/tn/s8c_objprobe.py --proj`): frozen CLIP crops (mean + max), linear per-class softmax probe, PMI per word against the train unigram.

| crops projected to | PCA variance | PCA PMI / word | random-projection PMI / word |
|---|---|---|---|
| 32 | .56 | .663 | .591 |
| 64 | .68 | .765 | .715 |
| 128 | .80 | .827 | .805 |
| full 512 | 1 | .927 | |

32 dimensions is a real bottleneck. So the G1 recipe was trained cold with `vision.graph_dim=64` (max_tw 2), as tn_s8d_gd64_s0b. The first attempt ran out of memory at epoch 5 (fragmentation). It was rerun with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and its losses were identical to the first attempt.

| run | rsum | swap-obj | swap-att | replace-obj | replace-att | replace-rel | leaves PMI / word | leaves-mixture rsum |
|---|---|---|---|---|---|---|---|---|
| G1 (32-d) | 335.6 | .356 | .388 | .782 | .422 | .426 | .702 | 183.1 |
| 64-d, best (ep 137) | 330.7 | .396 | .377 | .782 | .394 | .418 | .790 | 216.1 |
| 64-d, last | | .366 | .392 | .782 | .381 | .421 | | |

The leaf columns come from the probe on the trained model's own object leaves. For reference, the pooled vector of the same model scores .852 / 217.9.

**Negative for the score:**
- The 64-d leaves do carry more word information: probe PMI rises from .70 to .79, and the object-mixture readout reaches the pooled vector's bag-of-words level.
- Retrieval and every SC-PSG column stay where G1 is, within seed noise (G1 seeds span about 3 rsum; swap-object n = 101).
- So leaf capacity was not what limits composition under the pooled contrastive score: the extra information never reaches the ordering the benchmarks test.

## 8D-B: left-to-right caption likelihood through the CCG text TN

**Model** (cavity.py `ar=k`): log P(c | I) = Σ_i log P(w_i | I, w_<i).
- Slot i's cavity is taken with the earlier words filled in and every later word neutral (word_base), unit-normalised. Training samples k target slots per caption.
- The gradient reaches the text TN banks, the readout, and (unless `detach_image` is set) the image encoder.

**Eval** (`tools/tn/s8d_ar_eval.py`): 1000 random coco_psg captions (seed 0) against all 2170 images, text-to-image.
- ll: the likelihood score.
- cos: the pooled score.
- combo: z(cos) + z(ll).
- Paired logp and PMI per word are taken against the null image.

| model | ll t2i_sum | cos t2i_sum | combo | logp / word | PMI / word | coco_psg rsum |
|---|---|---|---|---|---|---|
| G1 + untrained readout (zero-shot) | 90.2 | 161.9 | 141.4 | −4.03 | .74 | 335.6 |
| AR only, image frozen (tn_s8d_ar2_s0, ar 2, 60 ep) | 91.8 | 36.2 | 54.8 | −2.42 | .39 | |
| AR + InfoNCE, AR does not reach the image (tn_s8d_ar2nce_s0) | 115.7 | 160.1 | 160.3 | −2.09 | .59 | 330.9 |
| InfoNCE only, 8C control | | | | | | 329.9 |

SC-PSG for AR + InfoNCE: .366 / .341 / .767 / .375 / .408. Against the control (.366 / .377 / .762 / .388 / .416) that is attribute −.04, the rest unchanged.

**Negative:**
- Training the likelihood through the TN learns the language prior: logp per word improves by 1.6–1.9 nats, while image information per word *falls* below the untrained readout (.74 → .39 / .59).
- Trained alone, it also destroys the pooled alignment (cosine 162 → 36).
- Joined with InfoNCE, the likelihood score improves to 116 but stays well below cosine (160) and below the bag-of-words probe ceiling of the pooled vector (213). Adding it to cosine changes nothing.

## What 8D says (readout axis of the thesis table)

- **The generative readout is exact and cheap on CCG trees, as a sum or a chain rule. Trained end to end, it is identifiable only for the language prior.**
  - 8B (masked) and 8D-B (left-to-right) agree: the per-word likelihood gradient is dominated by P(w | context), and the image term stays weak.
  - This holds with a frozen image, a trainable image (collapse, 8B/8C), and alongside InfoNCE.
- **Information is not the bottleneck either.** Wider leaves raise the word information in the image graph, but the pooled contrastive score maps it to the same ordering. This is consistent with requirement R: InfoNCE sees orderings only, and both the extra capacity and the generative terms leave the ordering unchanged.
- **Together with 8C, three separate levers fail to move composition under plain retrieval:** the readout (generative vs contrastive), the loss (joint prediction), and the leaf width.
  - What remains untested is a score in which the caption's structure has to be matched by the image's structure, rather than added to a pooled overlap.
  - Step 7D's structural readout was the first version of that idea. Its noun-object alignment raised retrieval (rsum 355 vs G1 332), but its relation term did not improve replace-relation.
  - A binding-sensitive matching, one that pays for a wrong or reversed relation, is the open direction.
