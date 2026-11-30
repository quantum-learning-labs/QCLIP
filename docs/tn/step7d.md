# Step 7D: structural readout (the caption graph contracted into the image graph)

Branch tn-step7b (code 5b699c5 for the normalised readout; v1 = 2f7cab8). Plan: `~/.claude/plans/shiny-doodling-aurora.md`.
User decision (2026-11-29): no hard negatives as the improvement. Relations should enter the score through the architecture, i.e. a
structural readout, trained with plain retrieval. The recipe is the same as every baseline, including its v1 swap negatives.
**Status: done (G1S 2 seeds, G1S0 2 seeds).**

## 1. Summary
- **Readout.** score(c, I) = scale·(cos(s_c, v_I) + γ·S(c, I)) with S = (1/n_nouns)·log E_a[Π φ Π ψ].
  - The expectation is over assignments a of the caption's nouns to the image's objects (or "none").
  - φ = noun-object compatibility; ψ = compatibility of the caption relation with the directed image edges between the assigned
    objects.
  - It is contracted exactly by message passing along the caption's relation forest (cost O(n·m²) per pair).
  - This is a tensor-network readout that joins the two diagrams, where previously two pooled vectors were compared.
- **Size normalisation is essential.**
  - The first version (sum over assignments, ψ = ε + Σ e^s) grew with every object and edge. The structural term then preferred
    bigger graphs (graph choice on S: dropped relation 0.99, added relation 0.005), and training switched it off (γ 0.1 → 0.03).
  - The normalised version (uniform expectation, ψ = 1 without an edge) is used by the model: γ 0.3-0.5.
  - For the thesis readout axis: a contraction readout over graphs of varying size must be normalised for size, or the loss
    cannot use it.
- **Noun-object alignment is the gain.** The alignment-only readout (G1S0, no relations in the readout) reaches rsum 355.3 (2 seeds: 356.6 / 354.0) on the
  PSG pool (1 seed), against 340.6 for frozen CLIP and 332.4 for the pooled graph TN. It is the first TN image side above
  frozen CLIP here.
- **Relations in the readout do not help yet.**
  - G1S: 301.4 / 363.0 (seed 0's pooled path collapsed; the structural term alone carried R@10 0.71).
  - SugarCrepe replace-relation .362, with a weak relation signal in S (graph choice reverse .62, relabel .53-.58).
  - A learned positive edge compatibility still makes extra edges attractive (added-relation graph choice .13-.22).

## 2. Caption graphs
`modules/models/fusion/caption_graph.py`, built from the stored pregroup diagrams (no lambeq).
- Head nouns: type ['n'].
- Relation words: an s/p leg or at least 3 legs, excluding [n, n] words and auxiliaries.
- Arguments: nearest reachable noun to the left and to the right through non-noun words. Cycles are dropped.
- PSG test captions: 99.1% have at least one triple; 1-4 triples per caption. Top relation words: of, with, on, in, sitting, standing,
  holding, at, next, riding.
- Examples: "A man is in a kitchen making pizzas" → (man, in, kitchen), (man, making, pizzas); "A person standing by a stove in a
  kitchen" → (person, standing, stove), (stove, in, kitchen).
- Attachment errors exist (e.g. (kitchen, rolling, dough)).

## 3. Readout and checks
`modules/models/fusion/struct_readout.py`:
- log φ(n, j) = ⟨U w_n, o_j⟩/√D, where w_n is the caption word vector (text bank) and o_j the image object leaf; plus a "none" score ν.
- ψ = 1 + Σ_{edges j→j'} (exp⟨V w_r, q_p⟩ − 1).
- S = log E_uniform / n_nouns. Sparse edges are scattered in; no dense m×m tensors.
- Logit: inside the temperature, so evaluation uses cos + γS.
- Hooks: trainer, InfoNCE, MMEvaluator (retrieval, text choice, SugarCrepe, Winoground).
- `tools/tn/s7d_check.py`: message passing equals brute-force enumeration (3·10⁻⁷, with and without relations); γ = 0 gives zero;
  every parameter and the caption word rows get gradients.
- Readout off: bit-identical to d136ec7. Cost: 0.53 s/step at 2% (G1 0.5); about 12 GB per full run.

## 4. Results (PSG ground-truth graphs; rsum on the 2,170-image PSG pool; SugarCrepe on the PSG-graph items)
| run | readout | rsum | γ | SC replace rel / obj / att | SC swap att / obj |
|---|---|---|---|---|---|
| R0 | frozen CLIP, pooled | 340.6 (339.0 / 342.2) | — | .371 / .692 / .389 | .348 / .426 |
| G1 | graph TN, pooled | 332.4 (335.6 / 329.2) | — | .405 / .776 / .427 | .372 / .371 |
| G1S v1 | + structural, unnormalised | 338.4 (1 seed) | .03 | .407 / .764 / .353 | .425 / .475 |
| G1S | + structural, normalised, relations | 332.2 (301.4 / 363.0) | .49 / .37 | .362 / .791 / .314 | .379 / .347 |
| G1S0 | + structural, normalised, alignment only | **355.3** (356.6 / 354.0) | .31 / .84 | .421 / .764 / .339 | .475 / .411 |

**Full-score graph choice and per-error** (`tools/tn/s7d_eval.py`; graph choice = P(the clean graph beats the corrupted one), full
score / S alone):

| corruption | G1S s0 | G1S s1 | G1S0 s0 | G1S0 s1 |
|---|---|---|---|---|
| relabel predicate | .54 / .53 | .54 / .58 | .48 / .50 | .52 / .50 |
| reverse relation | .62 / .62 | .57 / .62 | .45 / .50 | .48 / .50 |
| drop relation | .76 / .79 | .52 / .89 | .51 / .50 | .50 / .50 |
| add relation | .29 / .22 | .50 / .13 | .48 / .50 | .56 / .50 |
| wrong object class | .82 / .82 | .70 / .69 | .73 / .72 | .73 / .76 |
| drop object | .47 / .47 | .56 / .51 | .56 / .50 | .57 / .62 |

G1S0 seed 1: t2i R@10 full .743, pooled cosine alone .321, structural term alone .437 (γ .84): the alignment readout
carries most of the retrieval, and the two seeds agree within 2.6 rsum (G1S: 61).

## 5. What it means
- **Readout axis.** Replacing the pooled overlap with a contraction of the two diagrams changes what the model can use. The
  alignment part, a sum over noun-object assignments, is what lifts retrieval above the frozen-CLIP baseline. It is still exactly
  and cheaply contractible, because caption graphs are forests (treewidth 1).
- **Normalisation is part of the readout's definition.** An unnormalised contraction carries a size prior the loss cannot exploit
  (cf. the readout-filtering and success-probability view of the thesis: comparing graphs of different size needs a normalised
  quantity).
- **Relations are still under-identified by retrieval.** Even inside the score they add variance (seed spread 61 rsum), not
  accuracy. The learned compatibility drifts positive, rewarding edges in general.
- **Next candidates:**
  - centre the relation compatibility so that it averages zero over predicates (a mismatch must cost as much as a match gains);
  - tie the relation compatibility to the image TN's own R_p instead of a separate q_p;
  - port the alignment readout (G1S0) to the REACT++ full-COCO setup for the full benchmark.
