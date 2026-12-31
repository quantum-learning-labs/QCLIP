# Inductive-bias study: TN vs isometric TN vs VQC on the SVO tree (slot_svo.py `--gen`)

Same caption tree `t = V_verb (x (x) y)` (`--anc 0`), same data and image map, `--readout re`; only the generator family of the
word tensors changes. Question: is the VQC's behaviour explained by the isometry constraint?

## Code (this branch, on top of b25b849)
- `--gen {circuit, iso, free, free_real}`, `--iso_param {qr, exp}`, `--tn_init {haar, near_id}`, `--vmat 1` (deep circuit verbs as
  64x64 matrices), `--unitcheck`, `--dump_items` (per-item std / swap_full margins in the test json).
- Diff vs b25b849 for the flag: 98 insertions, 1 deletion (`git diff --stat`). Defaults reproduce the old code: bit-identical json and
  checkpoints at OMP_NUM_THREADS=1; at 4 threads the old code differs from itself by ~1e-6 (CPU nondeterminism), as does old vs new.
- TN arms log the scale of the raw tensors (`TNSTATS init`, `history[*].tn`, `tn_init_stats`): verb column norms, Frobenius norm,
  noun norms, and for ISO-QR |diag R|. QR and unit nouns are scale-invariant per column but Adam's step is absolute, so the
  effective LR depends on these norms (ISO-QR haar entries ~0.09 vs ~1.4 for ISO-EXP haar).

## Smoke checks (1 epoch, split 0, seed 0, CPU 4 threads; pipeline checks, not results)
| arm | val std | val swap_full cal |
|---|---|---|
| VQC prod (vinit 1) | .714 | .910 (raw .904) |
| ISO-QR | .711 | .894 |
| ISO-EXP | .722 | .877 |
| FREE-C | .755 | .921 |
| FREE-R | .634 | .705 |
| VQC deep L2 Lverb137 vinit 1 (vmat) | .521 | .561 |

## Study config
Common: `--tokens data/svo-probes/processed/svo-probes_maskclip_meantok.pt --feat both --ent crzxx --anc 0 --wtxt 0.75 --tau 0.1
--readout re --batch 256 --epochs 80 --patience 15 --sel cal --dump_items`.

| cell | flags | rich | lazy |
|---|---|---|---|
| VQC-prod | `--L 12 --Lverb 2` | `--vinit 1` | `--vinit 0.01` |
| VQC-deep | `--L 2 --Lverb 137 --vmat 1` | `--vinit 1` | `--vinit 0.01` |
| ISO-QR | `--gen iso --iso_param qr` | `--tn_init haar` | `--tn_init near_id --vinit 0.01` |
| ISO-EXP | `--gen iso --iso_param exp` | `--tn_init haar` | `--tn_init near_id --vinit 0.01` |
| FREE-R | `--gen free_real` | `--tn_init haar` | `--tn_init near_id --vinit 0.01` |
| FREE-C | `--gen free` | `--tn_init haar` | `--tn_init near_id --vinit 0.01` |

- Seeds: training seed S in {0,1,2} on split k runs as `--split_seed k --seed 10*S+k`. This formula is this study's own choice
  (not a repo convention); it pairs every seed across the 12 cells.
- LR pre-stage: split 0, S=0, `--lr {0.003, 0.01, 0.03}` per cell; pick the LR with the best val selection metric
  ((std + swap_full_calibrated)/2 at the selected epoch). Val only, never test. One LR per cell for all seeds and splits.
- Wave 1 = split 0 (36 runs); wave 2 = splits 1-4 (144 runs).
- Primary pair: ISO-QR (haar) vs VQC-prod (vinit 1). Equivalence on calibrated swap_full: wave 1, 95% CI of the paired difference
  inside +-.03; wave 2, TOST (90% CI inside +-.01). std and std_verb reported the same way; per-item Cohen's kappa against the
  within-cell seed ceiling.
- Caveats: "dof-matched" VQC-deep counts raw angles (4,110 per verb >= dim U(64) = 4,096); full Jacobian rank at Lverb 137 is
  unchecked, so the match is an upper bound. Image-map init order differs between the circuit and TN families (seed pairing is
  exact within a family, nominal across).
