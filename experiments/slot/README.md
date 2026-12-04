# Structured readouts for ARO / SVO-Probes

Standalone training scripts (run from the repo root with `PYTHONPATH=.`). All use the v1 splits
(`modules/data_pipeline/splits.assign`), positives-only in-batch InfoNCE, no hard negatives, and select on validation.

| script | what |
|---|---|
| `patch_extract.py` | CLIP ViT-B/32 7x7 patch tokens (plain and MaskCLIP) of every ARO crop |
| `patch_extract_svo.py` | the same for the whole SVO-Probes images |
| `siglip_extract.py`, `pool_tokens.py` | SigLIP patch tokens, average-pooled to 7x7 |
| `maskclip_mean.py` | per-crop mean of the MaskCLIP tokens, in the `crop_embeddings.pt` format (VQC `img_path`) |
| `patch_probe.py` | classical structured probe on patch tokens |
| `grid_model_v3.py` | patch-grid model: PEPS over the patch grid (bond D), two-slot readout; `--tokmode mean` control |
| `slot_vqc.py` | two-slot VQC on ARO: noun wires (3 qubits each), adjective / relation circuits, image amplitude-encoded on two slots |
| `slot_svo.py` | two-slot VQC on SVO-Probes: subject and object wires, verb as a 6-qubit circuit; same test sets as v1 |

Example: `python experiments/slot/slot_vqc.py --tokens data/aro/processed/patch_maskclip.pt --data data/aro --out results/slot/aro_L12_k0 --split_seed 0 --seed 0 --lr 0.01 --L 12 --Lrel 12`
