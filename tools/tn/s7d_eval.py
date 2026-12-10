"""Step 7D: graph choice and per-error cost with the FULL score (pooled cosine + gamma * structural readout) on the PSG ∩ coco5k test
images, for an ImageGraphTN checkpoint with vision.struct_readout (as s7_graphchoice.py / s7_corrupt.py, which score the pooled
vector only). Also reports the learned gamma, the structural term alone (graph choice on S), and caption-graph coverage.
  PYTHONPATH=. python tools/tn/s7d_eval.py <out.json> <ckpt.pt> [seed]"""
import sys, json, random, torch
import numpy as np, pandas as pd
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
from modules.models.fusion.caption_graph import REGISTRY
sys.path.insert(0, str(Path(__file__).parent))
from s5e_gap_breakdown_lib import encode

ck, seed = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
MODE = sys.argv[4] if len(sys.argv) > 4 else 'default'   # step 8A: 'pmi' = the literal PMI score alone (LiteralReadout)
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
ansatz, image_model, text_model, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(text_model, pd.concat([tr, va], ignore_index=True))
CheckpointManager.load_model(ck, image_model, text_model, DEV)
text_model.to(DEV).eval(); image_model.to(DEV).eval(); m = image_model; st = m.struct
te = de.compile_text('coco_psg')
text_model.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
start = G['obj_start'].tolist(); n_cls, n_pred = len(G['class_names']), len(G['predicate_names'])
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
rows = [row_of[int(Path(str(f)).stem)] for f in te['file_name']]
ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
caps = [(e, s) for es, ss in zip(te['captions_einsum'], te['captions_symbols']) for e, s in zip(es, ss)]
img_of = np.array([i for i, ss in enumerate(te['captions_symbols']) for _ in ss])
X = torch.tensor([[float(r)] for r in rows], device=DEV)
cov = np.mean([len(REGISTRY.get(id(s), ([], []))[1]) > 0 for _, s in caps])
res = {'ckpt': ck, 'mode': MODE, 'gamma': float(getattr(st, 'gamma', float('nan'))), 'coverage_triples': float(cov), 'relations': getattr(st, 'relations', None)}
print('gamma', res['gamma'], 'coverage', cov, 'mode', MODE, flush=True)

@torch.no_grad()
def full_scores(pairs_img=None):
    # pooled cos (captions x images) + gamma S, for all captions vs all test images
    I, C, io, _ = encode(ev, de.get_loader(te, split='coco_psg'), mapper)
    sim = C @ I.T
    if MODE == 'pmi' or getattr(st, 'nce', True) is False: sim = torch.zeros_like(sim)   # literal / captioner arms: pooled branch unscored
    fn = st.pmi_matrix if MODE == 'pmi' else getattr(st, 'eval_logits', st.logits)
    S = torch.cat([fn(caps[j:j + 64], X) for j in range(0, len(caps), 64)])
    return sim, S
def recall(L):
    io = torch.from_numpy(img_of).to(L.device); pos = L.gather(1, io.view(-1, 1))
    neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io] = False
    g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
    return ((10 - g) / (t + 1)).clamp(0, 1).cpu().numpy()
sim0, S0 = full_scores(); L0 = sim0 + S0; r0 = recall(L0)
res['clean'] = {'t2i_R10_full': float(r0.mean()), 't2i_R10_pooled': float(recall(sim0).mean()), 't2i_R10_struct_only': float(recall(S0).mean())}
def rsum(L):   # step 10: tie-neutral R@1/5/10 both directions (i2t: best of the image's captions) -> dict + rsum (x100)
    io = torch.from_numpy(img_of).to(L.device); out = {}
    pos = L.gather(1, io.view(-1, 1)); neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io] = False
    g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
    for k in (1, 5, 10): out[f't2iR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    LT = L.T; ispos = torch.zeros_like(LT, dtype=torch.bool); ispos[io, torch.arange(len(L))] = True
    best = LT.masked_fill(~ispos, float('-inf')).amax(1, keepdim=True)
    g = ((LT > best) & ~ispos).sum(1).double(); t = ((LT == best) & ~ispos).sum(1).double()
    for k in (1, 5, 10): out[f'i2tR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    out['rsum'] = 100 * sum(out[k] for k in list(out)); return out
res['clean']['rsum_pooled'] = rsum(sim0); res['clean']['rsum_full'] = rsum(L0)
print('clean', res['clean'], flush=True)
idx = torch.arange(len(caps), device=DEV); io_t = torch.from_numpy(img_of).to(DEV)
has_rel = np.array([len(m.rel[r]) > 0 for r in rows])
for kind in ('relabel', 'reverse', 'drop_rel', 'add_rel', 'wrong_cls', 'drop_obj'):
    rng = random.Random(seed); applied = np.zeros(len(rows), dtype=bool); cls0 = m.cls.clone()
    for i, r in enumerate(rows):
        objs, rr = list(range(start[r], start[r + 1])), list(m.rel[r]); n = len(objs)
        if kind in ('relabel', 'reverse', 'drop_rel') and rr:
            e = rng.randrange(len(rr)); s_, o_, p_ = rr[e]
            if kind == 'relabel': rr[e] = (s_, o_, rng.choice([q for q in range(n_pred) if q != p_]))
            elif kind == 'reverse': rr[e] = (o_, s_, p_)
            else: del rr[e]
        elif kind == 'add_rel' and n > 1:
            s_, o_ = rng.sample(range(n), 2); rr.append((s_, o_, rng.randrange(n_pred)))
        elif kind == 'wrong_cls' and n:
            j = objs[rng.randrange(n)]; m.cls[j] = rng.choice([c for c in range(n_cls) if c != int(cls0[j])]); applied[i] = True; continue
        elif kind == 'drop_obj' and n > 1:
            j = rng.randrange(n); objs = objs[:j] + objs[j + 1:]; rr = [(a - (a > j), b - (b > j), p) for a, b, p in rr if j not in (a, b)]
        else:
            continue
        applied[i] = True; m.set_graph(r, objs, rr); st.override[r] = (objs, rr)
    sim1, S1 = full_scores(); L1 = sim1 + S1
    # graph choice: each caption, its own image's corrupted graph vs the clean one (full score and structural term alone)
    a = applied[img_of]
    pos, negs = L0[idx, io_t], L1[idx, io_t]; ps, ns = S0[idx, io_t], S1[idx, io_t]
    win = lambda p, q: float((((p > q).float() + 0.5 * (p == q).float()).cpu().numpy()[a]).mean()) if a.any() else None
    r1 = recall(L1)
    res[kind] = {'n_images': int(applied.sum()), 'graph_choice_full': win(pos, negs), 'graph_choice_struct': win(ps, ns),
                 't2i_R10_drop_applied': float((r0[a] - r1[a]).mean()) if a.any() else None}
    print(kind, res[kind], flush=True)
    for r in rows: m.set_graph(r, range(start[r], start[r + 1]), m.rel[r])
    st.override.clear(); m.cls.copy_(cls0)
json.dump(res, open(sys.argv[1], 'x'))
