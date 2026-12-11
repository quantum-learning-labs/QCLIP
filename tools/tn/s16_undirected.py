"""Step 13.1: does the noun-blind geometric head (step 11) keep caption-role reversal when the image graph carries no direction?
Test-time only, PSG test pool (coco_psg): every image-graph edge (s, o, p) is flipped to (o, s, p) with probability 1/2 (seeded), so
edge direction holds no information; objects, classes, boxes and predicates are unchanged. Reports, clean vs scrambled (per seed):
caption reversal (as s13_capreverse.py: logit / S / G, all and noun-ambiguous) and the tie-neutral rsum of the full score.
  PYTHONPATH=. python tools/tn/s16_undirected.py <out.json> <ckpt.pt> [n_seeds]"""
import sys, json, random, collections, torch
import numpy as np, pandas as pd
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
from modules.models.fusion.caption_graph import REGISTRY
sys.path.insert(0, str(Path(__file__).parent))
from s5e_gap_breakdown_lib import encode

out, ck = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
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
start = G['obj_start'].tolist(); row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
rows = [row_of[int(Path(str(f)).stem)] for f in te['file_name']]
has_geo = getattr(st, 'geo', None) is not None
seen = collections.Counter()
for ss in tr['captions_symbols']:
    for s_ in (ss if ss and isinstance(ss[0], list) else [ss]):
        g = REGISTRY.get(id(s_))
        if g: seen.update((g[0][a][1], r, g[0][b][1]) for a, r, b in g[1])
items = []
for r, es, ss in zip(rows, te['captions_einsum'], te['captions_symbols']):
    for e, s_ in zip(es, ss):
        g = REGISTRY.get(id(s_))
        if not g or not any(a != b for a, _, b in g[1]): continue
        amb = any(g[0][a][1] == g[0][b][1] or seen[(g[0][b][1], rr, g[0][a][1])] > 0 for a, rr, b in g[1] if a != b)
        items.append(((e, s_), r, amb))
amb = torch.tensor([i[2] for i in items])
caps = [(e, s) for es, ss in zip(te['captions_einsum'], te['captions_symbols']) for e, s in zip(es, ss)]
img_of = np.array([i for i, ss in enumerate(te['captions_symbols']) for _ in ss])
ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
Xall = torch.tensor([[float(r)] for r in rows], device=DEV)
fn = getattr(st, 'eval_logits', st.logits)
print('items', len(items), 'ambiguous', int(amb.sum()), 'gamma', float(st.gamma), 'geo', has_geo, flush=True)

@torch.no_grad()
def reversal(chunk=256):
    def run(reverse):
        L, S, Gg = [], [], []
        for i0 in range(0, len(items), chunk):
            it = items[i0:i0 + chunk]; cs = [c for c, _, _ in it]
            X = torch.tensor([[float(r)] for _, r, _ in it], device=DEV); saved = {}
            if reverse:
                for _, s_ in cs:
                    g = REGISTRY[id(s_)]; saved[id(s_)] = g; REGISTRY[id(s_)] = (g[0], [(b, r, a) for a, r, b in g[1]])
            try:
                l = st.logits(cs, X).diagonal(); L.append(l.cpu()); S.append(st._S.diagonal().cpu())
                Gg.append(st._G.diagonal().cpu() if has_geo else torch.zeros_like(l).cpu())
            finally:
                REGISTRY.update(saved)
        return torch.cat(L), torch.cat(S), torch.cat(Gg)
    o, r = run(False), run(True)
    acc = lambda a, b, mk=None: float(((a > b).float() + 0.5 * (a == b).float())[mk if mk is not None else slice(None)].mean())
    return {n: {'acc': acc(o[k], r[k]), 'acc_ambiguous': acc(o[k], r[k], amb), 'mean_margin': float((o[k] - r[k]).mean())}
            for n, k in (('logit', 0), ('S', 1), ('G', 2)) if n != 'G' or has_geo}

@torch.no_grad()
def rsum():
    I, C, io, _ = encode(ev, de.get_loader(te, split='coco_psg'), mapper)
    L = C @ I.T + torch.cat([fn(caps[j:j + 64], Xall) for j in range(0, len(caps), 64)])
    io = torch.from_numpy(img_of).to(L.device); o = {}
    pos = L.gather(1, io.view(-1, 1)); neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io] = False
    g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
    for k in (1, 5, 10): o[f't2iR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    LT = L.T; ispos = torch.zeros_like(LT, dtype=torch.bool); ispos[io, torch.arange(len(L))] = True
    best = LT.masked_fill(~ispos, float('-inf')).amax(1, keepdim=True)
    g = ((LT > best) & ~ispos).sum(1).double(); t = ((LT == best) & ~ispos).sum(1).double()
    for k in (1, 5, 10): o[f'i2tR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    o['rsum'] = 100 * sum(o.values()); return o

res = {'ckpt': ck, 'n': len(items), 'n_ambiguous': int(amb.sum()), 'gamma': float(st.gamma),
       'gamma_g': float(st.geo.gamma) if has_geo else None}
res['clean'] = {'reversal': reversal(), 'rsum': rsum()}; print('clean', json.dumps(res['clean']), flush=True)
for sd in range(NS):
    rng = random.Random(sd); nflip = ntot = 0
    for r in sorted(set(rows)):
        rr = []
        for s_, o_, p_ in m.rel[r]:
            f = rng.random() < 0.5; nflip += f; ntot += 1; rr.append((o_, s_, p_) if f else (s_, o_, p_))
        objs = range(start[r], start[r + 1]); m.set_graph(r, objs, rr); st.override[r] = (objs, rr)
    res[f'scrambled_{sd}'] = {'flipped': nflip, 'edges': ntot, 'reversal': reversal(), 'rsum': rsum()}
    print(f'scrambled_{sd}', json.dumps(res[f'scrambled_{sd}']), flush=True)
    for r in sorted(set(rows)): m.set_graph(r, range(start[r], start[r + 1]), m.rel[r])
    st.override.clear()
json.dump(res, open(out, 'x'), indent=1)
