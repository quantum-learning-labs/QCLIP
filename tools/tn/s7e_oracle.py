"""Step 7E: is there a composition / recall trade-off on this data, or is it a learning failure? Oracle relation compatibility on
a trained alignment-only checkpoint (G1S0): psi in the PMI form (E_pi[psi] = 1) with s(r, p) = beta * match(r, p), where match = the
caption relation word's stem equals a token stem of the PSG predicate name, and s(r, none) = 0. Full logits = pooled cosine +
gamma * S, rsum over both directions on the PSG pool (tie-neutral expected recall). Controls:
  edge   : s(r, p) = beta for every predicate (rewards any edge between the assigned objects, not the predicate's identity);
  shuf   : match with the predicate columns permuted (same match statistics, wrong identities).
If 'match' beats beta = 0 and both controls, correct relation identity carries retrieval signal here (no intrinsic trade-off).
  PYTHONPATH=. python tools/tn/s7e_oracle.py <out.json> <ckpt.pt>"""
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

ck = sys.argv[2]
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
pnames = list(G['predicate_names']); P = len(pnames)
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
rows = [row_of[int(Path(str(f)).stem)] for f in te['file_name']]
ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
caps = [(e, s) for es, ss in zip(te['captions_einsum'], te['captions_symbols']) for e, s in zip(es, ss)]
img_of = torch.from_numpy(np.array([i for i, ss in enumerate(te['captions_symbols']) for _ in ss])).to(DEV)
X = torch.tensor([[float(r)] for r in rows], device=DEV)

stem = lambda w: w[:-3] if w.endswith('ing') and len(w) > 5 else (w[:-1] if w.endswith('s') and len(w) > 3 else w)
ptoks = [{stem(t) for t in p.replace('-', ' ').split()} for p in pnames]
match = lambda w: torch.tensor([float(stem(w.lower()) in pt) for pt in ptoks])
perm = list(range(P)); random.Random(0).shuffle(perm)
rel_words = [r for _, s in caps for _, r, _ in REGISTRY.get(id(s), ([], []))[1]]
cov = float(np.mean([match(w).sum().item() > 0 for w in rel_words])) if rel_words else 0.0
res = {'ckpt': ck, 'gamma': float(st.gamma), 'n_triples': len(rel_words), 'oracle_coverage': cov, 'rows': {}}
print('gamma', res['gamma'], 'triples', len(rel_words), 'oracle coverage', cov, flush=True)

def recall(L, K):
    pos = L.gather(1, img_of.view(-1, 1)); neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), img_of] = False
    t2i = ((K - ((L > pos) & neg).sum(1).double()) / (((L == pos) & neg).sum(1).double() + 1)).clamp(0, 1).mean()
    Lt = L.T; posm = ~neg.T   # images x captions
    best = Lt.masked_fill(~posm, float('-inf')).amax(1, keepdim=True)
    i2t = ((K - ((Lt > best) & ~posm).sum(1).double()) / (((Lt == best) & ~posm).sum(1).double() + 1)).clamp(0, 1).mean()
    return float(i2t), float(t2i)

with torch.no_grad():
    I, C, _, _ = encode(ev, de.get_loader(te, split='coco_psg'), mapper); sim = C @ I.T
    st.form, st.relations, st.rel_off = 'pmi', True, False
    for mode in ('match', 'edge', 'shuf'):
        for beta in ([0.0] if mode == 'match' else []) + [0.5, 1.0, 2.0, 4.0]:
            def sc_fn(words, beta=beta, mode=mode):
                out = torch.zeros(len(words), P + 1)
                for i, w in enumerate(words):
                    v = torch.ones(P) if mode == 'edge' else match(w)
                    if mode == 'shuf': v = v[perm]
                    out[i, 1:] = beta * v
                return out
            st.sc_fn = sc_fn
            S = torch.cat([st.logits(caps[j:j + 64], X) for j in range(0, len(caps), 64)])
            L = sim + S
            r = {f'{d}R{k}': v for k in (1, 5, 10) for d, v in zip(('i2t', 't2i'), recall(L, k))}
            r['rsum'] = 100 * sum(r.values())
            res['rows'][f'{mode}_{beta}'] = r
            print(mode, beta, 'rsum %.1f' % r['rsum'], 't2iR1 %.3f' % r['t2iR1'], flush=True)
json.dump(res, open(sys.argv[1], 'x'), indent=1)
