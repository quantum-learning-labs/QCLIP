"""Step 11 eval: caption role reversal on the PSG test pool (coco_psg). For every test caption with >= 1 relation triple (s != o), all
its triples are reversed (s, r, o) -> (o, r, s) in the caption graph; the text TN output is unchanged (same words, same parse), so the
pooled cosine cancels and only the readout decides. Choice accuracy on the paired image (ties = 1/2) for the readout logit
(gamma S [+ gamma_g G]), the structural term S alone and the geometric head G alone (if present). Also on the 'noun-ambiguous'
captions: some triple whose two head nouns are the same word or whose (o, r, s) reading also occurs among train captions.
  PYTHONPATH=. python tools/tn/s13_capreverse.py <out.json> <ckpt.pt>"""
import sys, json, collections, torch
import numpy as np, pandas as pd
from pathlib import Path
from modules.utils.factory import build_experiment
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.caption_graph import REGISTRY

out, ck = sys.argv[1], sys.argv[2]
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
ansatz, image_model, text_model, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(text_model, pd.concat([tr, va], ignore_index=True))
CheckpointManager.load_model(ck, image_model, text_model, DEV)
text_model.to(DEV).eval(); image_model.to(DEV).eval(); st = image_model.struct
te = de.compile_text('coco_psg')
text_model.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
# train readings (s_word, r, o_word) for the ambiguity flag
seen = collections.Counter()
for ss in tr['captions_symbols']:
    for s_ in (ss if ss and isinstance(ss[0], list) else [ss]):
        g = REGISTRY.get(id(s_))
        if g: seen.update((g[0][a][1], r, g[0][b][1]) for a, r, b in g[1])
items = []   # (caption (einsum, symbols), graph row, ambiguous)
for f, es, ss in zip(te['file_name'], te['captions_einsum'], te['captions_symbols']):
    r = row_of[int(Path(str(f)).stem)]
    for e, s_ in zip(es, ss):
        g = REGISTRY.get(id(s_))
        if not g or not any(a != b for a, _, b in g[1]): continue
        amb = any(g[0][a][1] == g[0][b][1] or seen[(g[0][b][1], rr, g[0][a][1])] > 0 for a, rr, b in g[1] if a != b)
        items.append(((e, s_), r, amb))
print('items', len(items), 'ambiguous', sum(i[2] for i in items), 'gamma', float(st.gamma), 'gamma_g', float(st.geo.gamma) if getattr(st, 'geo', None) is not None else None, flush=True)

@torch.no_grad()
def scores(reverse, chunk=256):
    L, S, Gg = [], [], []
    for i0 in range(0, len(items), chunk):
        it = items[i0:i0 + chunk]; caps = [c for c, _, _ in it]
        X = torch.tensor([[float(r)] for _, r, _ in it], device=DEV)
        saved = {}
        if reverse:
            for _, s_ in caps:
                g = REGISTRY[id(s_)]; saved[id(s_)] = g; REGISTRY[id(s_)] = (g[0], [(b, r, a) for a, r, b in g[1]])
        try:
            l = st.logits(caps, X).diagonal()
            L.append(l.cpu()); S.append(st._S.diagonal().cpu())
            Gg.append(st._G.diagonal().cpu() if getattr(st, 'geo', None) is not None else torch.zeros_like(l).cpu())
        finally:
            REGISTRY.update(saved)
    return torch.cat(L), torch.cat(S), torch.cat(Gg)

o, r = scores(False), scores(True)
amb = torch.tensor([i[2] for i in items])
def acc(a, b, m=None):
    w = (a > b).float() + 0.5 * (a == b).float()
    return float(w.mean() if m is None else w[m].mean())
res = {'ckpt': ck, 'n': len(items), 'n_ambiguous': int(amb.sum()), 'gamma': float(st.gamma),
       'gamma_g': float(st.geo.gamma) if getattr(st, 'geo', None) is not None else None}
for name, k in (('logit', 0), ('S', 1), ('G', 2)):
    res[name] = {'acc': acc(o[k], r[k]), 'acc_ambiguous': acc(o[k], r[k], amb), 'acc_unambiguous': acc(o[k], r[k], ~amb),
                 'mean_margin': float((o[k] - r[k]).mean())}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(out, 'w'), indent=1)
