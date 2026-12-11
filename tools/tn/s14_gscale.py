"""Step 11 follow-up (eval only): is the GeoHead channel useful when it is weighted up? Score L(c) = pooled cos + gamma S + c G for a
grid of c (the trained gamma_g is one point), on val (val_holdout_psg) and test (coco_psg): tie-neutral rsum and caption role
reversal (s13: all caption triples reversed, paired image; pooled cos cancels). c is SELECTED ON VAL by a rule fixed in advance:
the largest val reversal accuracy among c with val rsum >= val rsum at the trained gamma_g - 2.
  PYTHONPATH=. python tools/tn/s14_gscale.py <out.json> <ckpt.pt>"""
import sys, json, torch
import numpy as np, pandas as pd
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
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
ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
g0 = float(st.geo.gamma)
GRID = sorted({0.0, g0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0})

@torch.no_grad()
def collect(df, split):
    I, C, rows, caps, img_of, gi = [], [], [], [], [], 0
    for batch in de.get_loader(df, split=split):
        ib, tb = mapper(batch)
        I.append(ev._encode_img(ib)); rows.append(ib.reshape(len(ib), -1)[:, 0].float().cpu()); pay = []
        for cs in tb:
            if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
            for c in cs: img_of.append(gi); pay.append((c[0], c[1])); caps.append((c[0], c[1]))
            gi += 1
        C.append(ev._encode_txt(pay))
    I, C = torch.cat(I), torch.cat(C); X = torch.cat(rows).view(-1, 1).to(DEV)
    sim = C @ I.T; S, G = [], []
    for j in range(0, len(caps), 64):
        st.logits(caps[j:j + 64], X); S.append(st._S); G.append(st._G)
    return sim, torch.cat(S), torch.cat(G), np.array(img_of), caps, X

def rsum(L, img_of):
    io = torch.from_numpy(img_of).to(L.device); o = {}
    pos = L.gather(1, io.view(-1, 1)); neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io] = False
    g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
    for k in (1, 5, 10): o[f't2iR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    LT = L.T; ispos = torch.zeros_like(LT, dtype=torch.bool); ispos[io, torch.arange(len(L))] = True
    best = LT.masked_fill(~ispos, float('-inf')).amax(1, keepdim=True)
    g = ((LT > best) & ~ispos).sum(1).double(); t = ((LT == best) & ~ispos).sum(1).double()
    for k in (1, 5, 10): o[f'i2tR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    return 100 * sum(o.values()), o

@torch.no_grad()
def reversal(caps, img_of, X):
    idx = [k for k, (_, s_) in enumerate(caps) if REGISTRY.get(id(s_)) and any(a != b for a, _, b in REGISTRY[id(s_)][1])]
    def run(rev):
        S, G = [], []
        for j in range(0, len(idx), 256):
            ch = idx[j:j + 256]; cc = [caps[k] for k in ch]; XX = X[torch.from_numpy(img_of[ch]).to(DEV)]
            saved = {}
            if rev:
                for _, s_ in cc:
                    g = REGISTRY[id(s_)]; saved[id(s_)] = g; REGISTRY[id(s_)] = (g[0], [(b, r, a) for a, r, b in g[1]])
            try:
                st.logits(cc, XX); S.append(st._S.diagonal()); G.append(st._G.diagonal())
            finally:
                REGISTRY.update(saved)
        return torch.cat(S), torch.cat(G)
    (So, Go), (Sr, Gr) = run(False), run(True)
    return So - Sr, Go - Gr, len(idx)

res = {'ckpt': ck, 'gamma': float(st.gamma), 'gamma_g_trained': g0, 'grid': GRID}
for name, df, split in (('val', va, 'val'), ('test', te, 'coco_psg')):
    sim, S, G, img_of, caps, X = collect(df, split)
    dS, dG, n = reversal(caps, img_of, X)
    rows = {}
    for c in GRID:
        r, d = rsum(sim + float(st.gamma) * S + c * G, img_of)
        m = float(st.gamma) * dS + c * dG
        rows[str(c)] = {'rsum': r, **d, 'reversal': float(((m > 0).float() + 0.5 * (m == 0).float()).mean())}
        print(name, f'c={c:.3f}', f"rsum {r:.1f} reversal {rows[str(c)]['reversal']:.3f}", flush=True)
    res[name] = {'n_captions': len(caps), 'n_images': int(img_of.max() + 1), 'n_reversal': n, 'by_c': rows}
v = res['val']['by_c']; floor = v[str(g0)]['rsum'] - 2
cs = max((c for c in GRID if v[str(c)]['rsum'] >= floor), key=lambda c: v[str(c)]['reversal'])
res['selected_c'] = cs; res['test_at_selected'] = res['test']['by_c'][str(cs)]; res['test_at_trained'] = res['test']['by_c'][str(g0)]
print('selected c', cs, 'test', json.dumps(res['test_at_selected']), flush=True)
json.dump(res, open(out, 'w'), indent=1)
