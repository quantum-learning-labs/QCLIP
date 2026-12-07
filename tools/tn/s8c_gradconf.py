"""Step 8C fix 3 diagnostic: do the InfoNCE and word-prediction gradients conflict on the shared parameters?
For n training batches: gradients of (a) InfoNCE on the pooled score, (b) plain cavity prediction (in-context, mask_rate, null_p as 8B-1),
(c) poe prediction (prior expert + image-centred residual) w.r.t. the shared parameters, grouped as text banks (word vectors / type
tensors, RowAdam rows densified), other text parameters, image encoder (readout parameters excluded). Reports per group and overall:
cos(a, b), cos(a, c), |b|/|a|, |c|/|a| per batch (mean, sd) and for the gradient summed over the batches.
  PYTHONPATH=. python tools/tn/s8c_gradconf.py <ckpt.pt | cold:<config.yaml>> <out.json> [--batches 8] [--set k=v ...]"""
import json, argparse, torch, numpy as np, pandas as pd
from collections import defaultdict
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine

ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--batches', type=int, default=8)
ap.add_argument('--set', action='append', default=[])
a = ap.parse_args()
cold = a.src.startswith('cold:'); cfg = a.src[5:] if cold else str(Path(a.src).parent / 'config.yaml')
CAV = "vision.struct_readout={cavity: {mask_rate: 0.15, null_p: 0.1, nce: true, scale: 8.0, poe: true}}"
config, DEV, SEED = setup_exp(cfg, overrides=a.set + [CAV])
ansatz, im, tm, loss_fn = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV); tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
if cold:
    from modules.models.text.tn_constraints import TNConstraints
    TNConstraints(tm, config['text']['constraint'], fresh=True)
else:
    CheckpointManager.load_model(a.src, im, tm, DEV)
tm.to(DEV).train(); im.to(DEV).train(); loss_fn.to(DEV) if hasattr(loss_fn, 'to') else None; st = im.struct
st.build_vocab(tr); de.precompute_paths(tm, tr)
mapper = load_obj(config['dataset']['eval_mapper']); loader = de.get_loader(tr, split='train')
img_params = [(n, p) for n, p in im.named_parameters() if not n.startswith('struct.') and p.requires_grad]
txt_params = [(n, p) for n, p in tm.named_parameters() if p.requires_grad]
print(f'src {a.src} | cold {cold} | text params {len(txt_params)} | image params {len(img_params)} | banks {len(tm.bank_shapes)} {tm.bank_shapes}', flush=True)

def grads(loss):
    for _, p in img_params + txt_params: p.grad = None
    for p in st.parameters(): p.grad = None
    loss.backward()
    g = {}
    for b, rows, gr in tm.pop_row_grads():
        bi = next(i for i in range(len(tm.bank_shapes)) if tm._bank(i) is b)
        d = torch.zeros(b.shape, device=DEV); d.index_add_(0, rows, gr.to(d.dtype)); g[f'bank{bi}_order{len(tm.bank_shapes[bi])}'] = d.flatten()
    for bi in range(len(tm.bank_shapes)):
        k = f'bank{bi}_order{len(tm.bank_shapes[bi])}'
        if k not in g: g[k] = torch.zeros(tm._bank(bi).numel(), device=DEV)
    g['text_other'] = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=DEV) for _, p in txt_params]) if txt_params else torch.zeros(1, device=DEV)
    g['image'] = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=DEV) for _, p in img_params])
    return {k: v.detach().double() for k, v in g.items()}

def cos(x, y):
    return float((x @ y) / (x.norm() * y.norm()).clamp(min=1e-30))

per = defaultdict(list); tot = {}
for bi, batch in enumerate(loader):
    if bi >= a.batches: break
    images, texts = mapper(batch); images = images.to(DEV)
    G = {}
    G['nce'] = grads(loss_fn(tm(texts), im(images)))
    st.poe = False; G['pred'] = grads(st.literal_loss(texts, images)[0])
    st.poe = True; G['poe'] = grads(st.literal_loss(texts, images)[0])
    keys = sorted(set().union(*[set(g) for g in G.values()]))
    for m in G:
        for k in keys:
            if k not in G[m]: G[m][k] = torch.zeros_like(next(G[mm][k] for mm in G if k in G[mm]))
    for k in keys + ['all']:
        v = {m: torch.cat([G[m][kk] for kk in keys]) if k == 'all' else G[m][k] for m in G}
        for m in ('pred', 'poe'):
            per[f'{k}|cos_nce_{m}'].append(cos(v['nce'], v[m])); per[f'{k}|ratio_{m}'].append(float(v[m].norm() / v['nce'].norm().clamp(min=1e-30)))
        for m in v: tot[(k, m)] = tot.get((k, m), 0) + v[m]
    print(f'batch {bi}: ' + ' '.join(f'{k} {per[k][-1]:+.3f}' for k in per if k.startswith('all|')), flush=True)
res = {'src': a.src, 'cold': cold, 'batches': a.batches, 'per_batch': {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v))} for k, v in per.items()},
       'summed': {f'{k}|cos_nce_{m}': cos(tot[(k, 'nce')], tot[(k, m)]) for (k, mm) in tot if mm == 'nce' for m in ('pred', 'poe') if (k, m) in tot}}
for k, v in res['per_batch'].items(): print(f'{k:40s} {v["mean"]:+.4f} +- {v["sd"]:.4f}')
for k, v in res['summed'].items(): print(f'summed {k:33s} {v:+.4f}')
json.dump(res, open(a.out, 'x'), indent=1)
