"""Step 8C fix 2: is word information lost in the pooled image state? Frozen-feature probes on a trained graph-TN checkpoint.
Targets: the caption words the cavity readout predicts (st._eligible: slot class c, target index t), softmax within the class as in 8B.
Features of each image (frozen): pooled = unit image vector (what the cavity readout sees); leaves = object leaves base + P crop + E cls
(graph_dim, what the TN contracts); crops = raw CLIP crops (512); glob = CLIP global vector (512).
Probes, all trained on the train split and scored on the coco_psg pool (paired caption-image), nats per word:
  pooled_lin     logits = A_c V + b_c
  leaves_mix     P(w|I) = mean_j softmax(A_c o_j + b_c)      (object mixture readout)
  leaves_pool    logits = A_c [mean_j o_j, max_j o_j] + b_c
  crops_pool     as leaves_pool on the raw crops; glob_lin linear on the CLIP global vector
PMI/word = mean over words of log P(w|I) - log P_prior(w) (prior = class unigram on train, add-one); also PMI-sum retrieval rsum.
  PYTHONPATH=. python tools/tn/s8c_objprobe.py <ckpt.pt> <out.json> [--epochs 30]"""
import json, argparse, torch, numpy as np, pandas as pd, torch.nn as nn, torch.nn.functional as F
from collections import defaultdict
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine

ap = argparse.ArgumentParser(); ap.add_argument('ck'); ap.add_argument('out'); ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--set', action='append', default=[]); ap.add_argument('--only', default='')
ap.add_argument('--proj', action='store_true', help='8D-A: + PCA / random projections of the crops at 32/64/128 dims')
a = ap.parse_args()
CAV = "vision.struct_readout={cavity: {mask_rate: 0.15, null_p: 0.1, nce: true, scale: 8.0}}"   # vocabulary / eligible words only
config, DEV, SEED = setup_exp(str(Path(a.ck).parent / 'config.yaml'), overrides=a.set + [CAV])
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV); tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
CheckpointManager.load_model(a.ck, im, tm, DEV); tm.to(DEV).eval(); im.to(DEV).eval(); st = im.struct
st.build_vocab(tr)
te = de.compile_text('coco_psg')
mapper = load_obj(config['dataset']['eval_mapper'])

def collect(df, split):
    # -> image rows (graph rows), per caption: (image index, [(class, target)]), caption->image index
    rows, caps, io = [], [], []
    for batch in de.get_loader(df, split=split):
        ib, tb = mapper(batch)
        for k, cs in enumerate(tb):
            if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
            gi = len(rows); rows.append(int(round(float(ib[k, 0]))))
            for c in cs:
                caps.append([(cl, t) for _, cl, t in (st._eligible(c[0], c[1]) or [])]); io.append(gi)
    return rows, caps, np.array(io)

tr_rows, tr_caps, tr_io = collect(tr, 'train'); te_rows, te_caps, te_io = collect(te, 'coco_psg')
print(f'train images {len(tr_rows)} captions {len(tr_caps)} | test images {len(te_rows)} captions {len(te_caps)}', flush=True)

@torch.no_grad()
def feats(rows):
    X = torch.zeros(len(rows), 1, device=DEV); X[:, 0] = torch.tensor(rows, device=DEV, dtype=torch.float)
    V = torch.cat([F.normalize(im(X[j:j + 128]), dim=-1) for j in range(0, len(X), 128)]).float()
    s = im.obj_start; lv, cr = [], []
    for r in rows:
        idx = torch.arange(s[r], s[r + 1], device=DEV)
        lv.append(im._data('x', idx).float()); cr.append(im.crops.index_select(0, idx).float())
    return {'pooled': V, 'leaves': lv, 'crops': cr, 'glob': im.glob.index_select(0, torch.tensor(rows, device=DEV)).float()}

def setfeat(lst):   # mean and max pool over objects (zeros for objectless images)
    return torch.stack([torch.cat([o.mean(0), o.max(0).values]) if len(o) else torch.zeros(2 * (o.shape[1]), device=DEV) for o in lst])

def pad(lst):
    n = max(1, max(len(o) for o in lst)); d = lst[0].shape[1]
    P = torch.zeros(len(lst), n, d, device=DEV); M = torch.zeros(len(lst), n, dtype=torch.bool, device=DEV)
    for i, o in enumerate(lst):
        if len(o): P[i, :len(o)] = o; M[i, :len(o)] = True
    M[M.sum(1) == 0, 0] = True
    return P, M

Ftr, Fte = feats(tr_rows), feats(te_rows)
inputs = {'pooled_lin': (Ftr['pooled'], Fte['pooled']), 'glob_lin': (Ftr['glob'], Fte['glob']),
          'leaves_pool': (setfeat(Ftr['leaves']), setfeat(Fte['leaves'])), 'crops_pool': (setfeat(Ftr['crops']), setfeat(Fte['crops'])),
          'leaves_mix': (pad(Ftr['leaves']), pad(Fte['leaves']))}
if a.proj:   # 8D-A: is 32 dims the bottleneck? PCA (train crops, CPU eigh) and Gaussian random projections of the raw crops
    allc = torch.cat(Ftr['crops']); mu = allc.mean(0); C = ((allc - mu).T @ (allc - mu)).double().cpu() / len(allc)
    ev, evec = torch.linalg.eigh(C); evec = evec.flip(1).float().to(DEV); g = torch.Generator(device='cpu').manual_seed(0)
    print('crop PCA variance fraction at 32/64/128:', [round(float(ev.flip(0)[:k].sum() / ev.sum()), 3) for k in (32, 64, 128)], flush=True)
    for k in (32, 64, 128):
        R = (torch.randn(allc.shape[1], k, generator=g) / k ** 0.5).to(DEV)
        for nm, M in ((f'pca{k}', evec[:, :k]), (f'rp{k}', R)):
            ptr = [(o - mu) @ M for o in Ftr['crops']]; pte = [(o - mu) @ M for o in Fte['crops']]
            inputs[f'crops_{nm}_pool'] = (setfeat(ptr), setfeat(pte))
            if k == 32: inputs[f'crops_{nm}_mix'] = (pad(ptr), pad(pte))
if a.only: inputs = {k: v for k, v in inputs.items() if any(s in k for s in a.only.split(','))}
classes = sorted(st.vocab)

def triples(caps, io):   # per class: image index, target index, caption index
    d = defaultdict(lambda: ([], [], []))
    for ci, ws in enumerate(caps):
        for cl, t in ws:
            d[cl][0].append(int(io[ci])); d[cl][1].append(t); d[cl][2].append(ci)
    return {c: tuple(torch.tensor(x, device=DEV) for x in v) for c, v in d.items()}

Ttr, Tte = triples(tr_caps, tr_io), triples(te_caps, te_io)
prior = {}
for c in classes:
    n = len(st.vocab[c]); cnt = torch.ones(n, device=DEV)
    if c in Ttr: cnt.index_add_(0, Ttr[c][1], torch.ones(len(Ttr[c][1]), device=DEV))
    prior[c] = (cnt / cnt.sum()).log()

class Probe(nn.Module):
    def __init__(self, d, n, mix):
        super().__init__(); self.lin = nn.Linear(d, n); self.mix = mix
    def forward(self, x, idx):
        if not self.mix: return F.log_softmax(self.lin(x[idx]), -1)
        P, M = x; lp = F.log_softmax(self.lin(P[idx]), -1)                          # [B, n_obj, n]
        lp = lp.masked_fill(~M[idx].unsqueeze(-1), -1e9)
        return torch.logsumexp(lp, 1) - M[idx].sum(1, keepdim=True).float().log()

def fit(name, c):
    xtr, xte = inputs[name]; mix = name.endswith('_mix'); n = len(st.vocab[c])
    d = xtr[0].shape[-1] if mix else xtr.shape[1]
    im_i, tg, _ = Ttr[c]; g = torch.Generator(device='cpu').manual_seed(0)
    # hold out 10% of train images for epoch selection
    hold = torch.rand(len(tr_rows), generator=g).to(DEV) < 0.1; hm = hold[im_i]
    p = Probe(d, n, mix).to(DEV)
    with torch.no_grad(): p.lin.bias.copy_(prior[c]); p.lin.weight.zero_()
    opt = torch.optim.Adam(p.parameters(), lr=3e-3, weight_decay=0)
    tri, trt = im_i[~hm], tg[~hm]; hvi, hvt = im_i[hm], tg[hm]; best, state = -1e9, None
    for ep in range(a.epochs):
        perm = torch.randperm(len(tri), generator=g).to(DEV)
        for j in range(0, len(perm), 2048):
            b = perm[j:j + 2048]; loss = -p(xtr, tri[b]).gather(1, trt[b, None]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            h = float(torch.cat([p(xtr, hvi[j:j + 4096]).gather(1, hvt[j:j + 4096, None]) for j in range(0, len(hvi), 4096)]).mean()) if len(hvi) else 0
        if h > best: best, state = h, {k: v.clone() for k, v in p.state_dict().items()}
    p.load_state_dict(state); return p

def rec(S, io):
    S = S.cpu(); n_c, n_i = S.shape; iot = torch.from_numpy(io)
    pos = S[torch.arange(n_c), iot]; neg = torch.ones_like(S, dtype=torch.bool); neg[torch.arange(n_c), iot] = False
    gt = ((S > pos[:, None]) & neg).sum(1).float(); eq = ((S == pos[:, None]) & neg).sum(1).float()
    t2i = {k: float(((k - gt) / (eq + 1)).clamp(0, 1).mean()) for k in (1, 5, 10)}
    rank_i = []
    for i in range(n_i):
        cs = np.where(io == i)[0]
        if not len(cs): continue
        col = S[:, i]; m = torch.ones(n_c, dtype=torch.bool); m[cs] = False; best = col[cs].max()
        rank_i.append(((col > best) & m).sum().item() + 0.5 * ((col == best) & m).sum().item())
    rank_i = np.array(rank_i); i2t = {k: float((rank_i < k).mean()) for k in (1, 5, 10)}
    return {**{f't2iR{k}': v for k, v in t2i.items()}, **{f'i2tR{k}': v for k, v in i2t.items()}, 'rsum': 100 * (sum(t2i.values()) + sum(i2t.values()))}

res = {'ck': a.ck, 'n_test_words': int(sum(len(v[1]) for v in Tte.values()))}
for name in inputs:
    tot_pmi, tot_lp, nw = 0.0, 0.0, 0; S = torch.zeros(len(te_caps), len(te_rows), dtype=torch.float64)
    for c in classes:
        if c not in Ttr or c not in Tte: continue
        p = fit(name, c); im_i, tg, ci = Tte[c]
        with torch.no_grad():
            lp = torch.cat([p(inputs[name][1], im_i[j:j + 4096]).gather(1, tg[j:j + 4096, None])[:, 0] for j in range(0, len(im_i), 4096)])
            pm = lp - prior[c][tg]; tot_pmi += float(pm.sum()); tot_lp += float(lp.sum()); nw += len(lp)
            # retrieval: PMI of every test word against every test image
            allimg = torch.arange(len(te_rows), device=DEV)
            for j in range(0, len(allimg), 256):
                L = p(inputs[name][1], allimg[j:j + 256])                                 # [b, n]
                Wm = (L[:, tg] - prior[c][tg][None]).T.double().cpu()                     # [n_words, b]
                S[:, j:j + 256].index_add_(0, ci.cpu(), Wm)
    r = rec(S, te_io)
    res[name] = {'pmi_per_word': tot_pmi / nw, 'logp_per_word': tot_lp / nw, **r}
    print(f'{name:12s} pmi/w {tot_pmi / nw:.3f} logp/w {tot_lp / nw:.3f} rsum {r["rsum"]:.1f}', flush=True)
json.dump(res, open(a.out, 'x'), indent=1)
