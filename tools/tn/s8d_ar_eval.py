"""Step 8D-B: left-to-right (autoregressive) caption likelihood through the CCG text TN, scored on the coco_psg pool.
log P(c | I) = sum over the caption's in-vocabulary words w_i of log P(w_i | I, words before i), with the cavity of slot i taken with the
earlier words filled in and every later word neutral (word_base), unit-normalised (as cavity ar mode in training).
Scores per (caption, image): ll = log P(c | I) (t2i: the caption prior cancels), pmi = ll - log P(c | null image).
t2i recall over a random caption subset against ALL pool images; cosine (the pooled score) on the same captions for reference.
  PYTHONPATH=. python tools/tn/s8d_ar_eval.py <ckpt.pt> <out.json> [--n_caps 1000] [--set k=v]"""
import json, argparse, torch, numpy as np, pandas as pd, torch.nn.functional as F
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine

ap = argparse.ArgumentParser(); ap.add_argument('ck'); ap.add_argument('out'); ap.add_argument('--n_caps', type=int, default=1000)
ap.add_argument('--set', action='append', default=[])
a = ap.parse_args()
cfgp = str(Path(a.ck).parent / 'config.yaml')
import yaml
has_cav = 'cavity' in str(yaml.safe_load(open(cfgp)).get('vision', {}).get('struct_readout', ''))
CAV = [] if has_cav else ["vision.struct_readout={cavity: {nce: true, scale: 8.0, ar: 4}}"]   # untrained readout on a pooled-only model
config, DEV, SEED = setup_exp(cfgp, overrides=a.set + CAV)
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV); tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
CheckpointManager.load_model(a.ck, im, tm, DEV); tm.to(DEV).eval(); im.to(DEV).eval(); st = im.struct
st.build_vocab(tr)
te = de.compile_text('coco_psg'); tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
mapper = load_obj(config['dataset']['eval_mapper']); caps, imgs, io, gi = [], [], [], 0
for batch in de.get_loader(te, split='coco_psg'):
    ib, tb = mapper(batch); imgs.append(ib)
    for cs in tb:
        if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
        for c in cs: caps.append((c[0], c[1])); io.append(gi)
        gi += 1
X_ = torch.cat(imgs).to(DEV); io = np.array(io)
g = torch.Generator().manual_seed(0); sub = sorted(torch.randperm(len(caps), generator=g)[:a.n_caps].tolist())
with torch.no_grad():
    V = torch.cat([F.normalize(im(X_[j:j + 128]), dim=-1) for j in range(0, len(X_), 128)])   # [N, out]
    vn = F.normalize(st.v_null, dim=0)
    T = torch.cat([F.normalize(tm([caps[c] for c in sub[j:j + 256]]), dim=-1) for j in range(0, len(sub), 256)])
    COS = (T @ V.T).double()
st._mask_bank(); sc = float(st.log_scale.detach().exp()); N = len(V); OUT = V.shape[1]
words0 = [d['name'] for d in caps[sub[0]][1] if d['name'][:2] == 'w:']; print('word order check:', words0, flush=True)
LL = torch.zeros(len(sub), N, device=DEV, dtype=torch.float64); PN = torch.zeros(len(sub), device=DEV, dtype=torch.float64)
nw = np.zeros(len(sub), dtype=int); Ucache = {}
def word_U(c):
    if c not in Ucache:
        with torch.no_grad(): Ucache[c] = st._word_vecs(st.vocab[c]).detach().double()
    return Ucache[c]
CH = 8
for j0 in range(0, len(sub), CH):
    batch, tg, q = [], [], 0
    for k in range(j0, min(j0 + CH, len(sub))):
        e, s_ = caps[sub[k]]
        for (p0, c0, t0) in st._eligible(e, s_):
            later = [p for p, d in enumerate(s_) if d['name'][:2] == 'w:' and p > p0]
            rows = list(range(q, q + 1 + len(later))); q += len(rows)
            batch.append((e, st._masked(s_, [p0] + later, rows))); tg.append((k, rows[0], c0, t0))
    if not batch: continue
    Z = tm.extra['word_base'].detach().expand(q, st.D).clone().requires_grad_(True)
    tm.data_fn = lambda kind, rows: Z.index_select(0, rows); tm.detach_norms = True
    sl = tm(batch); tm.detach_norms = False; st._forget([x for _, x in batch])
    eye = torch.eye(OUT, device=DEV, dtype=sl.dtype).unsqueeze(1).expand(OUT, sl.shape[0], OUT); Gs = []
    for d0 in range(0, OUT, 32):
        g_, = torch.autograd.grad(sl, Z, grad_outputs=eye[d0:d0 + 32], is_grads_batched=True, retain_graph=d0 + 32 < OUT); Gs.append(g_.detach().double())
    G = torch.cat(Gs)                                                                   # [OUT, q, D]
    with torch.no_grad():
        for k, r, c, t in tg:
            Cv = F.normalize(V.double() @ G[:, r, :], dim=1)                              # [N, D]
            U = word_U(c); bb = st.b[st._off[c]:st._off[c] + len(U)].double()
            lg = sc * Cv @ U.T + bb; LL[k] += lg[:, t] - torch.logsumexp(lg, 1)
            cn = F.normalize(G[:, r, :].T @ vn.double(), dim=0); ln = sc * U @ cn + bb; PN[k] += ln[t] - torch.logsumexp(ln, 0)
            nw[k] += 1
    if j0 % 200 == 0: print(f'{j0}/{len(sub)}', flush=True)

def t2i(S):
    S = S.cpu(); iot = torch.from_numpy(io[sub]); n = len(sub)
    pos = S[torch.arange(n), iot]; neg = torch.ones_like(S, dtype=torch.bool); neg[torch.arange(n), iot] = False
    gt = ((S > pos[:, None]) & neg).sum(1).double(); eq = ((S == pos[:, None]) & neg).sum(1).double()
    r = {f't2iR{k}': float(((k - gt) / (eq + 1)).clamp(0, 1).mean()) for k in (1, 5, 10)}; r['t2i_sum'] = 100 * sum(r.values()); return r
ok = torch.from_numpy(nw > 0)
res = {'ckpt': a.ck, 'n_caps': len(sub), 'no_word_frac': float((nw == 0).mean()), 'words_per_caption': float(nw.mean()),
       'll': t2i(LL), 'cos': t2i(COS), 'combo_z': t2i((COS - COS.mean(1, keepdim=True)) / COS.std(1, keepdim=True) + (LL - LL.mean(1, keepdim=True)) / LL.std(1, keepdim=True).clamp(min=1e-9)),
       'paired_logp_per_word': float(LL[torch.arange(len(sub)), torch.from_numpy(io[sub])].sum() / max(nw.sum(), 1)),
       'paired_pmi_per_word': float((LL[torch.arange(len(sub)), torch.from_numpy(io[sub])] - PN).sum() / max(nw.sum(), 1))}
print(json.dumps(res, indent=1)); json.dump(res, open(a.out, 'x'), indent=1)
