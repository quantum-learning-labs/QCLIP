"""Step 8B-2 (ctx_free) retrieval on the PSG pool with the TRAINED score: every word leaf neutral, cavity of word slot i for image v
= G_i^T v (G_i = d s_lin / d z_i at the all-neutral point; exact, s_lin is linear in each z_i there), unit-normalised as in training.
score(c, I) = sum_w [log P(w | I, position) - log P(w | null, position)]  (PMI; also the plain log-likelihood sum).
  PYTHONPATH=. python tools/tn/s8b_ctxfree_eval.py <ckpt.pt> [out.json]"""
import sys, json, torch, numpy as np, pandas as pd, torch.nn.functional as F
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
ck = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else str(Path(ck).parent / 'ctxfree_eval.json')
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV); tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
CheckpointManager.load_model(ck, im, tm, DEV); tm.to(DEV).eval(); im.to(DEV).eval(); st = im.struct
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
with torch.no_grad():
    V = torch.cat([F.normalize(im(X_[j:j + 128]), dim=-1) for j in range(0, len(X_), 128)])   # [N, out]
    vn = F.normalize(st.v_null, dim=0)
st._mask_bank(); sc = float(st.log_scale.detach().exp()); N = len(V); OUT = V.shape[1]
POE = getattr(st, 'poe', False); Vbar = V.double().mean(0, keepdim=True)   # poe: residual centred on the evaluation pool
with torch.no_grad():   # image spread (collapse check): centred effective rank of the unit image vectors
    Vc = (V - V.mean(0)).double(); ev = torch.linalg.eigvalsh((Vc.T @ Vc).cpu()).clamp(min=0); ev = ev / ev.sum()
    eff_rank = float(torch.exp(-(ev[ev > 0] * ev[ev > 0].log()).sum())); mean_norm = float(V.mean(0).norm())
print(f'poe {POE} | image eff. rank {eff_rank:.2f} | |mean unit image| {mean_norm:.4f}', flush=True)
PMI = torch.zeros(len(caps), N, device=DEV, dtype=torch.float64); LL = torch.zeros_like(PMI); nw = np.zeros(len(caps), dtype=int)
Ucache = {}
def word_U(c):
    if c not in Ucache:
        with torch.no_grad(): Ucache[c] = st._word_vecs(st.vocab[c]).detach()
    return Ucache[c]
CH = 16
for j0 in range(0, len(caps), CH):
    items, batch, q = [], [], 0
    for ci in range(j0, min(j0 + CH, len(caps))):
        e, s_ = caps[ci]; el = st._eligible(e, s_)
        if not el: continue
        ep = {p for p, _, _ in el}; rest = [p for p, d in enumerate(s_) if d['name'][:2] == 'w:' and p not in ep]
        rows = list(range(q, q + len(el) + len(rest))); q += len(rows)
        batch.append((e, st._masked(s_, [p for p, _, _ in el] + rest, rows))); items.append((ci, len(batch) - 1, [(rows[k], c, t) for k, (p, c, t) in enumerate(el)]))
    if not batch: continue
    Z = tm.extra['word_base'].detach().expand(q, st.D).clone().requires_grad_(True)
    tm.data_fn = lambda kind, rows: Z.index_select(0, rows); tm.detach_norms = True
    sl = tm(batch); tm.detach_norms = False; st._forget([a for _, a in batch])        # [B, OUT]
    # G[d] = d sl[:, d] / d Z  for all output dims at once (batched vector-Jacobian products)
    eye = torch.eye(OUT, device=DEV, dtype=sl.dtype).unsqueeze(1).expand(OUT, sl.shape[0], OUT); Gs = []
    for d0 in range(0, OUT, 32):
        g_, = torch.autograd.grad(sl, Z, grad_outputs=eye[d0:d0 + 32], is_grads_batched=True, retain_graph=d0 + 32 < OUT); Gs.append(g_.detach().double())
    G = torch.cat(Gs)                                                                   # [OUT, q, D]
    with torch.no_grad():
        for ci, b, words in items:
            for r, c, t in words:
                Cv = torch.einsum('od,no->nd', G[:, r, :], V.double())                 # [N, D] cavity for every image
                U = word_U(c).double(); bb = st.b[st._off[c]:st._off[c] + len(U)].double()
                if POE:   # 8C fix 1: prior expert (probe feature) + image-centred residual; PMI = log P_poe - log P_prior
                    pf = F.normalize(G[:, r, :].T @ st.probe.double(), dim=0) @ st.P.detach().double().T
                    ln = float(st.log_scale0.exp()) * U @ pf + bb; lpn = ln[t] - torch.logsumexp(ln, 0)
                    Rv = torch.einsum('od,no->nd', G[:, r, :], V.double() - Vbar) / Cv.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    lg = ln.unsqueeze(0) + sc * Rv @ U.T; lp = lg[:, t] - torch.logsumexp(lg, 1)
                else:
                    Cn = G[:, r, :].T @ vn.double()                                     # [D] null image
                    Cv = F.normalize(Cv, dim=1); Cn = F.normalize(Cn, dim=0)
                    lg = sc * Cv @ U.T + bb                                             # [N, |V_c|]
                    lp = lg[:, t] - torch.logsumexp(lg, 1)
                    ln = sc * U @ Cn + bb; lpn = ln[t] - torch.logsumexp(ln, 0)
                PMI[ci] += lp - lpn; LL[ci] += lp; nw[ci] += 1
    if j0 % 1600 == 0: print(f'{j0}/{len(caps)}', flush=True)
def rec(S, io):
    # tie-neutral recall (as MMEvaluator): t2i over captions; i2t: best positive caption per image
    S = S.cpu(); n_c, n_i = S.shape; iot = torch.from_numpy(io)
    pos = S[torch.arange(n_c), iot]; neg = torch.ones_like(S, dtype=torch.bool); neg[torch.arange(n_c), iot] = False
    g = ((S > pos[:, None]) & neg).sum(1).double(); t = ((S == pos[:, None]) & neg).sum(1).double()
    r = {f't2iR{k}': float(((k - g) / (t + 1)).clamp(0, 1).mean()) for k in (1, 5, 10)}
    ST = S.T; mask = torch.zeros_like(ST, dtype=torch.bool); mask[iot, torch.arange(n_c)] = True
    best = ST.masked_fill(~mask, float('-inf')).max(1, keepdim=True).values
    g = ((ST > best) & ~mask).sum(1).double(); t = ((ST == best) & ~mask).sum(1).double()
    r.update({f'i2tR{k}': float(((k - g) / (t + 1)).clamp(0, 1).mean()) for k in (1, 5, 10)})
    r['rsum'] = 100 * sum(r[f'{d}R{k}'] for d in ('t2i', 'i2t') for k in (1, 5, 10)); return r
res = {'ckpt': ck, 'poe': POE, 'image_eff_rank': eff_rank, 'image_mean_norm': mean_norm, 'n_captions': len(caps), 'n_images': N, 'words_per_caption': float(nw.mean()), 'no_word_frac': float((nw == 0).mean()),
       'pmi_sum': rec(PMI, io), 'pmi_mean': rec(PMI / torch.from_numpy(np.maximum(nw, 1)).to(DEV)[:, None], io),
       'll_sum': rec(LL, io), 'paired_logp_per_word': float(LL[torch.arange(len(caps)), torch.from_numpy(io)].sum() / max(nw.sum(), 1)),
       'paired_pmi_per_word': float(PMI[torch.arange(len(caps)), torch.from_numpy(io)].sum() / max(nw.sum(), 1))}
print(json.dumps(res, indent=1)); json.dump(res, open(out, 'w'), indent=1)
