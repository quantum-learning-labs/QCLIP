"""C256 + one measurement per noun phrase made from CLIP's vector of the whole phrase ("white cap"), trained like vgx_ctr.py ft (same start, batch, rate, steps); then COCO5k and natural pairs.
   vgx_phr.py <seed> <batch> <lr> [steps=4000] [none]    none: the same script without the phrase part (check of the pipeline)   -> out/gg/runs/phr_s<seed>/, out/gg/vgx/phr_s<seed>.json, cells/phr_s<seed>.pt"""
import json, math, os, pickle, re, sys, time, torch, torch.nn as nn, torch.nn.functional as F
SEED, BS, LR = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); STEPS = ([int(a[6:]) for a in sys.argv if a.startswith('steps=')] + [4000])[0]; NONE = 'none' in sys.argv; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.argv = ['dials.py', 'none']; import clip, dials as X, vgx_ctrlib as Q
Bo, G, dev = X.Bo, X.G, 'cuda'; t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); torch.set_grad_enabled(True); K = G.K; O = 'out/gg/vgx/'
data = X.Data(['c256']); V = data.V; st = data.st; base = f'c256_e30d256_s{SEED}'; name = f'phr{"0" if NONE else ""}_s{SEED}'; out = f'{Bo.R}{name}/'; assert not os.path.exists(out + 'done.json'), 'this run exists'; os.makedirs(out, exist_ok=True)
S = G.load_sites('train', 'both'); im = torch.load('data/react/img_coco_train2017.pt', weights_only=False); ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); tr = pickle.load(open('data/mscoco/processed/tn/train.pkl', 'rb')); caps, img = [], []
for iid, s5 in zip(tr['image_id'], st['train']):
    if int(iid) in ex or int(iid) not in im: continue
    for s in s5: caps.append(s); img.append(int(im[int(iid)].item()))
rg = pickle.load(open('out/gg/reg/regions.pkl', 'rb'))
sys.argv = ['vgx_score.py', 'none']; sc = open(os.path.join(here, 'vgx_score.py')).read(); CE = {'__name__': 'cells', '__file__': os.path.join(here, 'vgx_score.py')}; exec(compile(sc[:sc.index("if MODE == 'c256':")], 'cells', 'exec'), CE); torch.set_grad_enabled(True)
clean = lambda t: re.sub(r'[^\w\s]', ' ', str(t).lower()).strip(); voc = {}
def phr(lst):
    r = torch.full((len(lst), K + 1), -1, dtype=torch.int32)
    for i, s in enumerate(lst):
        for k in range(min(len(s['nouns']), K)): r[i, k] = voc.setdefault(clean(' '.join(list(s['mods'][k]) + [s['nouns'][k]])) or 'a', len(voc))
    return r
enc = lambda l: [*G.encode_all(l, V), phr(l)]
def grouped(cs, ph): o = torch.tensor(ph).argsort(stable=True); u, n = torch.unique_consecutive(torch.tensor(ph)[o], return_counts=True); return [c[o] for c in enc(cs)], u, n, torch.cat([torch.zeros(1, dtype=torch.long), n.cumsum(0)[:-1]])
SETS = [grouped(caps, img), grouped([x[1] for x in rg], [x[0] for x in rg])]; TX = {k: [*data.enc[k], phr(data.sets[k][2])] for k in ('val', 'test')}; TX['new'] = enc(CE['strs']); tell('phrases', len(voc))
with torch.no_grad():                                                # CLIP vectors of the phrases; the encoder is causal, so the padding can be cut
    cl = clip.load('ViT-B/32', device=dev)[0].eval(); tk = clip.tokenize([v[:150] for v in voc], truncate=True); ln = tk.argmax(-1) + 1; Z = torch.empty(len(voc), 512, dtype=torch.half, device=dev); mask = cl.transformer.resblocks[0].attn_mask.to(dev)
    for r in ln.argsort().split(4096):
        L = int(ln[r].max()); x = tk[r, :L].to(dev); h = cl.token_embedding(x).type(cl.dtype) + cl.positional_embedding[:L].type(cl.dtype)
        for b in cl.transformer.resblocks: b.attn_mask = mask[:L, :L]
        h = cl.ln_final(cl.transformer(h.permute(1, 0, 2)).permute(1, 0, 2)).type(cl.dtype); Z[r.to(dev)] = F.normalize((h[torch.arange(len(r), device=dev), (ln[r] - 1).to(dev)] @ cl.text_projection).float(), dim=-1).half()
    for b in cl.transformer.resblocks: b.attn_mask = mask
    chk = list(voc)[:4]; tell('cut text encoder against CLIP, smallest cosine %.5f' % (F.normalize(cl.encode_text(clip.tokenize(chk).to(dev)).float(), dim=-1) * Z[:4].float()).sum(-1).min().item()); del cl; torch.cuda.empty_cache()
torch.manual_seed(SEED); m = Bo.load(base, V); [p.requires_grad_(True) for p in m.parameters()]; H = Q.Phrase(m.d).to(dev)
def pair(x, c): e, o = (None, 0.) if NONE else H.extra(x['phi'], Z, c[5].long()); return Q.grid_ll(G, m, x, c[:5], e), o
@torch.no_grad()
def cross(S, rows, C, ib=50, cb=500):
    m.eval(); H.eval(); o = torch.empty(len(rows), len(C[0]), device=dev)
    for i in range(0, len(rows), ib):
        x = m.image_state(S, rows[i:i + ib], dev); x['lp'] = {h: m.born_logp(x['phi'], h) for h in 'nm'}
        for j in range(0, len(C[0]), cb): o[i:i + ib, j:j + cb] = pair(x, [c[j:j + cb].to(dev) for c in C])[0]
    m.train(); H.train(); return o
def coco(k): w, r = data.sets[k][:2]; L = cross(data.S[w]['c256'], r, TX[k]); P = L - Bo.lme(cross(data.S['bank']['c256'], torch.arange(1000), TX[k]))[None]; return X.recalls(X.ranks(P, P, data.sets[k][4]))
off = nn.ParameterDict({h: nn.Parameter(getattr(m, f'lp0_{h}').detach().clone()) for h in 'nmt'}); ls = nn.Parameter(torch.tensor(math.log(.5), device=dev)); new = [] if NONE else [*H.parameters()]
opt = torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.is_floating_point()], weight_decay=1e-4), dict(params=new or [nn.Parameter(torch.zeros(1, device=dev))], lr=min(LR, 1e-3), weight_decay=.05), dict(params=[*off.parameters(), ls], weight_decay=0.)], LR); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + math.cos(math.pi * i / STEPS)))
cpu = torch.Generator().manual_seed(1000 + SEED); lab = torch.arange(BS, device=dev); best = (-1, 0, None); hist = []
for i in range(STEPS):
    m.train(); H.train(); L_ = []
    for C, u, n, o in SETS:
        r = torch.randperm(len(u), generator=cpu)[:BS]; j = o[r] + (torch.rand(BS, generator=cpu) * n[r]).long(); c = [z[j].to(dev) for z in C]; x = m.image_state(S, u[r], dev); s = ls.exp(); P, po = pair(x, c); w = sum((off[h][z.clamp(min=0)] * (z >= 0)).flatten(1).sum(1) for h, z in (('n', c[0]), ('m', c[1]), ('t', c[3]))) + po
        l = (F.cross_entropy((s * P).t(), lab) + F.cross_entropy(s * (P - (w[None] if torch.is_tensor(w) else w)), lab)) / 2; l.backward(); L_.append(l.item())
    nn.utils.clip_grad_norm_([*m.parameters(), *new, *off.parameters(), ls], 5.); opt.step(); opt.zero_grad(); sch.step()
    if (i + 1) % 100 == 0: tell('step', i + 1, 'losses %.3f %.3f' % tuple(L_), 'GB %.1f' % (torch.cuda.max_memory_reserved() / 1e9))
    if (i + 1) % 1000 == 0 or i + 1 == STEPS:
        v = sum(coco('val')); hist.append((i + 1, round(v, 1))); tell('VAL step', i + 1, 'COCO val %.1f' % v, '' if NONE else 'share of the phrase part, mean %.3f' % H.a(Z[torch.arange(0, len(Z), 50, device=dev)].float()).sigmoid().mean())
        if v > best[0]: best = (v, i + 1, {q: {k: p.detach().cpu().clone() for k, p in z.state_dict().items()} for q, z in (('m', m), ('h', H))})
m.load_state_dict(best[2]['m']); H.load_state_dict(best[2]['h']); torch.save(best[2], out + 'best_phr.pt'); r = coco('test'); tell(name, 'COCO5k %.1f' % sum(r), 'step', best[1]); json.dump([dict(rsum=sum(r), R=r, val=best[0], step=best[1], hist=[h[1] for h in hist])], open(f'{O}{name}.json', 'w'))
Sx = G.load_sites('vgx', 'both'); m.eval(); H.eval()
@torch.no_grad()
def cells(pc, k=20):
    u, inv = torch.unique(pc, dim=0, return_inverse=True); o = torch.empty(len(u)); pr, cnt = torch.unique_consecutive(u[:, 0], return_counts=True); end = cnt.cumsum(0)
    for s in range(0, len(pr), k): lo, hi = int(end[s - 1]) if s else 0, int(end[min(s + k, len(pr)) - 1]); z = u[lo:hi]; cs, ci = torch.unique(z[:, 1], return_inverse=True); P = pair(m.image_state(Sx, pr[s:s + k], dev), [c[cs].to(dev) for c in TX['new']])[0].cpu(); o[lo:hi] = P[torch.searchsorted(pr[s:s + k].contiguous(), z[:, 0].contiguous()), ci]
    return o[inv]
CE['keep'](name, CE['CELLS'](cells)); json.dump(dict(best=best[:2], hist=hist, bs=BS, lr=LR, steps=STEPS), open(out + 'done.json', 'w')); print('PHR DONE', name)
