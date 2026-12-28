"""C256 (same form, same size, words from scratch) trained to tell photos and captions apart, the objective of the simple phrase-to-region reader (vgx_match.py), instead of describing the photo.
 score(i, c) = s log p(c | i), summed exactly over all noun -> site assignments; caption choice subtracts a learned offset per word (start: word frequency).  Captions + region phrases, as before.
   vgx_ctr.py <ft|scratch> <seed> <batch> <lr> [steps=6000] [pilot]    ft: start from the stored C256 of this seed     -> out/gg/runs/ctr_<init>_s<seed>/{best.pt,log.txt,ctr.json}   (C256's own files are only read)"""
import copy, json, math, os, pickle, sys, time, torch, torch.nn as nn, torch.nn.functional as F
INIT, SEED, BS, LR = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); STEPS = ([int(a[6:]) for a in sys.argv if a.startswith('steps=')] + [6000])[0]; PILOT = 'pilot' in sys.argv; assert INIT in ('ft', 'scratch')
sys.argv = ['dials.py', 'none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dials as X
Bo, G, dev = X.Bo, X.G, 'cuda'; t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); torch.set_grad_enabled(True); K, NEG = G.K, G.NEG
data = X.Data(['c256']); V = data.V; st = data.st; base = f'c256_e30d256_s{SEED}'; name = f'ctr_{INIT}_s{SEED}' + ('_pilot' if PILOT else ''); out = f'{Bo.R}{name}/'
S = G.load_sites('train', 'both'); im = torch.load('data/react/img_coco_train2017.pt', weights_only=False); ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); tr = pickle.load(open('data/mscoco/processed/tn/train.pkl', 'rb')); caps, img = [], []
for iid, s5 in zip(tr['image_id'], st['train']):
    if int(iid) in ex or int(iid) not in im: continue
    for s in s5: caps.append(s); img.append(int(im[int(iid)].item()))
rg = pickle.load(open('out/gg/reg/regions.pkl', 'rb'))
def grouped(cs, ph): o = torch.tensor(ph).argsort(stable=True); u, n = torch.unique_consecutive(torch.tensor(ph)[o], return_counts=True); return [c[o] for c in G.encode_all(cs, V)], u, n, torch.cat([torch.zeros(1, dtype=torch.long), n.cumsum(0)[:-1]])
if PILOT and 'cap' in os.environ.get('CTR', ''): torch.cuda.set_per_process_memory_fraction(.24)
SETS = [grouped(caps, img), grouped([x[1] for x in rg], [x[0] for x in rg])]; tell('captions', len(caps), 'region phrases', len(rg), 'photos', [len(q[1]) for q in SETS])
def grid_ll(m, x, cap):
    """log p(c | i) for every photo i and caption c: the same sum over assignments as GG.loglik, the photo and caption parts shared"""
    n, md, fr, tok, pl = cap; phi, lpi, ok = x['phi'], x['logpi'], x['valid']; I, M, C = len(phi), phi.shape[1], len(n); lp = {h: m.born_logp(phi, h) for h in 'nm'}
    U = lpi[:, None, None] + lp['n'][:, :, n.clamp(min=0)].permute(0, 2, 3, 1); U = U.masked_fill(~ok[:, None, None], NEG) + (lp['m'][:, :, md.clamp(min=0)] * (md >= 0)).sum(-1).permute(0, 2, 3, 1); pad = torch.full((M,), NEG, device=dev); pad[0] = 0; U = torch.where((n < 0)[None, :, :, None], pad, U)
    q, ix = torch.unique(tok.flatten(0, 1), dim=0, return_inverse=True); ix = ix.view(tok.shape[:2]); on = (q >= 0).float(); b = (phi @ F.normalize(m.E_t, dim=-1).t()).pow(2); w = (m.lp0_t + m.b_t).exp(); z = m.lam * w.sum() / 2 + (1 - m.lam) * m.d * .5 * (b @ w); z = (z[:, :, None] + z[:, None]).log()
    bq = b[:, :, q.clamp(min=0)]; tw = (m.lp0_t + m.b_t)[q.clamp(min=0)]; E = ((tw + torch.log(m.lam + (1 - m.lam) * m.d * .5 * (bq[:, :, None] + bq[:, None])) - z[..., None, None]) * on).sum(-1); e = m.eta(x['chi'], q[None].expand(I, -1, -1)); E = E.permute(0, 3, 1, 2) + F.logsigmoid(e[..., None] - e[:, :, None]); E = torch.where((q[:, 0] >= 0)[None, :, None, None], E, torch.zeros_like(E))
    return m.sumprod(U.flatten(0, 1), E[:, ix].flatten(0, 1), pl.repeat(I, 1, 1)).view(I, C)
def score(m, tau):
    """COCO recalls on the validation photos with the fast exact reader of dials.py"""
    k = copy.deepcopy(m).eval(); old = Bo.load; Bo.load = lambda run, V: k
    with torch.no_grad(): rd = data.reader('c256', SEED).set(tau=tau); L, P = data.scores(rd, 'c256', 'val')
    Bo.load = old; ci = data.sets['val'][4]; r = {'raw': X.recalls(X.ranks(L, L, ci)), 'pmi': X.recalls(X.ranks(P, P, ci))}; return r
torch.manual_seed(SEED); m = Bo.load(base, V)
if INIT == 'scratch': m = G.GG(V, 'gg', d=256, geo=True, grid='both').to(dev)
m.train(); [p.requires_grad_(True) for p in m.parameters()]
with torch.no_grad():                                                # the shared computation equals the model's own score
    c = [z[:24].to(dev) for z in SETS[0][0]]; x = m.image_state(S, SETS[0][1][:20], dev); a = grid_ll(m, x, c); b = m.loglik(x, [z.repeat(20, *([1] * (z.dim() - 1))) for z in c], torch.arange(20, device=dev).repeat_interleave(24)).view(20, 24); err = (a - b).abs().max().item(); tell('shared score against GG.loglik, largest difference', err, 'range', b.min().item(), b.max().item()); assert err < 5e-3
off = nn.ParameterDict({h: nn.Parameter(getattr(m, f'lp0_{h}').detach().clone()) for h in 'nmt'}); ls = nn.Parameter(torch.tensor(math.log(.5), device=dev)); opt = torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.is_floating_point()], weight_decay=1e-4), dict(params=[*off.parameters(), ls], weight_decay=0.)], LR); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + math.cos(math.pi * i / STEPS)))
cpu = torch.Generator().manual_seed(1000 + SEED); lab = torch.arange(BS, device=dev); best = (-1,); hist = []; TAUS = (0., .1)
def note(i):
    global best
    for tau in TAUS:
        for k, r in score(m, tau).items(): hist.append((i, tau, k, round(sum(r), 1)))
    q = max((h for h in hist if h[0] == i), key=lambda h: h[3]); tell('step', i, 'COCO val', [h[1:] for h in hist if h[0] == i], 'scale %.2f' % ls.exp())
    if q[3] > best[0]:
        best = (q[3], *q[:3])
        if not PILOT: os.makedirs(out, exist_ok=True); torch.save(m.state_dict(), out + 'best.pt')
if not PILOT: assert not os.path.exists(out + 'ctr.json'), 'this run exists'; os.makedirs(out, exist_ok=True); open(out + 'log.txt', 'w').write(open(f'{Bo.R}{base}/log.txt').readline())
note(0)
for i in range(STEPS):
    tot, L_ = 0., []
    for C, u, n, o in SETS:
        r = torch.randperm(len(u), generator=cpu)[:BS]; j = o[r] + (torch.rand(BS, generator=cpu) * n[r]).long(); c = [z[j].to(dev) for z in C]; x = m.image_state(S, u[r], dev); s = ls.exp(); P = grid_ll(m, x, c); w = sum((off[h][z.clamp(min=0)] * (z >= 0)).flatten(1).sum(1) for h, z in (('n', c[0]), ('m', c[1]), ('t', c[3]))); l = (F.cross_entropy((s * P).t(), lab) + F.cross_entropy(s * (P - w[None]), lab)) / 2; l.backward(); L_.append(l.item())
    nn.utils.clip_grad_norm_([*m.parameters(), *off.parameters(), ls], 5.); opt.step(); opt.zero_grad(); sch.step()
    if (i + 1) % 100 == 0: tell('step', i + 1, 'losses %.3f %.3f' % tuple(L_), 'GB %.1f' % (torch.cuda.max_memory_reserved() / 1e9))
    if (i + 1) % (300 if PILOT else 1000) == 0: note(i + 1)
if not PILOT: json.dump(dict(best=best, hist=hist, bs=BS, lr=LR, steps=STEPS, base=base), open(out + 'ctr.json', 'w'), indent=1)
print('CTR DONE', name, best)
