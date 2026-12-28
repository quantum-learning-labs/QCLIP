"""A simple phrase-to-region reader, trained like the sentence-encoder controls (plan: 2026-12-28_simple_matching_reader_plan).  M1: noun phrases and predicates, each on its softly best site, added.  M2: + log p(order of the two nouns | box positions of their sites).
   vgx_match.py <m1|m2> <seeds> [pilot]      -> out/gg/vgx/match_<m>_s<seed>.weights.pt, cells/match_<m>_s<seed>.pt, match_<m>.json.   pilot: 600 steps, COCO val only"""
import json, math, os, pickle, sys, time, torch, torch.nn as nn, torch.nn.functional as F
KIND, SEEDS, PILOT = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], 'pilot' in sys.argv; TEXT = ([a[5:] for a in sys.argv if a.startswith('text=')] + ['phrase'])[0]; BS = ([int(a[3:]) for a in sys.argv if a.startswith('bs=')] + [1024])[0]; TAG = KIND + ('' if TEXT == 'phrase' else '_' + TEXT) + ('' if BS == 1024 else f'_b{BS}'); here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); O = 'out/gg/vgx/'; dev = 'cuda'; t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); POS = KIND == 'm2'
cs = open(os.path.join(here, 'arr_pairs_ctl.py')).read(); a, b = cs.index("if MODE == 'ladder':"), cs.index("    aro = E['X'].Bo.imgmap('img_aro.pt')"); K = dict(REST=['phrases:sum', 'regions'], here=here, os=os, sys=sys, json=json, pickle=pickle, torch=torch, F=F, dev=dev, tell=tell, OUT='out/gg/arr/', MODE='ladder'); exec(compile(cs[a:b], 'ladder', 'exec'), K); E = K['E']; X, data = E['X'], E['data']; G = X.G; un, clean, np_ = E['E']['unit'], E['clean'], E['np_']; rim, num, off = K['rim'], K['num'], K['off']
# ---------------- photos: 12 detector sites + whole photo, vectors [I, 13, 640], mask, geometry [I, 13, 6]
def sites(A, B, rows=None):
    r = slice(None) if rows is None else rows; f = torch.cat([torch.cat([un(A['feat'][r]), un(B['feat'][r])], -1), torch.cat([un(A['glob'][r]), un(B['glob'][r])], -1)[:, None]], 1).half(); n = len(f); g = torch.cat([B['geom'][r].float(), torch.tensor([.5, .5, 1, 1, 0, 1.]).expand(n, 1, 6)], 1).half(); return f, torch.cat([B['mask'][r], torch.ones(n, 1, dtype=torch.bool)], 1), g
load = lambda sp: sites(G.sites(f'data/react/graphs_{sp}.pt', f'data/react/crops_{sp}.pt'), G.grid_sites(sp, ('box', 'glob'))); gpu = lambda S: tuple(x.to(dev) for x in S)
TR = gpu(load('train')); PH = {k: gpu(sites(data.S[v[0]]['g2'], data.S[v[0]]['gd'], v[1])) for k, v in data.sets.items() if k in ('val', 'test')}; PH['bank'] = gpu(sites(data.S['bank']['g2'], data.S['bank']['gd'], torch.arange(1000))); tell('sites', tuple(TR[0].shape))
# ---------------- texts: noun phrases [N, 8], predicates [N, 6], frames [N, 6, 2] (positions of the two nouns), all into one table of CLIP text vectors
voc, NN, NP = {}, 8, 6
def index(S):
    n, p, f = (torch.full((len(S), *k), -1, dtype=torch.int32) for k in ((NN,), (NP,), (NP, 2)))
    for i, s in enumerate(S):
        u = [voc.setdefault(clean(np_(s, k)) or 'a', len(voc)) for k in range(min(len(s['nouns']), NN))] or [voc.setdefault('a', len(voc))]; n[i, :len(u)] = torch.tensor(u, dtype=torch.int32); fr = [(voc.setdefault(clean(q) or 'a', len(voc)), x, y) for x, q, y in s['frames'] if x < NN and y < NN][:NP]
        if fr: t = torch.tensor(fr, dtype=torch.int32); p[i, :len(fr)] = t[:, 0]; f[i, :len(fr)] = t[:, 1:]
    return n.to(dev), p.to(dev), f.to(dev)
TX = {'train': index(E['trS']), 'reg': index(E['RS']), **{k: index(E['sets'][k][1]) for k in ('val', 'test')}}
sys.argv = ['vgx_score.py', 'none']; sc = open(os.path.join(here, 'vgx_score.py')).read(); Q = {'__name__': 'cells', '__file__': os.path.join(here, 'vgx_score.py')}; exec(compile(sc[:sc.index("if MODE == 'c256':")], 'cells', 'exec'), Q); TX['new'] = index(Q['strs']); Z = E['ctext'](list(voc)) if TEXT == 'phrase' else None
if TEXT != 'phrase':
    seen = set(); [seen.update(TX[k][0][TX[k][0] >= 0].tolist() + TX[k][1][TX[k][1] >= 0].tolist()) for k in ('train', 'reg')]; ph = list(voc); wv = {}; W = torch.full((len(ph), 6), -1, dtype=torch.long)
    known = {w for i in seen for w in ph[i].split()} if TEXT == 'learn' else None
    for i, q in enumerate(ph):
        ws = [wv.setdefault(w, len(wv)) for w in q.split()[:6] if known is None or w in known]
        if ws: W[i, :len(ws)] = torch.tensor(ws, dtype=torch.long)
    W = W.to(dev); tell('words', len(wv), 'phrases with no known word', int((W[:, 0] < 0).sum()), 'of', len(ph)); ZW = E['ctext'](list(wv)).float() if TEXT == 'cword' else None
tell('texts', {k: len(v[0]) for k, v in TX.items()}, 'phrases', len(voc))
class Match(nn.Module):
    def __init__(s, d=512, w=1024, k=32):
        super().__init__(); s.emb = nn.Embedding(len(wv) + 1, 512) if TEXT == 'learn' else None; s.emb is None or nn.init.normal_(s.emb.weight, std=.05); s.f = nn.Sequential(nn.Linear(641, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.fr = nn.Linear(641, d); s.u = nn.Sequential(nn.Linear(512, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.ur = nn.Linear(512, d); s.off = nn.Linear(512, 1); nn.init.zeros_(s.off.weight); nn.init.zeros_(s.off.bias); s.ls = nn.Parameter(torch.tensor(math.log(20.))); s.sharp = nn.Parameter(torch.tensor(math.log(20.)))
        if POS: s.ga, s.gb = (nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, k)) for _ in range(2)); s.p = nn.Linear(512, k)
    def zt(s, ids):
        if TEXT == 'phrase': return Z[ids.long()].float()
        w = W[ids.long()]; k = (w >= 0).float()[..., None]; x = (ZW[w.clamp(min=0)] if TEXT == 'cword' else s.emb(w.clamp(min=0))) * k
        return F.normalize(x.sum(1) / k.sum(1).clamp(min=1), dim=-1) if TEXT == 'cword' else x.sum(1)
    def photo(s, S): x, m, g = S; t = torch.zeros(*x.shape[:2], 1, device=dev); t[:, -1] = 1; x = torch.cat([x.float(), t], -1); return F.normalize(s.f(x) + s.fr(x), dim=-1), m, g.float()
    def score(s, P, T):
        """[photos, captions] and, per relation, the order logit [photos, relations] with the caption of each relation"""
        v, m, g = P; n, p, f = T; nC = len(n); al = torch.cat([n, p], 1); on = al >= 0; z = s.zt(al[on]); cap = torch.arange(nC, device=dev)[:, None].expand_as(al)[on]; t = F.normalize(s.u(z) + s.ur(z), dim=-1); sh = s.sharp.exp().clamp(max=100)
        q = torch.einsum('bsd,ud->bus', v, t).float() * sh; q = q.masked_fill(~m[:, None], -1e4); lse = (torch.logsumexp(q, -1) - m.sum(1).float().log()[:, None]) / sh; o = lse * s.ls.exp().clamp(max=100) - s.off(z).float()[:, 0]; out = torch.zeros(len(v), nC, device=dev).index_add_(1, cap, o); R = None
        if POS:
            on2 = p >= 0; c2 = torch.arange(nC, device=dev)[:, None].expand_as(p)[on2]; slot = torch.full(al.shape, -1, dtype=torch.long, device=dev); slot[on] = torch.arange(len(z), device=dev); A, B = s.ga(g).float(), s.gb(g).float(); u = s.p(s.zt(p[on2])).float(); ix = [slot[c2, f[on2][:, j].long()] for j in (0, 1)]; w = [torch.softmax(q[:, i], -1) for i in ix]; e = lambda h, y: torch.einsum('bfs,bsk->bfk', w[h], y); R = ((e(0, A) * e(1, B) - e(1, A) * e(0, B)) * u).sum(-1); out = out.index_add(1, c2, F.logsigmoid(R)); R = (R, c2)
        return out, R
def table(m, P, T, pb=250, cb=2000):
    out = torch.empty(len(P[0]), len(T[0]), device=dev)
    for i in range(0, len(P[0]), pb):
        v = m.photo(tuple(x[i:i + pb] for x in P))
        for j in range(0, len(T[0]), cb): out[i:i + pb, j:j + cb] = m.score(v, tuple(x[j:j + cb] for x in T))[0]
    return out
@torch.no_grad()
def evaluate(m, k): P, b, ci = table(m, PH[k], TX[k]), table(m, PH['bank'], TX[k]), E['sets'][k][3]; return {'raw': X.recalls(X.ranks(P, P, ci)), 'pmi': X.recalls(X.ranks(W := P - X.Bo.lme(b)[None], W, ci))}
imgs, tab = E['imgs'], E['tab']; lab = torch.arange(BS, device=dev); STEPS = 600 if PILOT else 6000; res = []
for seed in SEEDS:
    torch.manual_seed(seed); m = Match().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + math.cos(math.pi * i / STEPS))); best = (-1, None, None, 0); hist = []
    def loss(rows, T):
        with torch.autocast('cuda', dtype=torch.bfloat16): P, R = m.score(m.photo(tuple(x[rows] for x in TR)), T)
        l = (F.cross_entropy(P, lab) + F.cross_entropy(P.t(), lab)) / 2; o = -F.logsigmoid(R[0][R[1], torch.arange(len(R[1]), device=dev)]).mean() if R is not None and len(R[1]) else torch.zeros((), device=dev); return l, o
    for i in range(STEPS):
        r = torch.randperm(len(imgs), device=dev)[:BS]; j = tab[r, torch.randint(5, (BS,), device=dev)]; l, o = loss(imgs[r], tuple(x[j] for x in TX['train'])); r = torch.randperm(len(rim), device=dev)[:BS]; j = off[r] + (torch.rand(BS, device=dev) * num[r]).long(); l2, o2 = loss(rim[r], tuple(x[j] for x in TX['reg']))
        opt.zero_grad(); (l + l2 + o + o2).backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
        if (i + 1) % (200 if PILOT else 750) == 0:
            m.eval(); v = evaluate(m, 'val'); m.train(); n = max(v, key=lambda k: sum(v[k])); hist.append(round(sum(v[n]), 1)); tell(KIND, 'seed', seed, 'step', i + 1, 'losses %.3f %.3f order %.3f %.3f' % (l, l2, o, o2), 'val', hist[-1], n, 'scale %.1f sharp %.1f' % (m.ls.exp(), m.sharp.exp()), 'GB %.1f' % (torch.cuda.max_memory_reserved() / 1e9))
            if sum(v[n]) > best[0]: best = (sum(v[n]), n, {k: x.detach().clone() for k, x in m.state_dict().items()}, i + 1)
    if PILOT: continue
    m.load_state_dict(best[2]); m.eval(); torch.save(best[2], f'{O}match_{TAG}_s{seed}.weights.pt'); t = evaluate(m, 'test')[best[1]]; res.append(dict(rsum=sum(t), R=t, val=best[0], norm=best[1], step=best[3], hist=hist)); tell(KIND, 'seed', seed, 'COCO5k rsum %.1f' % sum(t), 'step', best[3], best[1])
    if seed == SEEDS[0]: NEW = gpu(load('vgx'))
    with torch.no_grad():
        V = [m.photo(tuple(x[k:k + 1024] for x in NEW)) for k in range(0, len(NEW[0]), 1024)]; V = tuple(torch.cat(x) for x in zip(*V))
        def cells(pc):
            u, inv = torch.unique(pc, dim=0, return_inverse=True); o = torch.empty(len(u)); pr = torch.unique(u[:, 0])
            for q in pr.split(64): sel = ((u[:, 0] >= q[0]) & (u[:, 0] <= q[-1])).nonzero()[:, 0]; c, ci = torch.unique(u[sel, 1], return_inverse=True); P = m.score(tuple(x[q.to(dev)] for x in V), tuple(x[c.to(dev)] for x in TX['new']))[0].cpu(); o[sel] = P[torch.searchsorted(q, u[sel, 0].contiguous()), ci]
            return o[inv]
        Q['keep'](f'match_{TAG}_s{seed}', Q['CELLS'](cells))
    json.dump(res, open(f'{O}match_{TAG}.json', 'w'), indent=1)
print('MATCH DONE', TAG)
