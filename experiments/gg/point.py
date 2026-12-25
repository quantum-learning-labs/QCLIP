"""Pointer gate (reports/2026-12-25_gg_pointer_gate.md): train ONLY the pointing step on single-noun VG region phrases with their boxes; test on the word-free relations (unseen photos)."""
import sys, os, json, pickle, collections, time, math, torch, torch.nn as nn, torch.nn.functional as F
sys.argv = ['whole.py', 'gw_e30d64_s0']; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'whole.py')).read(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); exec(src.split('def LL(')[0]); t0 = time.time()
NB = 12; ww = G.GG(V, 'gg', d=8, geo=True, grid='win').win_w.to(dev); wg = G.box_geom(wb).to(dev); wbd = wb.to(dev)
def sites_of(SS, idx, win_):
    """region states [B, M, 128], geometry [B, M, 5], boxes, valid"""
    f = SS['feat'][idx].to(dev).float(); g = SS['geom'][idx].to(dev)[..., :5]; b = SS['box'][idx].to(dev).float(); m = SS['mask'][idx].to(dev)
    if win_: pt = SS['grid'][idx].to(dev).float().flatten(1, 2); B = len(idx); f = torch.cat([f, torch.einsum('wp,ipd->iwd', ww, pt)], 1); g = torch.cat([g, wg.expand(B, -1, -1)], 1); b = torch.cat([b, wbd.expand(B, -1, -1)], 1); m = torch.cat([m, m.new_ones(B, len(wbd))], 1)
    return F.normalize(f, dim=-1), g, b, m
def IOU(t, b): lo, hi = torch.maximum(t[:, None, :2], b[..., :2]), torch.minimum(t[:, None, 2:], b[..., 2:]); q = (hi - lo).clamp(min=0).prod(-1); ar = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1); return q / (ar(t)[:, None] + ar(b) - q).clamp(min=1e-9)
rg = [x for x in pickle.load(open('out/gg/reg/regions.pkl', 'rb')) if len(x[1]['nouns']) == 1 and not x[1]['frames'] and V['n'](x[1]['nouns'][0])]; tst = set(row.tolist()); rg = [x for x in rg if x[0] not in tst]; seen = {x[0] for x in rg}; assert not seen & set(row.tolist()), 'test photo in the training text'
ph = sorted(seen); random.Random(5).shuffle(ph); hv = set(ph[:len(ph) // 20]); by = collections.defaultdict(list); [by[x[0]].append((V['n'](x[1]['nouns'][0]), x[2])) for x in rg]; trp, vap = [p for p in ph if p not in hv], sorted(hv); print('single-noun phrases', len(rg), 'photos', len(ph), 'held out', len(vap), f'{time.time() - t0:.0f}s', flush=True)
class Point(nn.Module):
    def __init__(s, form, geo):
        super().__init__(); s.form, s.geo = form, geo; d = 64 if form == 'born' else 256; s.E = nn.Embedding(len(V['n']), d); s.g = nn.Linear(133, 1)
        s.h = nn.Linear(133, d) if form == 'born' else nn.Sequential(nn.Linear(133, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, d))
        if form == 'mlp': nn.init.normal_(s.E.weight, std=.1)
        s.b = nn.Parameter(torch.zeros(len(V['n']))); s.register_buffer('lp0', V['n'].logp0.clone())
    def forward(s, f, g, m):
        """log pointer [B, M, Vn] before the softmax over sites"""
        x = torch.cat([f, g if s.geo else g * 0], -1); h = s.h(x)
        if s.form == 'born': return (s.g(x) + torch.log_softmax(s.lp0 + s.b + torch.log(.05 + .95 * 64 * (F.normalize(h, dim=-1) @ F.normalize(s.E.weight, dim=-1).t()).pow(2)), -1)).masked_fill(~m[..., None], NEG)
        return (h @ s.E.weight.t() + s.g(x)).masked_fill(~m[..., None], NEG)
def batch(ids, win_):
    f, g, b, m = sites_of(Str, torch.tensor(ids), win_); q = [(k, n, r) for k, i in enumerate(ids) for n, r in by[i]]; k, n = torch.tensor([x[0] for x in q], device=dev), torch.tensor([x[1] for x in q], device=dev); R = torch.tensor([x[2] for x in q], device=dev).float(); return f, g, m, k, n, (IOU(R, b[k]) >= .5) & m[k]
def train(form, win_, geo, ep=10):
    torch.manual_seed(0); random.seed(0); M = Point(form, geo).to(dev); o = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=1e-3); nb = len(trp) // 192; sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=ep * nb); best = (-1, None)
    for e in range(ep):
        M.train(); p = trp[:]; random.shuffle(p)
        for i in range(nb):
            f, g, m, k, n, y = batch(p[i * 192:(i + 1) * 192], win_); L = M(f, g, m)[k, :, n].log_softmax(-1); c = y.any(1); l = -torch.logsumexp(L.masked_fill(~y, NEG), -1)[c].mean(); o.zero_grad(); l.backward(); o.step(); sch.step()
        M.eval(); hit = []; cov_ = []
        with torch.no_grad():
            for i in range(0, len(vap), 192): f, g, m, k, n, y = batch(vap[i:i + 192], win_); a = M(f, g, m)[k, :, n].argmax(-1); hit.append(y.gather(1, a[:, None]).float()); cov_.append(y.any(1).float())
        v = torch.cat(hit).mean().item()
        if v > best[0]: best = (v, {a: b.clone() for a, b in M.state_dict().items()})
    M.load_state_dict(best[1]); return M.eval(), best[0], torch.cat(cov_).mean().item()
# --- test side
nid = torch.tensor([[V['n'](N(r[3])), V['n'](N(r[4]))] for r in ok], device=dev); TB = torch.stack([tb(0), tb(1)], 1).to(dev); cnt = collections.Counter((r[2], r[3], r[4]) for r in rel); rel_ok = torch.tensor([min(cnt[(r[2], r[3], r[4])], cnt[(r[2], r[4], r[3])]) / max(cnt[(r[2], r[3], r[4])], cnt[(r[2], r[4], r[3])]) >= .3 and r[2] != 'on' for r in ok]); RW, OUT = {}, {}
roles = {f'g2_e30d64_s{s}': Bo.load(f'g2_e30d64_s{s}', V) for s in range(3)}
@torch.no_grad()
def test(name, ptr, win_):
    """ptr(photo indices into S) -> log pointer [B, M, Vn]"""
    res = collections.defaultdict(list); od = []
    for c in torch.arange(len(u)).split(64):
        f, g, b, m = sites_of(S, c, win_); L = ptr(c, f, g, m); it = ((inv >= c[0]) & (inv <= c[-1])).nonzero().flatten(); od.append(it); ic = inv[it].to(dev) - int(c[0]); q = torch.stack([L[ic, :, nid[it.to(dev), j]].masked_fill(~m[ic], NEG).softmax(-1) for j in (0, 1)], 1); I_ = torch.stack([IOU(TB[it.to(dev), j], b[ic]) * m[ic] for j in (0, 1)], 1); a = q.argmax(-1); r = I_.gather(2, a[..., None]).squeeze(-1) >= .5
        res['one'].append(r.float().mean(1)); res['both'].append((r.all(1) & (a[:, 0] != a[:, 1])).float()); res['mass'].append((q * (I_ >= .5)).sum(-1).mean(1)); z = 0
        for w_ in roles.values(): e = w_.eta(w_.role_state(torch.cat([f.new_zeros(*g.shape[:2], 512), g, g[..., :1] * 0], -1))[ic], Cp[3][it.to(dev)][:, :1])[:, 0]; d = (q[:, 0, :, None] * q[:, 1, None] * torch.tanh((e[:, :, None] - e[:, None]) / 2)).sum((1, 2)); z = z + win(d) / 3
        res['dir'].append(z)
    o_ = torch.cat(od); return {k: torch.empty(len(ok)).index_copy_(0, o_, torch.cat(v).float().cpu()) for k, v in res.items()}
def boot(x, mk=None, seed=0):
    mk = torch.ones(len(x)).bool() if mk is None else mk; q, iv = torch.unique(cl[mk], return_inverse=True); s = torch.zeros(len(q)).index_add_(0, iv, x[mk]); c = torch.zeros(len(q)).index_add_(0, iv, torch.ones(int(mk.sum()))); j = torch.randint(len(q), (4000, len(q)), generator=torch.Generator().manual_seed(seed)); t = s[j].sum(1) / c[j].sum(1); return '%+.3f [%+.3f, %+.3f]' % (x[mk].mean(), t.quantile(.025), t.quantile(.975))
def show(n, r, extra=''): OUT[n] = r; print(f'{n:34s} one right {r["one"].mean():.3f}  both right {r["both"].mean():.3f}  mass {r["mass"].mean():.3f} | direction reliable {r["dir"][rel_ok].mean():.3f}  all {r["dir"].mean():.3f} {extra}', flush=True)
print('items', len(ok), 'reliable', int(rel_ok.sum()), '| both objects have a region: detector', round(((va >= .5) & (vb >= .5) & (ja != jb)).float().mean().item(), 3), '+ windows', round(((WIN[0][0] >= .5) & (WIN[1][0] >= .5) & (WIN[0][1] != WIN[1][1])).float().mean().item(), 3)); show('uniform over detector boxes', test('u', lambda c, f, g, m: f.new_zeros(*m.shape, len(V['n'])), False))
S2 = {k: v[u] for k, v in G.load_sites('train', '').items() if k in ('feat', 'geom', 'mask', 'glob', 'box')}     # B/32 crops of the test photos for G2
for p, w_ in (('g2', False), ('gd', False), ('gw', True)):
    rs = []
    for s in range(3):
        m_ = Bo.load(f'{p}_e30d64_s{s}', V); SS = S2 if p == 'g2' else S; off = 0
        def ptr(c, f, g, m, m_=m_, SS=SS): z = m_.image_state(SS, c, dev); return (z['logpi'][:, 2:, None] + m_.born_logp(z['phi'], 'n')[:, 2:])
        rs.append(test(p, ptr, w_))
    show('today ' + p.upper(), {k: torch.stack([r[k] for r in rs]).mean(0) for k in rs[0]})
ARMS = [('born', False, True), ('mlp', False, True), ('born', True, True), ('mlp', True, True), ('mlp', True, False)]; va_ = {}
for form, w_, geo in ARMS:
    n = f'trained {form} {"boxes + windows" if w_ else "boxes"}{"" if geo else " content only"}'; M, v, cv = train(form, w_, geo); va_[n] = v; torch.save(M.state_dict(), f'out/gg/probe/point_{form}_{"win" if w_ else "det"}{"" if geo else "_content"}.pt'); show(n, test(n, lambda c, f, g, m, M=M: M(f, g, m), w_), f'| held-out phrases {v:.3f} (region exists {cv:.3f}) {time.time() - t0:.0f}s')
ch = max(va_, key=va_.get); bt = max([k for k in OUT if k.startswith('today')], key=lambda k: OUT[k]['both'].mean()); print('\nCHOSEN on held-out training photos:', ch, '| best today:', bt)
print('(1) both right, chosen - best today', boot(OUT[ch]['both'] - OUT[bt]['both'])); print('(2) direction reliable, chosen - G2 pointer, same role layer', boot(OUT[ch]['dir'] - OUT['today G2']['dir'], rel_ok), '| all items', boot(OUT[ch]['dir'] - OUT['today G2']['dir']))
a = OUT[ch]['both'].bool(); b_ = OUT['today G2']['both'] > .5; print('direction reliable where the chosen pointer has both right: %.3f (n %d), otherwise %.3f' % (OUT[ch]['dir'][rel_ok & a].mean(), int((rel_ok & a).sum()), OUT[ch]['dir'][rel_ok & ~a].mean())); torch.save(OUT, 'out/gg/probe/point.pt'); print('POINT DONE', f'{time.time() - t0:.0f}s')
