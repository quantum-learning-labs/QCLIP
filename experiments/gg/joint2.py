"""joint.py fit again, scored on ALL word-free items and on the RELIABLE ones (rarer direction >= 30% as common as the other in VG, predicate not 'on'; rule chosen after the blind audit, before this run).
New: 'offset' arms = residual learning: loss -log sigmoid(l_words + f(image)), l_words = leave-one-out log-odds of the direction from the training words; the test uses f(image) alone."""
import sys, os; sys.argv = ['joint.py', 'fit']; src = open(os.path.join(os.path.dirname(__file__), 'joint.py')).read(); a, b = src.split("    ARMS = {"); exec(a)
N = collections.Counter((r[2], r[3], r[4]) for r in rel); ARMS = {'positions': (['geom'], 0, 0), 'crops + positions': (['sep', 'geom'], 0, 0), 'photo + positions': (['roi448', 'geom'], 0, 0), 'pair crop + positions': (['ctx', 'geom'], 0, 0), 'crops + positions, pair head': (['sep', 'geom'], 2, 0), 'photo + positions, pair head': (['roi448', 'geom'], 2, 0), 'crops only': (['sep'], 0, 0), 'photo only': (['roi448'], 0, 0), 'positions, pair head': (['geom'], 2, 0), 'positions, offset': (['geom'], 0, 1), 'photo + positions, offset': (['roi448', 'geom'], 0, 1), 'photo + positions, pair head, offset': (['roi448', 'geom'], 2, 1)}
te = FO[0][1] + FO[1][1]; cl = torch.tensor([r[5] for r in te]); q = torch.tensor([min(N[(r[2], r[3], r[4])], N[(r[2], r[4], r[3])]) / max(N[(r[2], r[3], r[4])], N[(r[2], r[4], r[3])]) for r in te]); on = torch.tensor([r[2] == 'on' for r in te]); beh = torch.tensor([r[2] == 'behind' for r in te]); ok = (q >= .3) & ~on; SUB = {'all': torch.ones(len(te)).bool(), 'reliable': ok, "'on'": on, 'behind (reliable)': ok & beh, 'other (reliable)': ok & ~beh}; print({k: int(v.sum()) for k, v in SUB.items()}); W = {}; t0 = time.time()
def prior(tr):
    J = collections.Counter((r[2], r[3], r[4]) for r in tr); S = collections.Counter((r[2], r[3]) for r in tr); B = collections.Counter((r[2], r[4]) for r in tr); o = []
    for r in tr:
        p, s, t = r[2:5]; l = math.log((S[(p, s)] - .9) * (B[(p, t)] - .9)) - math.log((B[(p, s)] + .1) * (S[(p, t)] + .1)); w = 1 / (1 + math.exp(-l)); z = (J[(p, s, t)] - 1 + 2 * w) / (J[(p, s, t)] - 1 + J[(p, t, s)] + 2); o.append(math.log(max(z, 1e-4) / max(1 - z, 1e-4)))
    return torch.tensor(o, device=dev).float()
for n, (nm, uni, off) in ARMS.items():
    L = []
    for tr, tt in FO:
        x, u = side(nm, tr); xt, ut = side(nm, tt); p, pt = (torch.tensor([PV[r[2]] for r in z], device=dev) for z in (tr, tt)); s = 0; l0 = prior(tr) * off; u, ut = u * 0, ut * 0
        for sd in range(3):
            torch.manual_seed(sd); m = Pot(x.shape[-1], uni > 0).to(dev); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
            for e in range(4):
                for i in torch.randperm(len(p), device=dev).split(1024): l = -F.logsigmoid(l0[i] + m(x[i], u[i], p[i])).mean(); o.zero_grad(); l.backward(); o.step()
            m.eval()
            with torch.no_grad(): s = s + m(xt, ut, pt)
        L.append(s.cpu())
    W[n] = (torch.cat(L) > 0).float(); print(f'{n:38s}', '  '.join(f'{k} {W[n][v].mean():.3f}' for k, v in SUB.items()), f'{time.time() - t0:.0f}s', flush=True)
uq, inv = torch.unique(cl, return_inverse=True); ix = torch.randint(len(uq), (3000, len(uq)), generator=torch.Generator().manual_seed(0))
def bo(w, mk): c = torch.zeros(len(uq)).index_add_(0, inv, mk.float()); s = torch.zeros(len(uq)).index_add_(0, inv, w * mk); t = s[ix].sum(1) / c[ix].sum(1).clamp(min=1); return '%+.3f [%+.3f, %+.3f]' % (s.sum() / c.sum(), t.quantile(.025), t.quantile(.975))
print('reliable: positions', bo(W['positions'], ok), '| photo + positions', bo(W['photo + positions'], ok))
for a, b in (('photo + positions', 'positions'), ('crops + positions', 'positions'), ('photo + positions', 'crops + positions'), ('pair crop + positions', 'crops + positions'), ('photo + positions, pair head', 'photo + positions'), ('positions, pair head', 'positions'), ('photo only', 'crops only'), ('positions, offset', 'positions'), ('photo + positions, offset', 'photo + positions'), ('photo + positions, pair head, offset', 'photo + positions, pair head')): print(f'{a} - {b}: reliable', bo(W[a] - W[b], ok), ' all', bo(W[a] - W[b], SUB['all']))
print('JOINT2 DONE')
