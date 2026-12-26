"""Is the evidence of words read one by one over-counted, and does correcting it (no training of the model) raise retrieval?
 Scores L(photo, caption) = log p(caption | photo) of a trained model.  If the words were really independent given the photo, L would be calibrated: p(photo | caption) = softmax over a gallery of 1 x L.
 Fit on the 1,000 validation photos by likelihood:  p(photo | caption) = softmax of T(caption) x L,   log T = a0 + a1 log(number of words) + a2 log(spread of L over 1,000 training photos)
 T < 1 = the words repeat each other and are counted too often.   T(caption) cannot change the order of PHOTOS for one caption; it changes the order of CAPTIONS for one photo:
     S = T L - log mean over the training photos of exp(T L)
 Second step, photo side: S - beta x log mean over 5,000 validation captions of exp(S) (typical photos that fit everything), beta chosen on validation photos (own captions masked there).
   arr_cal.py c256 <seeds>       trained C256 models, nothing retrained
   arr_cal.py words <seeds>      arr_obj.py's one-by-one word list ('describe', width 512), retrained in ~1 min per seed, on the same photo vectors as the normalised sum
   -> out/gg/arr/cal_<which>.json"""
import os, sys, json, math, torch
which, SEEDS_ = sys.argv[1], sys.argv[2]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); SEEDS = [int(x) for x in SEEDS_.split(',')]; OUT = 'out/gg/arr/'
if which == 'c256':
    sys.argv = ['dials.py', 'none']; import dials as X; data = X.Data(['c256']); dev = X.dev; nw = {k: sum((c.flatten(1) >= 0).sum(1) for c in (data.enc[k][0], data.enc[k][1], data.enc[k][3])).to(dev).float() for k in ('val', 'test')}; CI = {k: data.sets[k][4] for k in nw}
    def tables(seed):
        rd = data.reader('c256', seed).set(tau=.1); o = {}
        for k in ('val', 'test'):
            where, rows = data.sets[k][:2]; o[k] = X.cross(rd, data.S[where]['c256'], rows, data.enc[k]), X.cross(rd, data.S['bank']['c256'], torch.arange(1000), data.enc[k])
        return o
else:
    src = open(os.path.join(here, 'arr_obj.py')).read(); sys.argv = ['arr_obj.py', SEEDS_]; E = {'__name__': 'obj', '__file__': os.path.join(here, 'arr_obj.py')}; s = src[:src.index('R = {}\n')]; assert s.count('return dict(rsum=sum(t)') == 1; s = s.replace('return dict(rsum=sum(t)', 'return m, dict(rsum=sum(t)'); exec(compile(s, 'obj_all', 'exec'), E); X, dev = E['X'], E['dev']; CI = {k: E['sets'][k][2] for k in ('val', 'test')}; nw = {k: sum((c >= 0).sum(1) for c in E['sets'][k][1]).float() for k in ('val', 'test')}
    def tables(seed):
        with torch.enable_grad(): m, _ = E['train']('describe', 512, seed)
        return {k: (E['full'](m, E['sets'][k][0], E['sets'][k][1]), E['full'](m, E['bank'], E['sets'][k][1])) for k in ('val', 'test')}
lme = X.Bo.lme; ev = lambda P, ci: X.recalls(X.ranks(P, P, ci)); fmt = lambda r: f'rsum {sum(r):.1f}  photo for caption {sum(r[:3]):.1f}  caption for photo {sum(r[3:]):.1f}'; R = {}
for seed in SEEDS:
    with torch.no_grad(): t = tables(seed)
    L, b = t['val']; ci = CI['val']; own = torch.arange(len(ci), device=dev); f = {k: torch.stack([torch.ones_like(nw[k]), nw[k].clamp(min=1).log(), t[k][1].std(0).clamp(min=1e-3).log()]) for k in t}; mu = f['val'][1:].mean(1, keepdim=True); [f[k].__setitem__(slice(1, 3), f[k][1:] - mu) for k in f]
    nll = lambda T: -(torch.log_softmax(L * T, 0)[ci, own]).mean() / math.log(2); res = {'nll_T1': nll(torch.ones(len(ci), device=dev)).item()}; fits = {}
    for name, use in (('one T for all', [0]), ('T from number of words', [0, 1]), ('T from spread', [0, 2]), ('T from both', [0, 1, 2])):
        a = torch.zeros(3, device=dev, requires_grad=True); opt = torch.optim.LBFGS([a], lr=.5, max_iter=60, line_search_fn='strong_wolfe'); mk = torch.zeros(3, device=dev); mk[use] = 1.
        def closure(): opt.zero_grad(); l = nll(((a * mk)[:, None] * f['val']).sum(0).exp()); l.backward(); return l
        l = opt.step(closure); fits[name] = (a * mk).detach(); res[name] = dict(a=fits[name].tolist(), bits_lost_val=closure().item())
    with torch.no_grad():
        P0 = {k: t[k][0] - lme(t[k][1])[None] for k in t}; res['now'] = {k: ev(P0[k], CI[k]) for k in t}; print(f'seed {seed} now                          {fmt(res["now"]["test"])}  | val {sum(res["now"]["val"]):.1f}  bits missed per caption (val gallery of {len(L)}): {res["nll_T1"]:.2f}', flush=True); S = {}
        for name, a in fits.items():
            T = {k: (a[:, None] * f[k]).sum(0).exp() for k in t}; S[name] = {k: T[k] * t[k][0] - lme(T[k] * t[k][1])[None] for k in t}; r = {k: ev(S[name][k], CI[k]) for k in t}; res[name].update(test=r['test'], val=r['val'], T_mean=T['test'].mean().item(), T_by_words={int(n): T['test'][nw['test'] == n].mean().item() for n in range(2, 13) if (nw['test'] == n).any()})
            print(f'seed {seed} {name:28s} {fmt(r["test"])}  | val {sum(r["val"]):.1f}  bits missed {res[name]["bits_lost_val"]:.2f}  T mean {T["test"].mean():.2f}  by words ' + ' '.join(f'{n}:{v:.2f}' for n, v in res[name]['T_by_words'].items() if n in (2, 4, 6, 8, 10, 12)), flush=True)
        # photo side on top of the choice made on val
        best = max(fits, key=lambda n: sum(res[n]['val'][3:])); Sv, St = S[best]['val'], S[best]['test']; a = fits[best]; Tv = (a[:, None] * f['val']).sum(0).exp(); own_mask = torch.zeros_like(Sv, dtype=torch.bool); own_mask[ci, own] = True; offv = torch.logsumexp(Sv.masked_fill(own_mask, -1e30), 1) - math.log(len(ci) - 5)
        where_ = None
        if which == 'c256':
            rd = data.reader('c256', seed).set(tau=.1); w, rows = data.sets['test'][:2]; Lc = X.cross(rd, data.S[w]['c256'], rows, data.enc['val'])
        else: Lc = None
        if Lc is not None:
            offt = torch.logsumexp(Tv * Lc - lme(Tv * t['val'][1])[None], 1) - math.log(len(ci)); grid = {be: ev(Sv - be * offv[:, None], ci) for be in (0., .25, .5, .75, 1.)}; be = max(grid, key=lambda k: sum(grid[k][:3])); r = ev(St - be * offt[:, None], CI['test']); two = r[:3] + res[best]['test'][3:]; res['photo side'] = dict(beta=be, best=best, test=r, val=grid[be], each_direction_its_own=two); print(f'seed {seed} + photo side, beta {be} ({best})  {fmt(r)}   each direction with its own rule: {sum(two):.1f}', flush=True)
        res['chosen'] = best
    R[seed] = res; json.dump(R, open(f'{OUT}cal_{which}.json', 'w'), indent=1); del t, S, P0, L, b; torch.cuda.empty_cache()
m = lambda f: sum(f(R[s]) for s in SEEDS) / len(SEEDS); print(f'== {which}: now {m(lambda r: sum(r["now"]["test"])):.1f}  ' + '  '.join(f'{n} {m(lambda r: sum(r[n]["test"])):.1f}' for n in ('one T for all', 'T from number of words', 'T from spread', 'T from both')) + f'   chosen on val {m(lambda r: sum(r[r["chosen"]]["test"])):.1f}' + (f'   + photo side {m(lambda r: sum(r["photo side"]["each_direction_its_own"])):.1f}' if which == 'c256' else '')); print('CAL DONE')
