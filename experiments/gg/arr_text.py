"""How much does a caption's ARRANGEMENT say once its words are known, and does the photo settle it?  Text only, no images.  Report 2026-12-26_retrieval_and_structure.md
caption = words (nouns, modifiers, predicates) + arrangement (who holds a modifier, which nouns a predicate joins, in which direction)
  arr_text.py people   captions of the SAME photo against captions of DIFFERENT photos that use the same words: how often do they agree on the arrangement (model-free, CPU)
  arr_text.py same     how many captions meet a caption of another photo with the same words in another arrangement (CPU)
  arr_text.py guess    a small text-only model guesses the arrangement from the words; its error and log loss bound what the words leave open (GPU)   -> out/gg/arr/guess.pt"""
import collections, itertools, json, math, os, pickle, random, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gg as G
OUT = 'out/gg/arr/'; os.makedirs(OUT, exist_ok=True); t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True)


def questions(s):
    """two-way questions about the arrangement that the words of one caption leave open: {(kind, noun, noun, word...): answer}, the two nouns in alphabetical order, answer True = the first one"""
    q, bad = {}, set(); N = s['nouns']; once = {x for x, k in collections.Counter(N).items() if k == 1}

    def put(key, v):
        if q.setdefault(key, v) != v: bad.add(key)
    held = collections.defaultdict(set)
    for x, ms in zip(N, s['mods']):
        for m in ms: held[m].add(x)
    for m, xs in held.items():                                                     # who holds modifier m: its noun or another noun of the caption
        for x in xs & once:
            for y in once - xs: put(('holder', *sorted((x, y)), m), x < y)
    fr = {(N[a], p, N[c]) for a, p, c in s['frames']}
    for x, p, y in fr:
        if x != y: put(('direction', *sorted((x, y)), p), x < y)                    # who is the subject
        if len({x, y} & once) == 2:
            for z in once - {x, y}:                                                 # which noun the predicate starts from / ends at
                if (z, p, y) not in fr: put(('starts from', *sorted((x, z)), p, y), x < z)
                if (x, p, z) not in fr: put(('ends at', *sorted((y, z)), p, x), y < z)
    return {k: v for k, v in q.items() if k not in bad}


H2 = lambda p: 0. if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def people(caps):
    """caps: photo -> list of structures.  For every question asked by two captions of one photo: agreement of that pair, and of pairs from different photos on the same question (same question weights)."""
    per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for i, ss in enumerate(caps):
        for s in ss:
            for k, v in questions(s).items(): per[k][i][0 if v else 1] += 1
    rows = collections.defaultdict(list)
    for k, ph in per.items():
        same = sum(a + b >= 2 for a, b in ph.values())
        if not same or len(ph) < 2: continue
        pairs = sum((a + b) * (a + b - 1) / 2 for a, b in ph.values()); hit = sum(a * (a - 1) / 2 + b * (b - 1) / 2 for a, b in ph.values())
        A, B = sum(a for a, _ in ph.values()), sum(b for _, b in ph.values()); own = sum((a + b) ** 2 for a, b in ph.values()); ownhit = sum(a * a + b * b for a, b in ph.values())
        rows[k[0]].append((pairs, hit, pairs * (A * A + B * B - ownhit) / ((A + B) ** 2 - own), pairs * H2(A / (A + B)), pairs * 2 * A * B / (A + B) ** 2, k, A + B))
    return rows


def summary(R, boot=1000):
    X = torch.tensor([r[:5] for r in R], dtype=torch.double); f = lambda x: (x[1] / x[0], x[2] / x[0], (x[1] - x[2]) / (x[0] - x[2]), x[3] / x[0], x[4] / x[0])
    g = torch.Generator().manual_seed(0); S = torch.stack([X[torch.randint(len(X), (len(X),), generator=g)].sum(0) for _ in range(boot)]); k = (S[:, 1] - S[:, 2]) / (S[:, 0] - S[:, 2]); same, diff, kap, h, gini = map(float, f(X.sum(0)))
    v = (same - diff) / 2                                                            # variance of the photo's own probability around the word default
    return dict(questions=len(R), pairs=int(X[:, 0].sum()), same=same, diff=diff, kappa=kap, kappa_ci=(k.quantile(.025).item(), k.quantile(.975).item()), bits_open=h, bits_photo=kap * h, bits_photo_max=min(h, h - 2 * gini + 4 * v))


def run_people():
    st = pickle.load(open(G.ST, 'rb')); caps = st['train'] + st['val']; say('photos', len(caps)); n = collections.Counter(); C = 0
    for ss in caps[::10]:
        for s in ss: C += 1; n.update(k[0] for k in questions(s)); n['frames'] += len(s['frames']); n['mods'] += sum(map(len, s['mods'])); n['nouns'] += len(s['nouns'])
    print('per caption:', {k: round(v / C, 2) for k, v in n.items()}); rows = people(caps); res = {}
    for kind, R in rows.items(): res[kind] = summary(R); print(f'{kind:12s}', {k: (round(v, 3) if isinstance(v, float) else tuple(round(x, 3) for x in v) if isinstance(v, tuple) else v) for k, v in res[kind].items()}, flush=True)
    by = collections.defaultdict(list); [by[r[5][3]].append(r) for r in rows['direction']]
    print('direction by predicate (pairs, same photo, different photos, share settled by the photo):')
    for p, R in sorted(by.items(), key=lambda x: -sum(r[0] for r in x[1]))[:22]: s = summary(R, 200); print(f'   {p:16s} {s["pairs"]:7d}  {s["same"]:.3f}  {s["diff"]:.3f}  {s["kappa"]:+.2f} [{s["kappa_ci"][0]:+.2f}, {s["kappa_ci"][1]:+.2f}]')
    op = [r for r in rows['direction'] if .25 <= r[4] / r[0]]; res['direction, both ways common'] = summary(op); print('direction, only word triples whose rarer direction is at least about 15%:', {k: v for k, v in res['direction, both ways common'].items()})
    json.dump(res, open(OUT + 'people.json', 'w'), indent=1); say('PEOPLE DONE')


STOP = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'being', 'there', 'and', 'its', 'his', 'her', 'their', 'it', 's', 'that', 'this', 'some'}
raw_words = lambda t: tuple(w for w in re.sub(r'[^\w\s]', ' ', str(t).lower()).split() if w not in STOP)


def run_same():
    import pandas as pd
    st = pickle.load(open(G.ST, 'rb')); df = pickle.load(open(G.D + 'mscoco/processed/validation.pkl', 'rb')); tr = pickle.load(open(G.D + 'mscoco/processed/tn/train.pkl', 'rb')); res = {}
    words = lambda s: (tuple(sorted(s['nouns'])), tuple(sorted(m for ms in s['mods'] for m in ms)), tuple(sorted(p for _, p, _ in s['frames'])))
    arr = lambda s: (tuple(sorted((x, tuple(sorted(ms))) for x, ms in zip(s['nouns'], s['mods']))), tuple(sorted((s['nouns'][a], p, s['nouns'][c]) for a, p, c in s['frames'])))
    parsed = lambda caps: [(i, words(s), arr(s)) for i, ss in enumerate(caps) for s in ss]; text = lambda d: [(i, tuple(sorted(w)), w) for i, c in enumerate(d['captions']) for t in c for w in [raw_words(t)]]
    for name, X in (('test 5,000 photos, parsed', parsed(st['coco5k'])), ('test 5,000 photos, raw words', text(df)), ('train 113,287 photos, parsed', parsed(st['train'])), ('train 113,287 photos, raw words', text(tr))):
        g = collections.defaultdict(lambda: collections.defaultdict(set)); [g[w][a].add(i) for i, w, a in X]; other = same = 0
        for i, w, a in X:
            other += any(q - {i} for b, q in g[w].items() if b != a); same += bool(g[w][a] - {i})
        res[name] = dict(captions=len(X), same_words_other_arrangement=other, same_words_same_arrangement=same); print(name, res[name], '= %.2f%% / %.2f%%' % (100 * other / len(X), 100 * same / len(X)), flush=True)
        ex = [(w, list(g[w])[:3]) for w in g if len(g[w]) > 1 and len(set().union(*g[w].values())) > 1]; random.Random(0).shuffle(ex); [print('     ', ' | '.join(' '.join(a) if isinstance(a[0], str) else str(a[1]) + ' ' + str([x for x in a[0] if x[1]]) for a in e[1])) for e in ex[:6]]
    json.dump(res, open(OUT + 'same.json', 'w'), indent=1); say('SAME DONE')


class Guess(nn.Module):
    """scores for 'noun x holds modifier m' and 'predicate p goes from noun x to noun y', words only"""
    def __init__(s, vn, vm, vt, vp, d=192):
        super().__init__(); s.n, s.m, s.t, s.p = nn.Embedding(vn, d), nn.Embedding(vm, d), nn.Embedding(vt + 1, d, padding_idx=vt), nn.Embedding(vp, d); s.n2 = nn.Embedding(vn, d)
        s.h = nn.Sequential(nn.Linear(3 * d, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 1)); s.f = nn.Sequential(nn.Linear(6 * d, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))

    def holder(s, m, N): e, x = s.m(m)[:, None].expand(-1, N.shape[1], -1), s.n(N); return s.h(torch.cat([e, x, e * x], -1)).squeeze(-1)

    def pair(s, tok, ps, N):
        e = s.t(tok).sum(1) + s.p(ps); K = N.shape[1]; a, b = s.n(N)[:, :, None].expand(-1, -1, K, -1), s.n2(N)[:, None].expand(-1, K, -1, -1); e = e[:, None, None].expand(-1, K, K, -1)
        return s.f(torch.cat([e, a, b, e * a, e * b, a * b], -1)).squeeze(-1)


def run_guess(KN=8):
    dev = 'cuda'; torch.manual_seed(0); st = pickle.load(open(G.ST, 'rb')); cn, cm, ct, cp = (collections.Counter() for _ in range(4))
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split()); cp.update(p for _, p, _ in s['frames'])
    Vn, Vm, Vt, Vp = G.Vocab(cn, 6000), G.Vocab(cm, 4000), G.Vocab(ct, 3000), G.Vocab(cp, 6000); T = 5; import pandas as pd

    def rows(caps):
        """one row per modifier and per frame; equal nouns count as one candidate; ci = caption number"""
        ho, fr = [], []
        for ci, s in enumerate(caps):
            U = list(dict.fromkeys(s['nouns']))[:KN]; ix = {x: k for k, x in enumerate(U)}; N = [Vn(x) for x in U] + [-1] * (KN - len(U)); nouns = s['nouns']
            if len(U) < 2: continue
            for m in {(x, w) for x, ms in zip(nouns, s['mods']) for w in ms}:
                if m[0] in ix: ho.append([ci, Vm(m[1]), ix[m[0]], *N])
            for x, p, y in {(nouns[a], p, nouns[c]) for a, p, c in s['frames']}:
                if x in ix and y in ix and x != y: t = [Vt(w) for w in p.split()[:T]]; fr.append([ci, Vp(p), ix[x], ix[y], *(t + [len(Vt)] * (T - len(t))), *N])
        return torch.tensor(ho, device=dev), torch.tensor(fr, device=dev)
    test = [s for ss, c in zip(st['coco5k'], pickle.load(open(G.D + 'mscoco/processed/validation.pkl', 'rb'))['captions']) if len(ss) == len(c) for s in ss]
    R = dict(train=rows([s for ss in st['train'] for s in ss]), val=rows([s for ss in st['val'] for s in ss]), test=rows(test)); say({k: (len(a), len(b)) for k, (a, b) in R.items()}, 'test captions', len(test))
    m = Guess(len(Vn), len(Vm), len(Vt), len(Vp)).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05); B = 4096; EP = 8
    perm = lambda N: torch.stack([torch.randperm(KN, device=dev) for _ in range(1)])[0]                              # the order of the nouns is never an input; positions are permuted anyway

    def lh(r): N = r[:, 3:]; return F.cross_entropy(m.holder(r[:, 1], N.clamp(min=0)).masked_fill(N < 0, -1e9), r[:, 2], reduction='none')

    def lf(r, full=False):
        N = r[:, 4 + T:]; z = m.pair(r[:, 4:4 + T], r[:, 1], N.clamp(min=0)); off = (N < 0)[:, :, None] | (N < 0)[:, None] | torch.eye(KN, dtype=torch.bool, device=dev)[None]; lp = torch.log_softmax(z.masked_fill(off, -1e9).flatten(1), -1).view(-1, KN, KN); k = torch.arange(len(r), device=dev)
        a, b = lp[k, r[:, 2], r[:, 3]], lp[k, r[:, 3], r[:, 2]]
        return (-a, -torch.logaddexp(a, b), F.softplus(b - a), lp.flatten(1).max(1).values <= a + 1e-6, b < a) if full else -a

    def ev(k):
        m.eval(); o = {}
        with torch.no_grad():
            h, f = R[k]; o['holder'] = torch.cat([lh(x) for x in h.split(B)]); N = h[:, 3:]; o['holder_ok'] = torch.cat([(m.holder(x[:, 1], x[:, 3:].clamp(min=0)).masked_fill(x[:, 3:] < 0, -1e9).argmax(1) == x[:, 2]) for x in h.split(B)])
            z = [lf(x, True) for x in f.split(B)]; o.update(zip(('frame', 'pair', 'direction', 'frame_ok', 'direction_ok'), (torch.cat(x) for x in zip(*z))))
        m.train(); return o
    best, keep = 9e9, None; steps = len(R['train'][1]) // B; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * steps)
    for ep in range(EP):
        ih, jf = torch.randperm(len(R['train'][0]), device=dev), torch.randperm(len(R['train'][1]), device=dev)
        for i in range(steps):
            a = R['train'][0][ih[(i * B) % len(ih):(i * B) % len(ih) + B]]; b = R['train'][1][jf[i * B:(i + 1) * B]]; l = lh(a).mean() + lf(b).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        o = ev('val'); v = (o['holder'].mean() + o['frame'].mean()).item(); say(ep, 'val bits', {k: round(o[k].mean().item() / math.log(2), 3) for k in ('holder', 'frame', 'pair', 'direction')}, 'right', {k: round(o[k].float().mean().item(), 3) for k in ('holder_ok', 'frame_ok', 'direction_ok')})
        if v < best: best, keep = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(keep); o = ev('test'); h, f = R['test']; n = len(test); bits = {k: torch.zeros(n, device=dev).index_add_(0, (h if k == 'holder' else f)[:, 0], o[k]) / math.log(2) for k in ('holder', 'frame', 'pair', 'direction')}; wrong = torch.zeros(n, device=dev).index_add_(0, h[:, 0], (~o['holder_ok']).float()).index_add_(0, f[:, 0], (~o['frame_ok']).float()) > 0
    dirwrong = torch.zeros(n, device=dev).index_add_(0, h[:, 0], (~o['holder_ok']).float()).index_add_(0, f[:, 0], (~o['direction_ok']).float()) > 0
    print('TEST per question: bits', {k: round(o[k].mean().item() / math.log(2), 3) for k in ('holder', 'frame', 'pair', 'direction')}, 'right', {k: round(o[k].float().mean().item(), 3) for k in ('holder_ok', 'frame_ok', 'direction_ok')})
    print('TEST per caption: bits', {k: round(v.mean().item(), 3) for k, v in bits.items()}, '| captions whose arrangement is NOT the words\' default: everything %.3f, holder + direction only %.3f' % (wrong.float().mean().item(), dirwrong.float().mean().item()))
    lists = lambda r, x: [(int(c), float(p)) for c, p in zip(r[:, 0].tolist(), (-x).exp().tolist())]
    torch.save(dict(holder=lists(h, o['holder']), direction=lists(f, o['direction']), pair=lists(f, o['pair']), n=n, wrong=wrong.cpu(), dirwrong=dirwrong.cpu()), OUT + 'guess.pt'); say('GUESS DONE')


if __name__ == '__main__': dict(people=run_people, same=run_same, guess=run_guess)[sys.argv[1]]()
