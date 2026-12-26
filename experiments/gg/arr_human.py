"""Retrieval with the photo replaced by what four OTHER people wrote about it: near-perfect reading of the photo, no vision model.  Does the arrangement help once the words are used, at 5,000 photos and at 118,000?
words        sum over the query's words of log p(w | four captions) / p0(w), smoothed; smoothing chosen by likelihood on val photos
arrangement  for every two-way question of the query (arr_text.questions): log posterior of its answer given the answers of the four captions, over the word default (all training captions); prior strength chosen by likelihood on val photos
   -> out/gg/arr/human.json"""
import collections, json, math, os, pickle, random, sys, time, torch, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gg as G; from arr_text import questions, OUT
dev = 'cuda'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); random.seed(0); torch.manual_seed(0); torch.set_grad_enabled(False)
st = pickle.load(open(G.ST, 'rb')); cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = [G.Vocab(cn, 3000), G.Vocab(cm, 2000), G.Vocab(ct, 2000)]; toks = lambda s: ([V[0](w) for w in s['nouns']], [V[1](w) for ms in s['mods'] for w in ms], [V[2](t) for _, p, _ in s['frames'] for t in p.split()]); KINDS = ('holder', 'direction', 'starts from', 'ends at')
full = lambda caps: [ss for ss in caps if len(ss) >= 5]
test, val, train = full(st['coco5k']), full(st['val']), full(st['train']); test, val, train = ([ss[:5] for ss in x] for x in (test, val, train)); QT = [[questions(s) for s in ss] for ss in train]; key = {}; N = collections.defaultdict(lambda: [0, 0])
for ss in QT:
    for q in ss:
        for k, v in q.items(): N[k][0 if v else 1] += 1
say('photos', len(test), len(val), len(train), 'questions seen in training text', len(N)); default = lambda k, v: ((N[k][0 if v else 1] if k in N else 0) + .5) / ((sum(N[k]) if k in N else 0) + 1.)


class Photos:
    """reference captions of a set of photos: word counts per part of speech and answers to questions.  Queries are captions of the first nq photos; their own photo uses the other four captions, every other photo four random ones."""
    def __init__(s, caps, Q):
        s.n = len(caps); drop = [random.randrange(5) for _ in caps]; s.cnt = [torch.zeros(s.n, len(v), device=dev) for v in V]; rows = [[[], []] for _ in V]; ans = collections.defaultdict(lambda: [0, 0])
        for i, ss in enumerate(caps):
            for j, c in enumerate(ss):
                if j == drop[i]: continue
                for h, t in enumerate(toks(c)): rows[h][0] += [i] * len(t); rows[h][1] += t
                for k, v in Q[i][j].items(): ans[k, i][0 if v else 1] += 1
        for h, (a, b) in enumerate(rows): s.cnt[h].index_put_((torch.tensor(a, device=dev), torch.tensor(b, device=dev)), torch.ones(len(a), device=dev), accumulate=True)
        s.ans = pd.DataFrame([(k, i, a, b) for (k, i), (a, b) in ans.items()], columns=['k', 'photo', 'yes', 'no'])


def queries(caps, Q, per=5):
    """tokens, own reference counts and question rows of the query captions"""
    out = []; qr = []; own = []
    for i, ss in enumerate(caps):
        for j in range(per):
            c = len(out); out.append((i, toks(ss[j]))); ref = [collections.Counter() for _ in V]
            for l in range(5):
                if l != j: [r.update(t) for r, t in zip(ref, toks(ss[l]))]
            own.append(ref)
            for k, v in Q[i][j].items():
                a = [Q[i][l].get(k) for l in range(5) if l != j]; qr.append((c, k, v, default(k, v), sum(x is True for x in a), sum(x is False for x in a)))
    return out, own, pd.DataFrame(qr, columns=['cap', 'k', 'v', 'q', 'ownyes', 'ownno'])


lp0 = [v.logp0.to(dev) for v in V]
def own_words(qs, own, lam):
    o = torch.zeros(len(qs), 3)
    for c, ((_, t), ref) in enumerate(zip(qs, own)):
        for h in range(3): L = max(sum(ref[h].values()), 1); o[c, h] = sum(math.log((1 - lam[h]) * ref[h][w] / L / math.exp(p) + lam[h]) for w in t[h] for p in [V[h].logp0[w].item()])
    return o
def llr(df, yes, no, kp): same, opp = df[yes].where(df.v, df[no]), df[no].where(df.v, df[yes]); a = df.k.str[0].map(kp); return ((same + a * df.q) / ((same + opp + a) * df.q)).apply(math.log)


Qv = [[questions(s) for s in ss] for ss in val]; qs, own, qr = queries(val[:2500], Qv, 1); lam = []
for h in range(3): g = [(own_words(qs, own, [l] * 3)[:, h].mean().item(), l) for l in (.02, .05, .1, .15, .2, .3, .4, .5, .6, .7)]; lam.append(max(g)[1])
kp = {}
for kind in KINDS: d = qr[qr.k.str[0] == kind]; g = [(llr(d, 'ownyes', 'ownno', {k: a for k in KINDS}).sum(), a) for a in (.1, .2, .5, 1, 2, 5, 10, 30, 100)]; kp[kind] = max(g)[1]; say(kind, 'questions per caption %.2f, answered by another caption %.3f, default right %.3f, bits per caption %.4f' % (len(d) / len(qs), ((d.ownyes + d.ownno) > 0).mean(), (d.q > .5).mean(), max(g)[0] / len(qs) / math.log(2)), 'prior', max(g)[1])
say('smoothing', lam); Qt = [[questions(s) for s in ss] for ss in test]; R = {}


def recall(a): return [(a < k).float().mean().item() * 100 for k in (1, 5, 10)]
def run(name, extra, per, both):
    ph = Photos(test + train[:extra], Qt + QT[:extra]); qs, own, qr = queries(test, Qt, per); ci = torch.tensor([i for i, _ in qs], device=dev); ix = torch.arange(len(qs), device=dev); S = torch.zeros(ph.n, len(qs), device=dev); say(name, 'photos', ph.n, 'queries', len(qs))
    for h in range(3):
        tab = torch.log((1 - lam[h]) * ph.cnt[h] / ph.cnt[h].sum(1, keepdim=True).clamp(min=1) / lp0[h].exp()[None] + lam[h]); m = max(len(t[h]) for _, t in qs); T = torch.tensor([t[h] + [-1] * (m - len(t[h])) for _, t in qs], device=dev)
        for j in range(m): S += tab[:, T[:, j].clamp(min=0)] * (T[:, j] >= 0)
        del tab
    S[ci, ix] = own_words(qs, own, lam).sum(1).to(dev); out = {}
    for lab, kinds in (('words', ()), ('+ holder and direction', KINDS[:2]), ('+ all arrangement', KINDS)):
        A = S.clone(); hit = 0
        if kinds:
            q = qr[qr.k.str[0].isin(kinds)]; j = q.merge(ph.ans, on='k'); j = j[j.photo.values != ci.cpu().numpy()[j.cap.values]]; A.index_put_((torch.tensor(j.photo.values, device=dev), torch.tensor(j.cap.values, device=dev)), torch.tensor(llr(j, 'yes', 'no', kp).values, device=dev, dtype=torch.float), accumulate=True)
            o = torch.zeros(len(qs), device=dev).index_add_(0, torch.tensor(q.cap.values, device=dev), torch.tensor(llr(q, 'ownyes', 'ownno', kp).values, device=dev, dtype=torch.float)); A[ci, ix] += o; hit = o.mean().item() / math.log(2); del j
        w = A[ci, ix]; t2i = (A > w).sum(0) + .5 * ((A == w).sum(0) - 1); out[lab] = dict(t2i=recall(t2i), bits=hit)
        if both: P = A - (torch.logsumexp(A, 0) - math.log(len(A)))[None]; b = torch.full((ph.n,), -1e9, device=dev).scatter_reduce_(0, ci, P[ci, ix], 'amax'); has = b > -1e8; out[lab]['i2t'] = recall((P > b[:, None]).sum(1)[has].float()); del P
        say(f'  {name:16s} {lab:24s}', {k: ([round(x, 1) for x in v] if isinstance(v, list) else round(v, 4)) for k, v in out[lab].items()}, 'sum %.1f' % sum(sum(v) for v in out[lab].values() if isinstance(v, list))); del A
    R[name] = out; del S; torch.cuda.empty_cache()


run('5,000 photos', 0, 5, True); run('25,000 photos', 20000, 1, False); run('118,000 photos', len(train), 1, False); json.dump(dict(R, lam=lam, prior=kp), open(OUT + 'human.json', 'w'), indent=1); print('HUMAN DONE')
