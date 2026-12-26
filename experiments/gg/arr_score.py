"""What does each part of a caption add to COCO5k retrieval, what is one bit worth, and what would a PERFECT reader of the arrangement add?  Existing C256 models, failed-read weight .1.
  arr_score.py <seed>   -> out/gg/arr/score_s<seed>.json      needs out/gg/arr/guess.pt and people.json (arr_text.py)"""
import json, math, os, sys, time, torch
seed = int(sys.argv[1]); sys.argv = ['dials.py', 'none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dials as X
Bo, G, dev = X.Bo, X.G, X.dev; OUT = 'out/gg/arr/'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); FAM, TAU = 'c256', .1; torch.set_grad_enabled(False)
data = X.Data([FAM]); rd = data.reader(FAM, seed).set(tau=TAU); ci = data.sets['test'][4]; own = torch.arange(len(ci), device=dev); say('loaded', len(ci), 'captions')


def tables(S, rows, whole=False):
    """the model read as a word list: every word drawn from its own site -> log p(word | photo) for nouns, modifiers, predicate tokens; whole=True: only the whole-photo site"""
    out = [[], [], []]
    for r in rows.split(100):
        s = rd.m.image_state(S, r, dev); lp = s['logpi'].masked_fill(~s['valid'], X.NEG); phi = s['phi']
        if whole: lp, phi = torch.log_softmax(lp[:, :2], 1), phi[:, :2]
        for i, h in enumerate('nm'): T = rd.read(h, (phi @ rd.E[h].t()).pow(2)); T[:, 0] = rd.lp0[h]; out[i].append(torch.logsumexp(lp[..., None] + T, 1))
        # predicate tokens are read on a pair of sites; the read is linear in the two sites, so no pair-by-word table is needed
        b = (phi @ rd.E['t'].t()).pow(2); aw = (rd.lw0['t'] - rd.logL['t']).exp(); lam, d = rd.lam, rd.m.d; one = (aw * (lam + (1 - lam) * d * b)).sum(-1); z = .5 * (one[:, :, None] + one[:, None]); f = TAU * (1 - z).clamp(min=0)
        w = lp.exp()[:, :, None] * lp.exp()[:, None] / (z + f); u = .5 * (w.sum(2) + w.sum(1)); out[2].append((aw * (lam * u.sum(1, keepdim=True) + (1 - lam) * d * torch.bmm(u[:, None], b)[:, 0]) + (w * f).sum((1, 2))[:, None] * rd.lp0['t'].exp()).log())
    return [torch.cat(x) for x in out]


n, md, _, tok, _ = data.enc['test']; C = [c.to(dev) for c in (n, md.flatten(1), tok.flatten(1))]; words = lambda T, h: sum(T[h][:, C[h][:, j].clamp(min=0)] * (C[h][:, j] >= 0) for j in range(C[h].shape[1]))
where, rows = data.sets['test'][:2]; S, Sb = data.S['test'][FAM], data.S['bank'][FAM]; R = {}; ev = lambda P: X.recalls(X.ranks(P, P, ci)); pmi = lambda L, b: L - Bo.lme(b)[None]
def note(name, P, bits=True):
    r = ev(P); R[name] = dict(rsum=sum(r), recalls=r, t2i=sum(r[:3]), i2t=sum(r[3:]), **(dict(bits=P[ci, own].mean().item() / math.log(2)) if bits else {})); say(f'{name:44s} rsum {sum(r):.1f}  photo for caption {sum(r[:3]):.1f}  caption for photo {sum(r[3:]):.1f}' + (f'  bits {R[name]["bits"]:.2f}' if bits else ''))
T, Tb = tables(S, rows), tables(Sb, torch.arange(1000)); L, b = [words(T, h) for h in range(3)], [words(Tb, h) for h in range(3)]
note('nouns', pmi(L[0], b[0])); note('nouns + attributes', pmi(L[0] + L[1], b[0] + b[1])); W = pmi(sum(L), sum(b)); note('nouns + attributes + relation words', W); note('attributes + relation words, no nouns', pmi(L[1] + L[2], b[1] + b[2]))
P = data.scores(rd, FAM, 'test')[1]; note('full model (+ arrangement)', P)
T1, T1b = tables(S, rows, True), tables(Sb, torch.arange(1000), True); note('words read on the whole photo only', pmi(sum(words(T1, h) for h in range(3)), sum(words(T1b, h) for h in range(3)))); del T1, T1b, L, b
# one bit = half the gallery (independent of how the scores are calibrated)
g = torch.Generator(device=dev).manual_seed(0)
for k in range(1, 5):
    q = []
    for _ in range(6): keep = torch.randperm(5000, generator=g, device=dev)[:5000 >> k].sort().values; new = torch.full((5000,), -1, device=dev); new[keep] = torch.arange(len(keep), device=dev); c = new[ci]; A = W[keep][:, c >= 0]; q.append(X.rsum(X.ranks(A, A, c[c >= 0])))
    R[f'gallery {5000 >> k}'] = dict(rsum=sum(q) / len(q)); say(f'gallery of {5000 >> k} photos: rsum {sum(q) / len(q):.1f}')
# perfect reader of the arrangement on top of the words: the right photo shows the caption's arrangement; any other photo shows it as often as the words suggest (probability p), otherwise it is ruled out
Q = torch.load(OUT + 'guess.pt', weights_only=False); ppl = json.load(open(OUT + 'people.json')); assert Q['n'] == len(ci); sh = {k: max(0., v['kappa']) for k, v in ppl.items()}; share = dict(holder=sh['holder'], direction=sh['direction'], pair=max(sh['starts from'], sh['ends at'])); lists = {k: (torch.tensor([c for c, _ in Q[k]], device=dev), torch.tensor([p for _, p in Q[k]], device=dev).clamp(min=1e-4).log()) for k in share}
def perfect(name, kinds, frac, draws=3):
    q, h = [], 0.
    for _ in range(draws):
        lp = torch.zeros(len(ci), device=dev)
        for k in kinds: c, l = lists[k]; on = torch.rand(len(c), generator=g, device=dev) < (frac if isinstance(frac, float) else frac[k]); lp.index_add_(0, c[on], l[on])
        A = W + torch.where(torch.rand(W.shape, generator=g, device=dev) < lp.exp()[None], -lp[None], torch.full_like(lp, -60.)[None]); A[ci, own] = W[ci, own] - lp; r = ev(A); q.append(torch.tensor([sum(r), sum(r[:3]), sum(r[3:])])); h += -lp.mean().item() / math.log(2) / draws; del A
    m = torch.stack(q).mean(0).tolist(); R[name] = dict(rsum=m[0], t2i=m[1], i2t=m[2], bits_added=h, gain=m[0] - R['nouns + attributes + relation words']['rsum']); say(f'{name:78s} rsum {m[0]:.1f}  gain {R[name]["gain"]:+.1f}  ({m[1]:.1f} / {m[2]:.1f})  bits {h:.3f}')
print('share of open questions the photo settles, from people:', share); two, three = ('holder', 'direction'), ('holder', 'direction', 'pair')
for k in three: perfect(f'perfect, all visible: {k}', (k,), 1.)
perfect('perfect, all visible: holder + direction', two, 1.); perfect('perfect, all visible: everything', three, 1.); perfect('perfect, visible as often as people agree: holder + direction', two, share); perfect('perfect, visible as often as people agree: everything', three, share)
json.dump(R, open(f'{OUT}score_s{seed}.json', 'w'), indent=1); say('SCORE DONE')
