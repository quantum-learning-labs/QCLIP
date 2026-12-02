"""Step 8A checks of LiteralReadout (CPU, float64):
[1] log Z with noun modifiers == brute-force enumeration (pmi form, modifiers as unary factors);
[2] cavity scores == substitution: for every caption word, log P(w | rest, I) from the downward pass equals the softmax over the
    vocabulary of b_k + log Z(caption with the word replaced by k, I), recomputed from scratch (nouns, modifiers, relations), for
    every caption x image (all-pairs mode) and for the paired diagonal (training mode);
[3] PMI matrix == sum over words of (log P - log softmax(b));
[4] gradients of the literal loss reach U, V, q, q_none, nu, b_n / b_r / b_a and the word leaves;
[5] adjectives=False, literal off: score_matrix unchanged vs StructReadout (same parameters).
  PYTHONPATH=. python tools/tn/s8_check.py"""
import itertools, math, random, torch, torch.nn as nn
from modules.models.fusion.struct_readout import StructReadout, LiteralReadout
from modules.models.fusion.caption_graph import REGISTRY, MODS
torch.manual_seed(1); random.seed(1); torch.set_default_dtype(torch.float64)
WD, D, NP, VOC = 6, 4, 5, ['w%d' % i for i in range(14)]
class Text:
    def __init__(self):
        self.bank = nn.Parameter(torch.randn(len(VOC), WD)); self.sym_loc = {'w:' + w: (0, i) for i, w in enumerate(VOC)}
        self._word_bank, self.word_scale, self.extra, self._active = 0, 0.3, {'word_base': torch.randn(WD) * 0.1}, []
    def _bank(self, b): return self.bank
class Image:
    def __init__(self, nobj, rels):
        self.obj_start = [0]
        for n in nobj: self.obj_start.append(self.obj_start[-1] + n)
        self.rel, self.X = rels, torch.randn(self.obj_start[-1], D)
    def _data(self, kind, rows): return self.X[rows]
ok = True
st = LiteralReadout(WD, D, NP, rel_dim=3, relations=True, gamma=0.7, form='pmi', adjectives=True, k_noun=10, k_rel=9, k_mod=8, nce=False)
with torch.no_grad():
    for p in (st.q, st.V.weight, st.U.weight, st.q_none): p.normal_(0, 1)
    st.nu.fill_(0.3)
    for b in st.b.values(): b.normal_(0, 1)
st.__dict__['text'] = Text()
nobj = [random.randint(1, 4) for _ in range(4)]
rels = [[(random.randrange(n), random.randrange(n), random.randrange(NP)) for _ in range(random.randint(0, 5))] for n in nobj]
img = Image(nobj, rels); st.__dict__['image'] = img
st.set_prior(img.obj_start, rels, range(len(nobj)))
st._set_vocab({'n': VOC[:8], 'r': VOC[3:12], 'a': VOC[2:9]})   # some caption words fall outside: skipped
caps, keys = [], []
for c in range(5):
    n = random.randint(1, 3); nouns = [(k, random.choice(VOC)) for k in range(n)]
    tr = [(k - 1, random.choice(VOC), k) if random.random() < 0.5 else (k, random.choice(VOC), k - 1) for k in range(1, n) if random.random() < 0.9]
    mods = [(random.randrange(n), random.choice(VOC)) for _ in range(random.randint(0, 2))]
    caps.append((nouns, tr, mods)); s = [{'name': 'c%d' % c}]; keys.append(s); REGISTRY[id(s)] = (nouns, tr); MODS[id(s)] = mods
rows = list(range(len(nobj))); X = torch.tensor([[float(r)] for r in rows]); C = [('e', k) for k in keys]
tm = st.text; wv = lambda w: tm.bank[tm.sym_loc['w:' + w][1]] + tm.extra['word_base']

def brute_logZ(nouns, tr, mods, r):
    objs = list(range(img.obj_start[r], img.obj_start[r + 1])); m = len(objs); edges = [e for e in img.rel[r] if e[0] != e[1]]
    Q = st.q_eff().detach(); terms = []
    for a in itertools.product(range(m + 1), repeat=len(nouns)):
        lp = 0.0
        for n_, (_, w) in enumerate(nouns):
            lp += float(st.nu) if a[n_] == 0 else float(st.U(wv(w)) @ img.X[objs[a[n_] - 1]]) / math.sqrt(D)
        for n_, w in mods:
            if a[n_] > 0: lp += float(st.U(wv(w)) @ img.X[objs[a[n_] - 1]]) / math.sqrt(D)
        for s_, rw, o_ in tr:
            if a[s_] == 0 or a[o_] == 0: continue
            sc = (st.V(wv(rw)).detach() @ Q.T).clamp(-20, 20); lpsi = sc - torch.logsumexp(sc + st.log_prior, 0)
            lab = [p + 1 for es, eo, p in edges if es + 1 == a[s_] and eo + 1 == a[o_]] or [0]
            lp += math.log(float(sum(lpsi[l].exp() for l in lab)) / len(lab))
        terms.append(lp - len(nouns) * math.log(m + 1))
    return float(torch.logsumexp(torch.tensor(terms), 0))
with torch.no_grad():
    S = st.score_matrix(C, X)
    B = torch.tensor([[brute_logZ(*caps[c], r) / max(1, len(caps[c][0])) for r in rows] for c in range(len(caps))])
e = float((S - B).abs().max()); print(f'[1] logZ with modifiers vs brute: {e:.1e}'); ok &= e < 1e-8

def mp_logZ(nouns, tr, mods):   # message-passing logZ of a substituted caption against every image
    s = [{'name': 'sub'}]; REGISTRY[id(s)] = (nouns, tr); MODS[id(s)] = mods
    out = st.score_matrix([('e', s)], X)[0] * max(1, len(nouns)); del REGISTRY[id(s)], MODS[id(s)]
    return out
with torch.no_grad():
    _, d = st._contract(C, X, cav=True)
    groups = st._terms(d)                                       # all pairs
    pairs = st._terms(d, cols=torch.arange(len(caps)) % len(rows))   # caption c paired with image c mod 4
    sums = {}; psums = {}
    for (lp, lpr, ci, cls), (pl, _, pci, cls2) in zip(groups, pairs):
        assert cls == cls2
        sums[cls] = torch.zeros(len(caps), len(rows)).index_add(0, ci, lp); psums[cls] = torch.zeros(len(caps)).index_add(0, pci, pl)
    ref = {k: torch.zeros(len(caps), len(rows)) for k in 'nar'}
    for c, (nouns, tr, mods) in enumerate(caps):
        for cls, items in (('n', [(i, w) for i, (_, w) in enumerate(nouns)]), ('a', list(enumerate(w for _, w in mods))), ('r', [(i, rw) for i, (_, rw, _) in enumerate(tr)])):
            vid = st._vidx[cls]
            for pos, w in items:
                if w not in vid: continue
                Ls = []
                for k in st.vocab[cls]:
                    if cls == 'n': nn_ = list(nouns); nn_[pos] = (nn_[pos][0], k); Ls.append(mp_logZ(nn_, tr, mods))
                    elif cls == 'a': mm = list(mods); mm[pos] = (mm[pos][0], k); Ls.append(mp_logZ(nouns, tr, mm))
                    else: tt = list(tr); tt[pos] = (tt[pos][0], k, tt[pos][2]); Ls.append(mp_logZ(nouns, tt, mods))
                L = torch.stack(Ls, 1) + st.b[cls][:len(st.vocab[cls])]   # [Bi, K]
                ref[cls][c] += L[:, vid[w]] - torch.logsumexp(L, 1)
    for cls in 'nar':
        if cls not in sums: print(f'[2] {cls}: no terms'); continue
        e = float((sums[cls] - ref[cls]).abs().max())
        ep = float((psums[cls] - ref[cls][torch.arange(len(caps)), torch.arange(len(caps)) % len(rows)]).abs().max())
        print(f'[2] {cls}: cavity vs substitution, all pairs {e:.1e}, paired {ep:.1e}'); ok &= e < 1e-8 and ep < 1e-8
    pm = st.pmi_matrix(C, X); ref_pm = torch.zeros(len(caps), len(rows))
    for lp, lpr, ci, _ in groups: ref_pm.index_add_(0, ci, lp - lpr.unsqueeze(1))
    e = float((pm - ref_pm).abs().max()); print(f'[3] PMI matrix: {e:.1e}'); ok &= e < 1e-10
st.zero_grad(); tm._active.clear()
loss, n = st.literal_loss(C[:len(rows)], X); loss.backward()
g = {k: float(p.grad.norm()) if p.grad is not None else 0.0 for k, p in st.named_parameters() if k not in ('log_eps', 'gamma')}
leaf = sum(float(l.grad.norm()) for _, _, l in tm._active if l.grad is not None)
print('[4] terms', n, 'grads', {k: f'{v:.1e}' for k, v in g.items()}, f'word leaves {leaf:.1e}'); ok &= all(v > 0 for v in g.values()) and leaf > 0
st2 = StructReadout(WD, D, NP, rel_dim=3, relations=True, gamma=0.7, form='pmi'); st2.load_state_dict({k: v for k, v in st.state_dict().items() if not k.startswith('b.') and k != '_extra_state'})
st2.__dict__['text'] = tm; st2.__dict__['image'] = img; st2.log_prior.copy_(st.log_prior); st.adjectives = False
with torch.no_grad(): e = float((st2.score_matrix(C, X) - st.score_matrix(C, X)).abs().max())
print(f'[5] adjectives off == StructReadout: {e:.1e}'); ok &= e == 0
print('ALL OK' if ok else 'CHECK FAILED')
