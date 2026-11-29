"""Step 7D checks of StructReadout (CPU): message-passing log Z == brute-force enumeration over assignments (nouns -> objects or
empty) on random forest captions x random image graphs (directed edges, padding); relations=False == alignment-only brute force;
gamma = 0 -> zero logits; gradients reach U, V, q, eps, nu, gamma and the word leaves.
  PYTHONPATH=. python tools/tn/s7d_check.py"""
import itertools, math, random, torch, torch.nn as nn
from modules.models.fusion.struct_readout import StructReadout
from modules.models.fusion.caption_graph import REGISTRY
torch.manual_seed(0); random.seed(0)
WD, D, NP, VOC = 6, 4, 5, ['w%d' % i for i in range(12)]
class Text:   # minimal TNModel stand-in: one word bank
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
def brute(st, caps, img, rows):
    tm = st.text; out = torch.zeros(len(caps), len(rows), dtype=torch.float64)
    for c, (nouns, tr) in enumerate(caps):
        wv = lambda w: (tm.bank[tm.sym_loc['w:' + w][1]] + tm.extra['word_base'])
        for i, r in enumerate(rows):
            objs = list(range(img.obj_start[r], img.obj_start[r + 1])); m = len(objs)
            edges = img.rel[r]; terms = []
            for a in itertools.product(range(m + 1), repeat=len(nouns)):   # 0 = empty, k = object k-1
                lp = 0.0
                for n_, (_, w) in enumerate(nouns):
                    lp += float(st.nu) if a[n_] == 0 else float(st.U(wv(w)) @ img.X[objs[a[n_] - 1]]) / math.sqrt(D)
                for s_, rw, o_ in tr:
                    if st.relations:
                        psi = 1 + sum(math.exp(max(-20, min(20, float(st.V(wv(rw)) @ st.q[p])))) - 1
                                      for es, eo, p in edges if a[s_] == es + 1 and a[o_] == eo + 1)
                        lp += math.log(max(psi, 1e-30))
                terms.append(lp - len(nouns) * math.log(m + 1))   # uniform expectation
            out[c, i] = (torch.logsumexp(torch.tensor(terms, dtype=torch.float64), 0)) / max(1, len(nouns))
    return out
ok = True
for relations in (True, False):
    st = StructReadout(WD, D, NP, rel_dim=3, relations=relations, gamma=0.7)
    with torch.no_grad():
        st.q.normal_(0, 1); st.V.weight.normal_(0, 1); st.U.weight.normal_(0, 1); st.log_eps.fill_(-1.0); st.nu.fill_(0.3)
    st.__dict__['text'] = Text()
    nobj = [random.randint(1, 4) for _ in range(5)]
    rels = [[(random.randrange(n), random.randrange(n), random.randrange(NP)) for _ in range(random.randint(0, 4))] for n in nobj]
    rels = [[e for e in r if e[0] != e[1]] for r in rels]
    img = Image(nobj, rels); st.__dict__['image'] = img
    caps, keys = [], []
    for c in range(6):
        n = random.randint(1, 3); nouns = [(k, random.choice(VOC)) for k in range(n)]
        tr = [(k - 1, random.choice(VOC), k) if random.random() < 0.5 else (k, random.choice(VOC), k - 1) for k in range(1, n) if random.random() < 0.8]
        caps.append((nouns, tr)); s = [{'name': 'x%d' % c}]; keys.append(s); REGISTRY[id(s)] = (nouns, tr)
    rows = list(range(len(nobj)))
    S = st.score_matrix([('e', k) for k in keys], torch.tensor([[float(r)] for r in rows]))
    B = brute(st, caps, img, rows)
    err = float((S.double() - B).abs().max()); print(f'[1] relations={relations}: max |logZ_mp - logZ_brute| = {err:.2e}'); ok &= err < 1e-4
    if relations:
        st.zero_grad(); (st.logits([('e', k) for k in keys], torch.tensor([[float(r)] for r in rows])) * torch.randn(6, 5)).sum().backward()
        g = {n: float(p.grad.norm()) if p.grad is not None else 0.0 for n, p in st.named_parameters() if n != 'log_eps'}
        leaf = sum(float(l.grad.norm()) for _, _, l in st.text._active if l.grad is not None)
        print('[3] grads', {k: f'{v:.1e}' for k, v in g.items()}, f'word leaves {leaf:.1e}'); ok &= all(v > 0 for v in g.values()) and leaf > 0
        with torch.no_grad(): st.gamma.zero_()
        z = st.logits([('e', k) for k in keys], torch.tensor([[float(r)] for r in rows])); print('[2] gamma 0 -> logits all zero:', bool((z == 0).all())); ok &= bool((z == 0).all())
print('ALL OK' if ok else 'CHECK FAILED')
