# Synthetic test of the two risks of grounded structured generation (direction identifiability, image collapse / blind prior).
# World: E entity types, V verbs. Half the verbs carry world-knowledge role potentials theta_v (agent chosen by BTL on theta);
# the other half are neutral (theta = 0): the agent is random and ONLY a visual role cue in the image tells who acts.
# An image has 2 sites (random order): x_r = P[e_r] + Q[v] + c * (+u if agent else -u) + noise; trainable linear encoder g = W x.
# Caption = (agent noun, verb, patient noun). Held-out test combos (verb, unordered pair) never seen in training, in any order.
# Models (all trained by maximum likelihood of the caption unless 'nce'):
#   gverb : naming p(n|site) + verb softmax q(v | subj state, obj state) (role-potential form)   [grammar-conditioned, no role layer]
#   grole : naming + verb p(v|image) + ROLE LAYER pi(r1->subj, r2->obj | v, image) normalised over ordered site pairs (role potentials)
#   grole_bil : as grole but role logits bilinear g_r1^T B_v g_r2 (curl-only form)
#   ctx   : gverb + context word terms (verb also predicted from the ordered noun WORDS)                 [8A-style cavity with context]
#   nce   : gverb score, trained with in-batch InfoNCE (both directions)
# Eval: swap accuracy (true vs swapped caption, log p(c|i) or score) on held-out combos, split by verb kind, with the image role cue
# present (c) or removed (c=0 at test: what is left is world knowledge / language prior).
import torch, torch.nn.functional as F, json, sys, itertools
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
import os
E, V, NPAIR, IMGS = 50, 24, 40, 12
d, k = int(os.environ.get('ROLE_D', 48)), int(os.environ.get('ROLE_K', 32))
def world(seed):
    g = torch.Generator().manual_seed(seed)
    import os; rho = float(os.environ.get('ROLE_RHO', '0'))
    th = (rho * torch.randn(1, E, generator=g) + (1 - rho ** 2) ** .5 * torch.randn(V, E, generator=g)) * 1.5; th[V // 2:] = 0   # verbs V/2.. neutral; rho: shared proto-agent potential
    P = torch.randn(E, d, generator=g); Q = torch.randn(V, d, generator=g) * .7; u = F.normalize(torch.randn(d, generator=g), dim=0) * 2
    combos = []
    for v in range(V):
        pairs = set()
        while len(pairs) < NPAIR:
            a, b = torch.randint(E, (2,), generator=g).tolist()
            if a != b: pairs.add((min(a, b), max(a, b)))
        combos += [(v, a, b) for a, b in sorted(pairs)]
    perm = torch.randperm(len(combos), generator=g); ntr = int(.7 * len(combos))
    return th, P, Q, u, [combos[i] for i in perm[:ntr]], [combos[i] for i in perm[ntr:]], g
def images(combos, th, P, Q, u, g, c, reps):
    rows = []
    for (v, a, b) in combos:
        for _ in range(reps):
            pa = torch.sigmoid(3 * (th[v, a] - th[v, b])).item()
            ag, pt = (a, b) if torch.rand(1, generator=g).item() < pa else (b, a)
            rows.append((ag, v, pt))
    R = torch.tensor(rows); n = len(R)
    flip = torch.rand(n, generator=g) < .5                                            # site order random
    e0 = torch.where(flip, R[:, 2], R[:, 0]); e1 = torch.where(flip, R[:, 0], R[:, 2]); s0 = torch.where(flip, -1., 1.)
    X = torch.stack([P[e0] + Q[R[:, 1]] + c * s0[:, None] * u, P[e1] + Q[R[:, 1]] - c * s0[:, None] * u], 1)
    X = X + .5 * torch.randn(X.shape, generator=g)
    return X, R
class M(torch.nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind = kind
        s.W = torch.nn.Linear(d, k); s.N = torch.nn.Linear(k, E); s.Vh = torch.nn.Linear(k, V)
        s.As = torch.nn.Parameter(torch.randn(V, k) * .1); s.Ao = torch.nn.Parameter(torch.randn(V, k) * .1)
        s.Hs = torch.nn.Parameter(torch.randn(k) * .1); s.Ho = torch.nn.Parameter(torch.randn(k) * .1)
        s.B = torch.nn.Parameter(torch.randn(V, k, k) * .1 / k ** .5); s.bv = torch.nn.Parameter(torch.zeros(V))
        s.Es = torch.nn.Parameter(torch.randn(E, V) * .1); s.Eo = torch.nn.Parameter(torch.randn(E, V) * .1)
    def logp(s, X, cap):                                       # X [n,2,d] images, cap [n,3] (s, v, o) -> log p(c|i) [n]
        G = s.W(X); ln = F.log_softmax(s.N(G), -1)            # [n,2,E]
        sv, v, ov = cap[:, 0], cap[:, 1], cap[:, 2]; ar = torch.arange(len(cap), device=X.device)
        nm = torch.stack([ln[ar, 0, sv] + ln[ar, 1, ov], ln[ar, 1, sv] + ln[ar, 0, ov]], 1)   # assignment (subj site, obj site) = (0,1) / (1,0)
        if s.kind in ('gverb', 'ctx', 'nce'):
            def vt(gs, go):                                    # verb softmax from ordered grounded states
                lg = gs @ s.As.T + go @ s.Ao.T + s.bv
                if s.kind == 'ctx': lg = lg + s.Es[sv] + s.Eo[ov]
                return F.log_softmax(lg, -1)[ar, v]
            t = torch.stack([vt(G[:, 0], G[:, 1]), vt(G[:, 1], G[:, 0])], 1)
        else:
            lv = F.log_softmax(s.Vh(G.mean(1)), -1)[ar, v]      # verb from the image
            if s.kind in ('grole', 'grole_h'):
                As, Ao = (s.As[v] + s.Hs, s.Ao[v] + s.Ho) if s.kind == 'grole_h' else (s.As[v], s.Ao[v])
                r01 = (G[:, 0] * As).sum(-1) + (G[:, 1] * Ao).sum(-1); r10 = (G[:, 1] * As).sum(-1) + (G[:, 0] * Ao).sum(-1)
            else:
                r01 = torch.einsum('na,nab,nb->n', G[:, 0], s.B[v], G[:, 1]); r10 = torch.einsum('na,nab,nb->n', G[:, 1], s.B[v], G[:, 0])
            t = lv[:, None] + F.log_softmax(torch.stack([r01, r10], 1), -1)   # role layer normalised over ordered site pairs
        return torch.logsumexp(nm + t, 1)
def run(seed, kind, c):
    torch.manual_seed(seed)
    th, P, Q, u, tr, te, g = world(seed)
    Xtr, Rtr = images(tr, th, P, Q, u, g, c, IMGS); Xte, Rte = images(te, th, P, Q, u, g, c, 4)
    Xte0, _ = images(te, th, P, Q, u, torch.Generator().manual_seed(seed + 99), 0.0, 4)   # same combos, role cue removed
    _, Rte0 = images(te, th, P, Q, u, torch.Generator().manual_seed(seed + 99), 0.0, 4)
    Xtr, Rtr, Xte, Rte, Xte0, Rte0 = [t.to(dev) for t in (Xtr, Rtr, Xte, Rte, Xte0, Rte0)]
    m = M(kind).to(dev); opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for step in range(3000):
        idx = torch.randint(len(Xtr), (128,), device=dev); X, R = Xtr[idx], Rtr[idx]
        if kind == 'nce':
            S = torch.stack([m.logp(X, R[j].expand(len(R), 3)) for j in range(len(R))], 1)   # S[i, j] = score(caption j | image i)
            lab = torch.arange(len(R), device=dev); loss = (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2
        else:
            loss = -m.logp(X, R).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    out = {}
    with torch.no_grad():
        pass
        for tag, X, R in (('cue', Xte, Rte), ('nocue', Xte0, Rte0)):
            sw = R[:, [2, 1, 0]]; d_ = m.logp(X, R) - m.logp(X, sw); acc = ((d_ > 0).float() + .5 * (d_ == 0).float())
            neutral = R[:, 1] >= V // 2
            out[f'{tag}_world'] = acc[~neutral].mean().item(); out[f'{tag}_neutral'] = acc[neutral].mean().item()
        sv = torch.linalg.svdvals(m.W.weight.detach().cpu()); out['enc_erank'] = (sv.sum() ** 2 / (sv ** 2).sum()).item()
        # oracle: BTL world-knowledge accuracy on test combos (what a perfect world-knowledge model gets on the world verbs)
        R = Rte.cpu(); w = ~(R[:, 1] >= V // 2); pa = torch.sigmoid(3 * (th[R[:, 1], R[:, 0]] - th[R[:, 1], R[:, 2]]))
        out['oracle_world_prior'] = (pa[w] > .5).float().mean().item()
    return out
if __name__ == '__main__':
    res = {}
    kinds = sys.argv[2].split(',') if len(sys.argv) > 2 else ['gverb', 'grole', 'grole_bil', 'ctx', 'nce']
    cs = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1.0]
    for kind, c, seed in itertools.product(kinds, cs, [0, 1, 2]):
        r = run(seed, kind, c); res[f'{kind}_c{c}_s{seed}'] = r; print(kind, c, seed, {a: round(b, 3) for a, b in r.items()}, flush=True)
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
