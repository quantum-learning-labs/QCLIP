"""GG unit checks (CPU-cheap, run on a GPU node): (1) sum-product == brute-force enumeration over noun -> site assignments, every arm;
(2) role-symmetric model (A = 0, sg = 0) scores a role-swapped caption exactly equal; (3) gradient reaches the image encoder at init;
(4) word heads are normalised.   PYTHONPATH=. python experiments/gg/test_gg.py"""
import itertools, collections, sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
import gg as G

torch.manual_seed(0); dev = 'cuda'
words = {'n': ['man', 'horse', 'dog', 'hat', 'field'], 'm': ['red', 'big', 'old'], 't': ['ride', 'on', 'near', 'wear']}
V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}
I = 3
S = dict(feat=torch.randn(I, G.NOBJ, 512).half(), geom=torch.rand(I, G.NOBJ, 6), mask=torch.zeros(I, G.NOBJ, dtype=torch.bool), glob=torch.randn(I, 512).half())
S['mask'][:, :3] = True
caps = [dict(nouns=['man', 'horse', 'hat'], mods=[['old'], ['big', 'red'], []], frames=[(0, 'ride', 1), (0, 'wear', 2)]),
        dict(nouns=['dog', 'field'], mods=[[], []], frames=[(0, 'on', 1)]),
        dict(nouns=['man', 'dog', 'field', 'hat'], mods=[['big'], [], ['old'], ['red']], frames=[(0, 'near', 1), (1, 'on', 2)]),
        dict(nouns=['man'], mods=[['red']], frames=[])]
img_of = torch.tensor([0, 1, 2, 0], device=dev)

def brute(model, st, s, i):
    cap = [c.to(dev) for c in G.encode_all([s], V)]
    n, m, fr, tok, pl = cap
    nk = len(s['nouns']); P = 1
    with torch.no_grad():
        if model.arm == 'blind':
            return None
        T = model.tables(st['phi'])
        M = st['phi'].shape[1]; tot = []
        phi = st['phi'][i:i + 1]
        for asg in itertools.product(range(M), repeat=nk):
            if not all(st['valid'][i, j] for j in asg): continue
            lp = 0.
            for k, j in enumerate(asg):
                lp = lp + st['logpi'][i, j] + T['n'][i, j, n[0, k]]
                for mi in m[0, k]:
                    if mi >= 0:
                        lp = lp + T['m'][i, j, mi]
                        if model.arm == 'ggp':
                            sh = model.mtn(n[0, k].clamp(min=0)) @ model.mtm.t()
                            lp = lp + sh[mi] - torch.logsumexp(T['m'][i, j] + sh, -1)
            for f, (a, p, c) in enumerate(s['frames']):
                ja, jc = asg[a], asg[c]
                for t in tok[0, f]:
                    if t >= 0: lp = lp + T['t'][i, ja, jc, t]
                if model.arm in ('gg', 'ctx', 'ggp'):
                    e = model.eta(phi, tok)[0, f]; dl = e[ja] - e[jc]
                    if model.arm == 'ggp':
                        et = model.eta(F.normalize(model.wt(n.clamp(min=0)), dim=-1), tok, model.At, model.Ut, model.sgt)[0, f]
                        dl = dl + et[a] - et[c]
                    lp = lp + F.logsigmoid(dl)
                elif model.arm == 'bil':
                    full = model.loglik  # bilinear checked through equality of the two code paths below
                    tm = (tok >= 0).float(); tk = tok.clamp(min=0)
                    A_ = torch.einsum('pftrd,pmd->pftrm', model.U[tk], phi); B_ = torch.einsum('pftrd,pmd->pftrm', model.Wb[tk], phi)
                    dl = torch.einsum('pftr,pftrj,pftrl->pfjl', model.sg[tk] * tm[..., None], A_, B_); dl = dl - dl.transpose(2, 3)
                    dl = dl + torch.einsum('pjd,de,ple->pjl', phi, model.A - model.A.t(), phi)[:, None]
                    lp = lp + F.logsigmoid(dl[0, f, ja, jc])
            tot.append(lp)
        return torch.logsumexp(torch.stack(tot), 0).item()

ok = True
for arm in ('gg', 'verb', 'bil', 'blind', 'ggp'):
    model = G.GG(V, arm, d=8).to(dev)
    with torch.no_grad():
        model.A.normal_(0, .5); model.sg.normal_(0, 1.)
        if arm == 'ggp': model.At.normal_(0, .5); model.sgt.normal_(0, 1.); model.mtn.weight.normal_(0, 1.)
    st = model.image_state(S, torch.arange(I), dev)
    cap = [c.to(dev) for c in G.encode_all(caps, V)]
    ll = model.loglik(st, cap, img_of)
    for b, s in enumerate(caps):
        bf = brute(model, st, s, int(img_of[b]))
        if bf is not None:
            d = abs(bf - ll[b].item()); ok &= d < 1e-3
            print(f'{arm} cap{b} sumproduct {ll[b].item():.5f} brute {bf:.5f} diff {d:.2e}')
    # gradient reaches the encoder
    model.zero_grad(); (-ll.sum()).backward()
    if arm != 'blind':
        gn = model.enc.weight.grad.norm().item(); print(f'{arm} encoder grad norm {gn:.3e}'); ok &= gn > 0
# role symmetry
model = G.GG(V, 'gg', d=8).to(dev)
st = model.image_state(S, torch.arange(I), dev)
sw = [dict(caps[1], frames=[(1, 'on', 0)])]
a_ = model.loglik(st, [c.to(dev) for c in G.encode_all([caps[1]], V)], img_of[1:2]); b_ = model.loglik(st, [c.to(dev) for c in G.encode_all(sw, V)], img_of[1:2])
print('role-symmetric init: swapped diff', (a_ - b_).abs().item()); ok &= (a_ - b_).abs().item() < 1e-5
T = model.tables(st['phi'])
print('head normalisation max |sum-1|', max((T[k].exp().sum(-1) - 1).abs().max().item() for k in T)); ok &= all((T[k].exp().sum(-1) - 1).abs().max().item() < 1e-4 for k in T)
print('ALL OK' if ok else 'FAILED')
