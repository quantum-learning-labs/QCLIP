"""Step 7B checks of the soft graph TN (graph_tn_soft.SoftGraphTN) on PSG ground-truth graphs converted to the soft format:
 1. engine output == per-graph opt_einsum reference with T_e = (1 - w) J + w R_p and o_i = base + v h_i built explicitly
 2. all gates -> 1: == hard ImageGraphTN with the same parameters
 3. all edge gates -> 0: == hard ImageGraphTN with relations off (J = no edge)
 4. refine_rounds 2 with gamma = eta = 0, u = 0: bit-identical to refine_rounds 0
 5. gradients reach every parameter (refinement on, gamma / eta nonzero)
  PYTHONPATH=. python tools/tn/s7_soft_check.py"""
import random, torch, opt_einsum as oe
from modules.models.vision.graph_tn import ImageGraphTN
from modules.models.vision.graph_tn_soft import SoftGraphTN
dev = 'cuda'; torch.manual_seed(0)
G = torch.load('data/psg/graphs.pt'); start = G['obj_start'].tolist()
rel = [r for g in G['rel'] for r in g]; rs = [0]
for g in G['rel']: rs.append(rs[-1] + len(g))
S = dict(G); S['rel'] = torch.tensor(rel, dtype=torch.long).reshape(-1, 3); S['rel_start'] = torch.tensor(rs)
S['rel_score'] = torch.rand(len(rel)) * 0.9 + 0.05; S['obj_score'] = torch.rand(len(G['obj_cls'])) * 0.9 + 0.05; S['capped'] = 0
torch.save(S, '/tmp/tlim_soft_psg.pt')
tw = G['tw'].tolist(); rng = random.Random(0)
rows = sorted(set(rng.sample(range(len(tw)), 200)) | set(rng.sample([r for r, t in enumerate(tw) if t == 2], 60)))
rows = [r for r in rows if int(G['tw'][r]) <= 2]
D, A = 8, 16
def soft(K=0): return SoftGraphTN(512, '/tmp/tlim_soft_psg.pt', 'data/psg/crops_b32.pt', D, A, scale_free=False, refine_rounds=K, rows=rows).to(dev)
def rand_(m):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n not in ('gate', 'gamma', 'eta', 'u'): p.normal_(0, 0.4)
ok = True
m = soft(); rand_(m)
with torch.no_grad():
    m.gate.copy_(torch.tensor([1.3, 0.2, 0.7, -0.1])); m.beta.normal_(0, 0.3)
x = torch.tensor([[float(r)] for r in rows], device=dev)
with torch.no_grad():
    out = m.contract([m.graphs[r] for r in rows], [m.metas[r] for r in rows])
    J = torch.ones(D, D, device=dev); R = m.A_rel @ torch.diag_embed(m.m) @ m.B_rel
    b, rr = m.engine.sym_loc['s:apex']; Sap = m.engine._bank(b)[rr]
    ref = []
    for r in rows:
        objs = torch.arange(start[r], start[r + 1], device=dev)
        h = m.P(m.crops[objs].float()) + m.E(m.cls[objs]); a_e, b_e, a_n, b_n = m.gate
        v = torch.sigmoid(a_n * m._logit(m.oscore[objs]) + b_n + h @ m.u).unsqueeze(1); o = m.base + v * h
        Z = oe.get_symbol(0); ops, sub = [m.base_g + m.P_g(m.glob[r])], [Z]
        for j in range(len(objs)): ops += [o[j], Sap]; sub += [oe.get_symbol(1 + j), oe.get_symbol(1 + j) + Z]
        for e in range(rs[r], rs[r + 1]):
            s_, o_, p = (int(t) for t in S['rel'][e]); w = torch.sigmoid(a_e * m._logit(S['rel_score'][e].to(dev)) + b_e + m.beta[p])
            ops.append((1 - w) * J + w * R[p]); sub.append(oe.get_symbol(1 + s_) + oe.get_symbol(1 + o_))
        ref.append(oe.contract(','.join(sub) + '->' + Z, *ops))
    ref = torch.stack(ref); e1 = ((out - ref).norm(dim=1) / ref.norm(dim=1)).max().item()
print(f'[1] engine vs explicit reference: max rel err {e1:.2e} ({len(rows)} graphs)'); ok &= e1 < 1e-3
def hard_from(m, relations):
    h = ImageGraphTN(512, graph_dim=D, apex_dim=A, relations=relations, scale_free=False, rows=rows).to(dev)
    with torch.no_grad():
        for n in ('P', 'E', 'P_g'): getattr(h, n).weight.copy_(getattr(m, n).weight)
        h.base.copy_(m.base); h.base_g.copy_(m.base_g)
        for name, val in (('s:apex', Sap), ('a:rel.in', m.A_rel), ('a:rel.out', m.B_rel)):
            if name in h.engine.sym_loc: b_, r_ = h.engine.sym_loc[name]; h.engine._bank(b_)[r_].copy_(val)
        for name in h.engine.symbols:
            if name.startswith('m:'): b_, r_ = h.engine.sym_loc[name]; h.engine._bank(b_)[r_].copy_(m.m[int(name[2:])])
    return h
with torch.no_grad():
    m.gate.copy_(torch.tensor([0.0, 40.0, 0.0, 40.0])); m.beta.zero_()   # every gate 1
    a = m.contract([m.graphs[r] for r in rows], [m.metas[r] for r in rows]); hh = hard_from(m, True)
    bh = hh.contract([hh.graphs[r] for r in rows]); e2 = ((a - bh).norm(dim=1) / bh.norm(dim=1)).max().item()
    m.gate.copy_(torch.tensor([0.0, -40.0, 0.0, 40.0]))                   # edge gates 0, node gates 1
    a = m.contract([m.graphs[r] for r in rows], [m.metas[r] for r in rows]); hh = hard_from(m, False)
    bh = hh.contract([hh.graphs[r] for r in rows]); e3 = ((a - bh).norm(dim=1) / bh.norm(dim=1)).max().item()
print(f'[2] gates 1 == hard graph: {e2:.2e}   [3] edge gates 0 == relations off: {e3:.2e}'); ok &= e2 < 1e-3 and e3 < 1e-3
torch.manual_seed(1); m0 = soft(0); torch.manual_seed(1); m2 = soft(2)
with torch.no_grad():
    for p, q in zip(m0.parameters(), m2.parameters()): q.copy_(p)
    o0 = m0(x); o2 = m2(x)
print('[4] refinement at gamma = eta = 0 bit-identical:', bool(torch.equal(o0, o2))); ok &= bool(torch.equal(o0, o2))
with torch.no_grad(): m2.gamma.fill_(0.5); m2.eta.fill_(0.5); m2.u.normal_(0, 0.1)
m2.zero_grad(); (m2(x) * torch.randn(len(rows), 512, device=dev)).sum().backward()
g = {n: (0.0 if p.grad is None else float(p.grad.norm())) for n, p in m2.named_parameters() if p.numel()}
print('[5] grad norms', {k: f'{v:.1e}' for k, v in g.items()}); ok &= all(v > 0 for v in g.values())
print('ALL OK' if ok else 'CHECK FAILED')
