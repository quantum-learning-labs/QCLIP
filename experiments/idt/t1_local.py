"""T1b: does letting a site's feature see its partner reopen the name/role swap?  Learned naming net + role net, trained by the caption likelihood on fresh synthetic data.
Feature of site r: own content + lam * partner content (add) or [own, partner] (cat).  Role net sees geometry only (blind) or feature + geometry (leaky).  32 seeds per arm in parallel."""
import torch, json, sys, math
import torch.nn.functional as F
dev = 'cuda'; C, K, Da, S, B = 12, 3, 16, 32, 512; g0 = torch.Generator(dev).manual_seed(0)
Em = F.normalize(torch.randn(C, Da, device=dev, generator=g0), dim=-1) * 2; al = torch.randn(C, device=dev, generator=g0); al = (al - al.mean()) / al.std(); Tc = torch.randn(C, K, device=dev, generator=g0); beta = torch.tensor([2., -1.2, .6], device=dev)
def world(shape, A, eps, mode, lam):
    c = torch.randint(C, (*shape, 2), device=dev); g = .5 * Tc[c] + .75 ** .5 * torch.randn(*shape, 2, K, device=dev); a = Em[c] + .3 * torch.randn(*shape, 2, Da, device=dev); p = a.flip(-2)
    f = torch.cat([a, p], -1) if mode == 'cat' else torch.cat([a + lam * p, torch.zeros_like(a)], -1); eta = A * (al[c[..., 0]] - al[c[..., 1]]) + (g[..., 0, :] - g[..., 1, :]) @ beta; o = torch.rand_like(eta) < torch.sigmoid(eta)
    s, b = torch.where(o, c[..., 0], c[..., 1]), torch.where(o, c[..., 1], c[..., 0]); nm = lambda z: torch.where(torch.rand_like(eta) < eps, torch.randint(C, z.shape, device=dev), z); return c, f, g, eta, nm(s), nm(b)
class Net:   # S independent two-layer nets
    def __init__(s, i, o, h=64): s.p = [(torch.randn(S, i, h, device=dev) / i ** .5).requires_grad_(), torch.zeros(S, 1, h, device=dev).requires_grad_(), (torch.randn(S, h, o, device=dev) / h ** .5).requires_grad_(), torch.zeros(S, 1, o, device=dev).requires_grad_()]
    def __call__(s, x): return F.gelu(x.flatten(1, 2) @ s.p[0] + s.p[1]).bmm(s.p[2]).add(s.p[3]).view(*x.shape[:3], -1)
def run(mode, lam, role, A, eps, steps=3000):
    torch.manual_seed(1); nn_, rn = Net(2 * Da, C), Net(K + (2 * Da if role == 'leaky' else 0), 1); P = nn_.p + rn.p; opt = torch.optim.Adam(P, 3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    inp = lambda f, g: torch.cat([g, f], -1) if role == 'leaky' else g
    for _ in range(steps):
        c, f, g, _, n1, n2 = world((S, B), A, eps, mode, lam); e = nn_(f).log_softmax(-1); r = rn(inp(f, g))[..., 0]; d = r[..., 0] - r[..., 1]; pick = lambda z, n: e[:, :, z].gather(-1, n[..., None])[..., 0]
        l = -torch.logaddexp(F.logsigmoid(d) + pick(0, n1) + pick(1, n2), F.logsigmoid(-d) + pick(1, n1) + pick(0, n2)).mean(1).sum(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad():
        c, f, g, eta, _, _ = world((S, 4000), 0., 0., mode, lam); dif = c[..., 0] != c[..., 1]; e = nn_(f).argmax(-1); own = ((e == c).all(-1) & dif).sum(1) / dif.sum(1); par = ((e == c.flip(-1)).all(-1) & dif).sum(1) / dif.sum(1)
        r = rn(inp(f, g))[..., 0]; ac = ((r[..., 0] > r[..., 1]) == (eta > 0)).float().mean(1)
    o = dict(mode=mode, lam=lam, role=role, A=A, eps=eps, loss=l.item() / S, own_names=own.tolist(), partner_names=par.tolist(), direction=ac.tolist()); sw = (ac < .5).sum().item()
    print(f"{mode:3s} lam {lam:.1f} {role:5s} A {A:.0f} eps {eps:.1f} | both names right {own.mean():.3f} [{own.min():.2f},{own.max():.2f}]  names swapped {par.mean():.3f} | word-free direction {ac.mean():.3f} [{ac.min():.2f},{ac.max():.2f}] seeds reversed {sw}/{S} | loss {o['loss']:.3f}", flush=True); return o
res = [run(m, lam, ro, A, eps) for A, eps in ((0., 0.), (3., 0.), (3., .3)) for ro in ('blind', 'leaky') for m, lam in (('add', 0.), ('add', .3), ('add', .7), ('cat', 1.))]
json.dump(res, open(sys.argv[1], 'w')); print('T1B DONE')
