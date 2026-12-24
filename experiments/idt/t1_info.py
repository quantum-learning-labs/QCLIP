"""T1a: do Props 2-3 predict the real estimation error?  Two sites, C classes, KNOWN naming law (error eps), direction logit = alpha_c1 - alpha_c2 + beta.dg.
leaky = role layer sees the class (alpha free, well specified) | blind = geometry only.  Prediction: MSE = tr(information^-1)/n (blind: around its pseudo-true value, sandwich)."""
import torch, json, sys
dev = 'cuda'; torch.set_default_dtype(torch.float64); C, K = 6, 3
inv = lambda M: torch.linalg.inv(M.cpu()).to(dev); solve = lambda H, g: torch.linalg.solve(H.cpu(), g.cpu()).to(dev)   # CUDA linalg is broken in this env
gen = torch.Generator(dev).manual_seed(0); al0 = torch.randn(C, device=dev, generator=gen); al0 = (al0 - al0.mean()) / al0.std(); Tc = torch.randn(C, K, device=dev, generator=gen); beta = torch.tensor([1., -.6, .3], device=dev)
def world(shape, A, eps, rho=.5):
    c = torch.randint(C, (*shape, 2), device=dev); g = rho * Tc[c] + (1 - rho ** 2) ** .5 * torch.randn(*shape, 2, K, device=dev); dg = g[..., 0, :] - g[..., 1, :]
    oh = torch.eye(C, device=dev)[c]; dc = (oh[..., 0, :] - oh[..., 1, :])[..., 1:]; x = torch.cat([dg, dc], -1); th = torch.cat([beta, A * (al0[1:] - al0[0])]); pi = torch.sigmoid(x @ th); return c, x, pi
def law(eps): return (1 - eps) * torch.eye(C, device=dev) + eps * (1 - torch.eye(C, device=dev)) / (C - 1)
def sample(shape, A, eps):
    c, x, pi = world(shape, A, eps); M = law(eps); o = (torch.rand_like(pi) < pi).long(); s = torch.where(o == 1, c[..., 0], c[..., 1]); b = torch.where(o == 1, c[..., 1], c[..., 0])
    nm = lambda z: torch.where(torch.rand_like(pi) < eps, (z + torch.randint(1, C, z.shape, device=dev)) % C, z); n1, n2 = nm(s), nm(b)
    return x, M[c[..., 0], n1] * M[c[..., 1], n2], M[c[..., 1], n1] * M[c[..., 0], n2]
def fit(x, a, b, it=60):
    R, n, p = x.shape; th = torch.zeros(R, p, device=dev); I = torch.eye(p, device=dev); ll = lambda t: torch.log(torch.sigmoid((x * t[:, None]).sum(-1)) * a + torch.sigmoid(-(x * t[:, None]).sum(-1)) * b).sum(1); cur = ll(th)
    for _ in range(it):
        pi = torch.sigmoid((x * th[:, None]).sum(-1)); q = pi * a / (pi * a + (1 - pi) * b); s = q - pi; g = (x * s[..., None]).sum(1); H = torch.einsum('rn,rni,rnj->rij', s ** 2, x, x) + 1e-6 * n * I; d = solve(H, g); step = torch.ones(R, device=dev)
        for _ in range(12):
            new = ll(th + step[:, None] * d); bad = new < cur - 1e-9
            if not bad.any(): break
            step = torch.where(bad, step / 2, step)
        ok = new >= cur - 1e-9; th = torch.where(ok[:, None], th + step[:, None] * d, th); done = (new - cur).abs().max() < 1e-9; cur = torch.where(ok, new, cur)
        if done: break
    return th, g.abs().max().item() / n
def info(A, eps, m=100000):   # exact sum over the C x C names
    c, x, pi = world((m,), A, eps); M = law(eps); a = M[c[:, 0]][:, :, None] * M[c[:, 1]][:, None]; b = M[c[:, 1]][:, :, None] * M[c[:, 0]][:, None]; P = pi[:, None, None] * a + (1 - pi)[:, None, None] * b
    v = ((pi * (1 - pi))[:, None, None] ** 2 * (a - b) ** 2 / P.clamp(min=1e-300)).sum((1, 2)); return torch.einsum('n,ni,nj->ij', v, x, x) / m, (v / (pi * (1 - pi))).mean().item()
def blind_star(A, eps, m=1000000):
    x, a, b = sample((1, m), A, eps); th, _ = fit(x[..., :K], a, b); pi = torch.sigmoid((x[0, :, :K] * th[0]).sum(-1)); q = pi * a[0] / (pi * a[0] + (1 - pi) * b[0]); X = x[0, :, :K]
    J = torch.einsum('n,ni,nj->ij', pi * (1 - pi) - q * (1 - q), X, X) / m; S = torch.einsum('n,ni,nj->ij', (q - pi) ** 2, X, X) / m; Ji = inv(J); return th[0], Ji @ S @ Ji
dt = torch.randn(200000, K, device=dev) * 1.2; acc = lambda th: ((dt @ th.T > 0) == (dt @ beta > 0)[:, None]).double().mean(0)   # word-free test: class carries nothing, geometry decides
R = 100; out = []
print('eps  A     n | info/perfect | leaky mse pred ratio acc | blind mse(around b*) pred ratio acc | bias |b*-b|', flush=True)
for eps in (0., .2, .4, .6):
    for A in (0., 1.5, 3.):
        I, rel = info(A, eps); S = inv(I)[:K, :K]; bs, V = blind_star(A, eps)
        for n in (1000, 4000, 16000):
            x, a, b = sample((R, n), A, eps); tl, gl = fit(x, a, b); tb, gb = fit(x[..., :K], a, b); m1 = ((tl[:, :K] - beta) ** 2).sum(1); m2 = ((tb - bs) ** 2).sum(1); p1, p2 = S.trace().item() / n, V.trace().item() / n
            r = dict(eps=eps, A=A, n=n, rel_info=rel, leaky_mse=m1.mean().item(), leaky_mse_median=m1.median().item(), leaky_pred=p1, leaky_acc=acc(tl[:, :K]).mean().item(), blind_mse=m2.mean().item(), blind_pred=p2, blind_acc=acc(tb).mean().item(), blind_acc_limit=acc(bs[None]).item(), bias=(bs - beta).norm().item(), grad=max(gl, gb)); out.append(r)
            print(f"{eps:.1f} {A:.1f} {n:6d} | {rel:.3f} | {r['leaky_mse']:.4f} {p1:.4f} {r['leaky_mse']/p1:5.2f} {r['leaky_acc']:.3f} | {r['blind_mse']:.4f} {p2:.4f} {r['blind_mse']/p2:5.2f} {r['blind_acc']:.3f} | {r['bias']:.2f}  grad {r['grad']:.0e}", flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1); print('T1A DONE')
