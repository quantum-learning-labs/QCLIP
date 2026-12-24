"""T1c (added after T1a/b): blind vs leaky vs SPLIT = geometry score + separate noun-class score, both trained, class score dropped at test.
Part 1: linear model of t1_info.py at small n and strong class-geometry correlation rho (noise-free arithmetic of the bias/variance trade).  Part 2: the nets of t1_local.py."""
import sys, json, torch
out = sys.argv[1]; A_ = open('experiments/idt/t1_info.py').read().split('R = 100; out = []')[0]; res = {'lin': [], 'net': []}
n1 = {}; exec(A_, n1); w0 = n1['world']; torch.manual_seed(5)
for rho in (.5, .9):
    n1['world'] = lambda s, A, e, rho_=None, r=rho: w0(s, A, e, r)
    for eps in (0., .4):
        for A in (1.5, 3.):
            row = []
            for n in (50, 100, 200, 400, 1600, 6400):
                x, a, b = n1['sample']((200, n), A, eps); K = n1['K']; tl, _ = n1['fit'](x, a, b); tb, _ = n1['fit'](x[..., :K], a, b); al, ab = n1['acc'](tl[:, :K]), n1['acc'](tb); row.append((n, al.mean().item(), ab.mean().item()))
                res['lin'].append(dict(rho=rho, eps=eps, A=A, n=n, split=al.mean().item(), split_se=al.std().item() / 200 ** .5, blind=ab.mean().item(), blind_se=ab.std().item() / 200 ** .5))
            print(f'lin rho {rho} eps {eps} A {A} | n: split/blind | ' + '  '.join(f'{n}: {s:.3f}/{b:.3f}' for n, s, b in row), flush=True)
torch.set_default_dtype(torch.float32); L = open('experiments/idt/t1_local.py').read().split('res = [run(')[0]
L = L.replace("Net(K + (2 * Da if role == 'leaky' else 0), 1); P = nn_.p + rn.p", "Net(K + (2 * Da if role == 'leaky' else 0), 1); cn = Net(C, 1); P = nn_.p + rn.p + (cn.p if role == 'split' else [])")
L = L.replace("d = r[..., 0] - r[..., 1]; pick", "h = cn(e.exp().detach())[..., 0] if role == 'split' else 0 * r; d = r[..., 0] - r[..., 1] + h[..., 0] - h[..., 1]; pick"); assert L.count('cn') >= 3 and 'h[..., 0] - h' in L
n2 = {}; exec(L, n2)
for A, eps in ((3., 0.), (3., .3)):
    for ro in ('blind', 'leaky', 'split'): res['net'].append(n2['run']('add', 0., ro, A, eps))
json.dump(res, open(out, 'w')); print('T1C DONE')
