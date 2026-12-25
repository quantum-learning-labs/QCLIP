"""Checks of mask.py by brute force on a 4 x 4 grid (CPU, double precision): test_mask.py"""
import itertools

import torch

import mask as m

N, Q, V = 4, 3, 7
torch.manual_seed(0)
torch.set_default_dtype(torch.double)
G = m.grid_of(N, 'cpu', torch.double)
BOXES = G.box(torch.arange(G.count))
u, tv, th = torch.randn(Q, N, N), torch.randn(Q, N - 1, N), torch.randn(Q, N, N - 1)
noun = torch.tensor([1, 4, 4])


def report(name, error, limit=1e-9):
    assert error < limit, (name, error)
    print(f'ok  {name}: largest error {error:.1e}')


def random_tables(M):
    for p in (M.log_alpha, M.rho, M.g): torch.nn.init.normal_(p)
    return M


def direct(q, member):
    """sum of u inside minus links between a member and a non-member; member [N, N] = share of each patch"""
    s = 0.
    for y, x in itertools.product(range(N), repeat=2):
        s += u[q, y, x] * member[y, x]
        if y < N - 1: s -= tv[q, y, x] * (member[y, x] - member[y + 1, x]).abs()
        if x < N - 1: s -= th[q, y, x] * (member[y, x] - member[y, x + 1]).abs()
    return s


def member_of(b): return torch.tensor([[float(b[1] <= y < b[3] and b[0] <= x < b[2]) for x in range(N)] for y in range(N)])


# 1. all rectangles are listed once, and the matrix formula equals the direct sum, also with the size tables
assert len({tuple(b.tolist()) for b in BOXES}) == G.count == 100
raw = m.evidence(G.J, G.J, u, tv, th).flatten(1)
want = torch.stack([torch.stack([direct(q, member_of(b)) for b in BOXES]) for q in range(Q)])
report('rectangle evidence = direct sum over patches and links', (raw - want).abs().max().item())
M = random_tables(m.Rects(V, 'own', True, n=N))
wide, high = (BOXES[:, 2] - BOXES[:, 0]).long() - 1, (BOXES[:, 3] - BOXES[:, 1]).long() - 1
size_term = M.Es(noun) @ M.g.T
want_S = M.log_alpha.exp()[high, wide] * want + M.rho[high, wide] + size_term[:, high * N + wide]
report('score with alpha, rho and the noun-by-size term', (M.regions(u, tv, th, noun) - want_S).abs().max().item())

# 2. at the start every size has the same mass, R3 equals R2 and the link maps have mean 0 per photo and direction
S0 = m.Rects(V, n=N).regions(u * 0, tv * 0, th * 0, noun)
mass = torch.zeros(N * N).index_add_(0, high * N + wide, S0.softmax(-1)[0])
report('equal start mass of all sizes', (mass - 1 / N ** 2).abs().max().item(), 1e-6)
patches, k = torch.randn(2, N * N, 2, 128), torch.tensor([0, 1, 1])
torch.manual_seed(1); R2 = m.Rects(V, n=N)
for links in ('own', 'other'):
    torch.manual_seed(1); R3 = m.Rects(V, links, n=N)
    gap = R3.scores(patches, None, k, noun)[0] - R2.scores(patches, None, k, noun)[0]
    report(f'zero links ({links} photo) = R2', gap.abs().max().item())
    torch.nn.init.normal_(R3.link[2].weight)
    _, a, b = R3.fields(patches, k, noun)
    assert a.abs().max() > .01
    report(f'link mean removed ({links} photo)', torch.stack([t.mean((1, 2)).abs().max() for t in (a, b)]).max().item())
    if links == 'own': own = a, b
    else: report('R3x takes the links of the other photo', max((x[0] - y[1]).abs().max().item() for x, y in zip((a, b), own)))
h = R2.states(torch.nn.functional.normalize(patches, dim=-1).flatten(2))
want_u = torch.stack([h[i] @ R2.E.weight[n] + R2.o(h[i])[:, 0] + R2.c[n] for i, n in zip(k, noun)])
report('noun scores multiplied photo by photo', (R2.noun_scores(h, k, noun) - want_u).abs().max().item())

# 3. gradient of the normaliser = probability that a patch is inside (alpha = 1)
with torch.no_grad(): M.log_alpha.zero_()
v = u.clone().requires_grad_()
S = M.regions(v, tv, th, noun)
grad = torch.autograd.grad(torch.logsumexp(S, 1).sum(), v)[0]
inside = torch.einsum('qr,ryx->qyx', S.softmax(-1).detach(), torch.stack([member_of(b) for b in BOXES]))
report('gradient of log Z = inclusion probability', (grad - inside).abs().max().item())

# 4. target mask = direct IoU, for rectangles and further boxes
corner = torch.rand(Q, 6, 2) * 2.5
extra = torch.cat([corner, corner + .3 + torch.rand(Q, 6, 2) * 1.2], -1)
truth = extra[:, 0] + torch.tensor([-.1, 0., .15, .1])
truth = truth.clamp(0, N)
got = m.close(truth, G, extra)
want_y = torch.stack([torch.stack([m.iou(t, b) >= .5 for b in torch.cat([BOXES, e])]) for t, e in zip(truth, extra)])
assert torch.equal(got, want_y) and 0 < got.sum() < got.numel()
b = [torch.tensor(x) for x in ([0., 0., 2., 2.], [1., 0., 3., 2.], [0., 0., 2., 3.])]
assert abs(m.iou(b[0], b[1]).item() - 1 / 3) < 1e-12 and abs(m.iou(b[0], b[2]).item() - 2 / 3) < 1e-12
print('ok  target mask = direct IoU')

# 5. detector boxes: same evidence with fractional overlap; a box on the grid scores as its rectangle
valid, conf = torch.ones(Q, 6, dtype=torch.bool), torch.rand(Q, 6)
valid[0, 5] = False
torch.nn.init.normal_(M.bonus[2].weight)
random_tables(M)
extra[1, 2] = torch.tensor([1., 0., 3., 3.])
S = M.regions(u, tv, th, noun, (extra, valid, conf))
want_B = torch.zeros(Q, 6)
for q, j in itertools.product(range(Q), range(6)):
    x0, y0, x1, y1 = extra[q, j].tolist()
    share = lambda a, b, i: max(0., min(i + 1, b) - max(i, a))
    member = torch.tensor([[share(y0, y1, y) * share(x0, x1, x) for x in range(N)] for y in range(N)])
    a, c = min(max(round(y1 - y0), 1), N) - 1, min(max(round(x1 - x0), 1), N) - 1
    bonus = M.bonus(conf[q, j].view(1, 1)).item()
    want_B[q, j] = M.log_alpha[a, c].exp() * direct(q, member) + M.rho[a, c] + M.Es(noun[q]) @ M.g[a * N + c] + bonus
want_B[0, 5] = m.NEG
report('detector-box evidence = direct sum', (S[:, G.count:] - want_B).abs().max().item())
same = (BOXES == extra[1, 2]).all(1).nonzero().item()
report('box on the grid = its rectangle + bonus', abs((S[1, G.count + 2] - S[1, same] - M.bonus(conf[1, 2].view(1, 1))).item()))

# 6. decoding = brute force: rectangles alone, with boxes, boxes alone
cases = {'rectangles': (S[:, :G.count], G, None), 'rectangles + boxes': (S, G, extra), 'boxes': (S[:, G.count:], None, extra)}
for name, (s, g, e) in cases.items():
    out = m.decode(s, g, e)
    for q in range(Q):
        every = torch.cat(([BOXES] if g else []) + ([e[q]] if e is not None else []))
        p = s[q].softmax(-1)
        around = torch.stack([p[m.iou(b, every) >= .5].sum() for b in every])
        region, box, got_mass = [x[q] for x in out['mass']]
        assert abs(got_mass - around.max()) < 1e-9 and abs(around[region] - around.max()) < 1e-9
        assert torch.equal(every[region], box)
        assert out['best'][0][q] == p.argmax() and torch.equal(out['best'][1][q], every[p.argmax()])
    print('ok  decoding = brute force:', name)

# 7. the loss skips phrases without a right region and is the plain -log mass for the others
y = got.clone()[:, :G.count]
y[1] = False
s = S[:, :G.count].detach().requires_grad_()
loss = m.region_loss(s, y)
p = s.softmax(-1)
have = [q for q in range(Q) if y[q].any()]
assert 0 < len(have) < Q
report('loss', (loss + torch.stack([p[q][y[q]].sum().log() for q in have]).mean()).abs().item())
assert torch.isfinite(torch.autograd.grad(loss, s)[0]).all()
print('ALL TESTS PASSED')
