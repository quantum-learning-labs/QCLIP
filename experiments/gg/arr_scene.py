"""Words that inform each other, without any word order.   Same photo vectors, same parsed words, same protocol as arr_obj.py (it is loaded for data, training loop and test).
  scene K        one hidden variable z with K values, shared by ALL words of the caption:  p(words | photo) = sum_z p(z | photo) prod_w p(w | z, photo).   K = 1 is arr_obj's 'describe'.
                 Still a normalised likelihood trained on right pairs only; in a tensor network it is one extra bond of size K running through all the words.
  scene K tell   the same scorer trained to tell photos apart
  sum            the word vectors are only ADDED and the sum is normalised (no net on top): is it enough to rescale a caption's total evidence?
  arr_scene.py <width> <seeds> <kinds, e.g. scene16,scene64,sum>   -> out/gg/arr/scene_<width>_<kind>.json"""
import os, sys, json, math, torch, torch.nn as nn, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); WIDTH, SEEDS_, KINDS = int(sys.argv[1]), sys.argv[2], sys.argv[3].split(','); src = open(os.path.join(here, 'arr_obj.py')).read(); sys.argv = ['arr_obj.py', SEEDS_]; E = {'__name__': 'obj', '__file__': os.path.join(here, 'arr_obj.py')}
exec(compile(src[:src.index('def train(')], 'obj_prefix', 'exec'), E); GL, V, NV, dev, X, bags, Ctr, sets, bank, imgs, tab, say, SEEDS = (E[k] for k in ('GL', 'V', 'NV', 'dev', 'X', 'bags', 'Ctr', 'sets', 'bank', 'imgs', 'tab', 'say', 'SEEDS'))
class Scene(nn.Module):
    def __init__(s, w, K, r=256):
        super().__init__(); s.f = nn.Sequential(nn.Linear(GL.shape[1], w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, w), nn.GELU()); s.h = nn.ModuleList([nn.Linear(w, n) for n in NV]); [nn.init.zeros_(l.weight) for l in s.h]; [l.bias.data.copy_(V[k].logp0) for k, l in zip('nmt', s.h)]
        s.K = K; s.pi = nn.Linear(w, K); s.U, s.W = nn.Linear(w, r, bias=False), nn.Linear(r, w, bias=False); s.g = nn.Parameter(torch.randn(K, r)); s.v = nn.Parameter(.5 * torch.randn(K, w)); s.ls = nn.Parameter(torch.zeros(())); s.cb = nn.ParameterList([nn.Parameter(torch.zeros(n)) for n in NV])
    def parts(s, g): z = s.f(g); return torch.log_softmax(s.pi(z), -1), z[:, None] + s.W(s.U(z)[:, None] * s.g) + s.v      # [B, K], [B, K, w]
    def own(s, g, idx):                                             # log p(own caption) [B]; idx = three [B, L] index tensors, -1 = pad
        lp, h = s.parts(g); o = lp
        for l, c in zip(s.h, idx): T = F.log_softmax(l(h), -1); o = o + (T.gather(2, c.clamp(min=0)[:, None].expand(-1, s.K, -1)) * (c >= 0)[:, None]).sum(-1)
        return torch.logsumexp(o, 1)
    def score(s, g, bag):                                           # [photos, captions]
        lp, h = s.parts(g); o = lp[..., None].expand(-1, -1, len(bag[0])).clone()
        for l, b in zip(s.h, bag): o = o + F.log_softmax(l(h), -1) @ b.t()
        return torch.logsumexp(o, 1)
class Sum(nn.Module):
    def __init__(s, w, d=512): super().__init__(); s.f = nn.Sequential(nn.Linear(GL.shape[1], w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.r = nn.Linear(GL.shape[1], d); s.e = nn.ModuleList([nn.Linear(n, 1024, bias=False) for n in NV]); s.q = nn.Linear(1024, d); s.ls = nn.Parameter(torch.tensor(math.log(20.)))
    def score(s, g, bag): t = F.normalize(s.q(sum(l(b) for l, b in zip(s.e, bag))), dim=-1); return s.ls.exp().clamp(max=100) * F.normalize(s.f(g) + s.r(g), dim=-1) @ t.t()
@torch.no_grad()
def full(m, g, C, pb, cb):
    return torch.cat([torch.cat([m.score(x, bags(C, ix)) for ix in torch.arange(len(C[0]), device=dev).split(cb)], 1) for x in g.split(pb)])
def evaluate(m, k, pb, cb): g, C, ci = sets[k]; L, b = full(m, g, C, pb, cb), full(m, bank, C, pb, cb); return {'raw': X.recalls(X.ranks(L, L, ci)), 'pmi': X.recalls(X.ranks(P := L - X.Bo.lme(b)[None], P, ci))}
def train(kind, seed, steps=6000):
    torch.manual_seed(seed); tell = 'tell' in kind or kind == 'sum'; K = int(''.join(c for c in kind if c.isdigit()) or 1); m = (Sum(WIDTH) if kind == 'sum' else Scene(WIDTH, K)).to(dev); BS = 1024 if kind == 'sum' or K <= 16 else 512; steps = steps * 1024 // BS if tell and BS < 1024 else steps
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05 if kind == 'sum' else 1e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + math.cos(math.pi * i / steps))); best = (-1, None, None); lab = torch.arange(BS, device=dev); pb, cb = (5000, 4096) if kind == 'sum' else (max(1, 1024 // K), 4096)
    for i in range(steps):
        r = torch.randperm(len(imgs), device=dev)[:BS]; j = tab[r, torch.randint(5, (BS,), device=dev)]; g = GL[imgs[r]]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if tell: S = m.score(g, bags(Ctr, j)).float(); l = (F.cross_entropy((Z := S * (m.ls.exp() if kind != 'sum' else 1.)).t(), lab) + F.cross_entropy(Z + (sum(b @ c for b, c in zip(bags(Ctr, j), m.cb))[None] if kind != 'sum' else 0.), lab)) / 2
            else: l = -m.own(g, [c[j] for c in Ctr]).float().mean() / 8
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if (i + 1) % (steps // 8) == 0:
            m.eval(); v = evaluate(m, 'val', pb, cb); n = max(v, key=lambda k: sum(v[k])); m.train()
            if sum(v[n]) > best[0]: best = (sum(v[n]), n, {k: z.detach().clone() for k, z in m.state_dict().items()}, i + 1)
    m.load_state_dict(best[2]); m.eval(); t = evaluate(m, 'test', pb, cb)[best[1]]
    with torch.no_grad(): use = m.parts(sets['test'][0])[0].exp() if kind.startswith('scene') else torch.ones(1, 1)
    eff = (-(use * use.clamp(min=1e-9).log()).sum(-1)).exp().mean().item(); say(f'{kind:12s} width {WIDTH} seed {seed}: val {best[0]:.1f} at step {best[3]} ({best[1]})  TEST rsum {sum(t):.1f}  photo for caption {sum(t[:3]):.1f}  caption for photo {sum(t[3:]):.1f}  scenes in play per photo {eff:.1f}'); return dict(rsum=sum(t), R=t, val=best[0], norm=best[1], step=best[3], scenes=eff)
for kind in KINDS: R = [train(kind, s) for s in SEEDS]; r = torch.tensor([x['rsum'] for x in R]); print(f'== {kind} {WIDTH}: {r.mean():.1f} +- {r.std() if len(r) > 1 else 0:.1f}  val {sum(x["val"] for x in R) / len(r):.1f}', flush=True); json.dump(R, open(f'out/gg/arr/scene_{WIDTH}_{kind.replace(" ", "")}.json', 'w'), indent=1)
print('SCENE DONE')
