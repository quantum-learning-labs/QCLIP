"""What the words already say, trained once on the training text WITHOUT any photo, then frozen (gg.py --words).  Same text as the model: COCO training captions + VG region text, equal weight.
  roles      l(s, p, o) = log odds of "s p o" against "o p s" = f(s, p) - f(o, p) + low-rank antisymmetric pair term: exactly antisymmetric
  modifiers  log p(m | noun): log-bilinear over the modifier vocabulary (table [nouns, modifiers])
Checkpoint by held-out text: COCO val-holdout captions + 2% of the region phrases.  -> out/gg/prior.pt"""
import sys, os, json, pickle, math, collections, random, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G; dev = 'cuda'; torch.manual_seed(0); random.seed(0); D = G.D
st = pickle.load(open(G.ST, 'rb')); cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}; tr = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json')))
T1 = [s for i, ss in zip(tr['image_id'], st['train']) if int(i) not in ex for s in ss]; V1 = [s for ss in st['val'] for s in ss]; rg = [x[1] for x in pickle.load(open('out/gg/reg/regions.pkl', 'rb'))]; random.shuffle(rg); h = len(rg) // 50; V2, T2 = rg[:h], rg[h:]
def rows(caps):
    fr, mo = [], []
    for s in caps:
        n = [V['n'](w) for w in s['nouns']]
        for a, p, b in s['frames']:
            t = [V['t'](w) for w in p.split()[:G.TT]]
            if t and n[a] != n[b]: fr.append([n[a], n[b]] + t + [-1] * (G.TT - len(t)))
        mo += [[k, V['m'](w)] for k, ms in zip(n, s['mods']) for w in ms[:G.MM]]
    return torch.tensor(fr, device=dev), torch.tensor(mo, device=dev)
R = {k: rows(c) for k, c in (('t1', T1), ('t2', T2), ('v1', V1), ('v2', V2))}; print({k: (len(a), len(b)) for k, (a, b) in R.items()}, flush=True)
P = G.WordPart(len(V['n']), len(V['m']), len(V['t'])).to(dev); E = nn.Embedding(len(V['n']), 128).to(dev); O = nn.Linear(128, len(V['m'])).to(dev); nn.init.normal_(E.weight, std=.1); O.bias.data.copy_(V['m'].logp0); nn.init.normal_(O.weight, std=.05)
opt = torch.optim.AdamW([*P.parameters(), *E.parameters(), *O.parameters()], 3e-3, weight_decay=1e-2); lr_ = lambda f: F.softplus(-P.role(f[:, 0], f[:, 1], f[:, 2:])); lm_ = lambda m: F.cross_entropy(O(E(m[:, 0])), m[:, 1], reduction='none'); B = 4096
def ev():
    with torch.no_grad(): return {k: (lr_(R[k][0]).mean().item() / math.log(2), (P.role(R[k][0][:, 0], R[k][0][:, 1], R[k][0][:, 2:]) > 0).float().mean().item(), lm_(R[k][1]).mean().item(), -V['m'].logp0.to(dev)[R[k][1][:, 1]].mean().item()) for k in ('v1', 'v2')}
best = [9e9, 9e9]; keep = {}
for ep in range(12):
    N = [len(R[k][j]) // B for k in ('t1', 't2') for j in (0, 1)]; S = max(N[:2])
    for i in range(S):
        z = lambda k, j: R[k][j][torch.randint(len(R[k][j]), (B,), device=dev)]; l = lr_(z('t1', 0)).mean() + lr_(z('t2', 0)).mean() + .3 * (lm_(z('t1', 1)).mean() + lm_(z('t2', 1)).mean()); opt.zero_grad(); l.backward(); opt.step()
    for g in opt.param_groups: g['lr'] = 3e-3 * (1 - (ep + 1) / 12) + 1e-5
    e = ev(); a, b = e['v1'][0] + e['v2'][0], e['v1'][2] + e['v2'][2]
    if a < best[0]: best[0] = a; keep['role'] = {k: v.detach().clone() for k, v in P.state_dict().items() if k != 'mod'}
    if b < best[1]: best[1] = b; keep['mod'] = torch.log_softmax(O(E.weight), -1).detach()
    print(ep, {k: dict(role_bits=round(v[0], 3), role_acc=round(v[1], 3), mod_nats=round(v[2], 3), mod_nats_unigram=round(v[3], 3)) for k, v in e.items()}, flush=True)
sd = dict(keep['role'], mod=keep['mod']); P.load_state_dict(sd); torch.save({k: v.cpu() for k, v in sd.items()}, 'out/gg/prior.pt')
with torch.no_grad():
    f = lambda s, p, o: round(torch.sigmoid(P.role(*(torch.tensor([V['n'](w)], device=dev) for w in (s, o)), torch.tensor([[V['t'](p)] + [-1] * (G.TT - 1)], device=dev))).item(), 3); print({x: f(*x.split()) for x in ('man ride horse', 'horse ride man', 'man behind fence', 'fence behind man', 'woman hold umbrella')}); q = P.mod.exp()
    for n in ('car', 'banana', 'sky'): v, i = q[V['n'](n)].topk(5); print(n, [(V['m'].words[j], round(x, 3)) for x, j in zip(v.tolist(), i.tolist())])
print('PRIOR DONE', best)
