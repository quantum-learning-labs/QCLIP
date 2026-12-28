"""Fresh-photo confirmation (2026-12-28_joint_pointer.md): saved models scored once on mask.py's 4,000 SELECT photos.  confirm.py <regs_sel> <joint out> confirm"""
import os, sys, json, glob, pickle, collections, torch, torch.nn.functional as F
import joint as Jn; from joint import K, ptr, dev, L
import gg as G
O = ptr.OUT; D = ptr.data(); it = D['select']; d0 = torch.load(Jn.DATA); st = pickle.load(open(G.ST, 'rb')); ct = collections.Counter()
for ss in st['train']:
    for s in ss: ct.update(t for _, p, _ in s['frames'] for t in p.split())
Vt = G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); assert len(Vt) == d0['nt']
def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.lower().split() if w not in ('the', 'a', 'an')][:4]; return t + [-1] * (4 - len(t))
ph = ptr.Photos(D, 'sam'); rows = torch.tensor(sorted(set(it['row'].tolist()))); X, B, V = [], [], []
for q in rows.split(128):
    raw, (b, v, _) = ph.load(q); raw, b, v = raw.to(dev).float(), b.to(dev), v.to(dev); a, h = K.profile(b[..., 1], b[..., 3], L), K.profile(b[..., 0], b[..., 2], L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), raw), dim=-1).flatten(2).half()); B.append(b / L); V.append(v)
at = torch.full((int(rows.max()) + 1,), -1); at[rows] = torch.arange(len(rows)); d = dict(X=torch.cat(X), B=torch.cat(B), V=torch.cat(V)); t = {k: v.to(dev) for k, v in dict(i=at[it['row']], noun=it['noun'], pred=torch.tensor([tok(p) for p in it['pred']]), box=it['box']).items()}
y1, y2 = Jn.right(d['B'][t['i']], d['V'][t['i']], t['box']); cov = (y1.any(1) & y2.any(1)).float().mean().item(); R = {}
for a in ('I', 'C', 'J', 'Jx'):
    R[a] = []
    for s in range(3): M = Jn.Joint(d0['nn'], d0['nt'], a).to(dev); M.load_state_dict(torch.load(f'{O}/{a}_s{s}.pt', map_location=dev)['model']); R[a].append(Jn.test(M.eval(), d, t))
R['F'] = []
for s in range(3): M = ptr.Pointer(D['nouns'], 'sam').to(dev); M.load_state_dict(torch.load(f'{os.path.dirname(O)}/ptr/sam_s{s}.pt', weights_only=False, map_location=dev)['model']); r = K.evaluate(K.model_score(M.eval(), ph), it)['best']; R['F'].append({k: r[k].float() for k in ('one', 'both')})
R['GD'] = [{k: torch.load(f'{K.OUT}GD_s{s}.pt', weights_only=False)['select']['best'][k].float() for k in ('one', 'both')} for s in range(3)]
once = it['once']; n = len(once); J = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(0)); m = lambda a, k: torch.stack([r[k] for r in R[a]]).mean(0)
def ci(x): q = torch.cat([x[j].mean(1) for j in J.split(500)]).quantile(torch.tensor([.025, .975])); return x.mean().item(), q[0].item(), q[1].item()
sh = lambda c: '%+.3f [%+.3f, %+.3f]' % c
print(f'CONFIRM {n} items, one per photo; both objects have a region {cov:.3f}; names once {once.float().mean():.3f}')
for a in ('GD', 'F', 'I', 'C', 'J', 'Jx'): print(f"{a:3s} one {m(a, 'one').mean():.3f} both {m(a, 'both').mean():.3f} (seeds {' '.join('%.3f' % r['both'].mean() for r in R[a])}) | names once {m(a, 'both')[once].mean():.3f} repeated {m(a, 'both')[~once].mean():.3f}")
for a, b, need, tag in (('I', 'GD', .1, 'A'), ('I', 'F', .03, 'B'), ('J', 'C', .03, 'C'), ('J', 'I', None, ''), ('C', 'I', None, ''), ('J', 'Jx', None, ''), ('F', 'GD', None, '')):
    x = m(a, 'both') - m(b, 'both'); c = ci(x); print(f'  {a} - {b}: both {sh(c)} | names once {sh((x[once].mean().item(), 0, 0))[:6]} repeated {sh((x[~once].mean().item(), 0, 0))[:6]}' + (f' <- MARK {tag}, needs +{need} and lower limit > 0: {"PASS" if c[0] >= need and c[1] > 0 else "MISS"}' if need else ''))
for a, b in (('J', 'C'), ('J', 'I')): print(f"  {a} - {b}, two different regions forced: {sh(ci(m(a, 'bothdiff') - m(b, 'bothdiff')))}")
torch.save(R, O + '/confirm.pt'); print('CONFIRM DONE')
