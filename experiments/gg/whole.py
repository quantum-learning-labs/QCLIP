"""Word-free direction on the WHOLE photo (no true boxes given): "s p o" vs "o p s", raw log p(c|i), on the balanced items of balanced.py: per (predicate, noun pair) equally many of each direction, so every rule that
looks at the words only scores exactly .5, also if the photo rescales it.  Where direction is lost, on the items whose two true boxes are both covered by different detector boxes (IoU >= .5):
  free = the model points by itself | forced = pointer fixed to the best-overlapping detector boxes | true = role layer on the true boxes.      whole.py <run>...  -> out/gg/probe/whole_<first run>.json"""
import sys, os, json, pickle, collections, random, torch, torch.nn.functional as F
sys.argv = ['board.py', 'none'] + sys.argv[1:]; sys.path.insert(0, os.path.dirname(__file__)); import board as Bo, gg as G; dev = 'cuda'; D = 'data/'; NEG = -1e4
runs = sys.argv[2:]; KIND = json.loads(open(f'out/gg/runs/{runs[0]}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false')).get('grid', ''); GRID = bool(KIND); CROP = KIND == 'crop';     # all runs of one call read the same site files
st = pickle.load(open(G.ST, 'rb')); V = Bo.vocab(st); LM = json.load(open(f'out/gg/lemmas{G.V2}.json')); art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
P = torch.load('out/gg/probe/data.pt', weights_only=False); rel = [(a, b, art(p), s, o, i) for a, b, p, s, o, i in P['rel']]; pc = collections.Counter(r[2] for r in rel); PV = {w for w, _ in pc.most_common(600)}
im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); ho = set(im[:len(im) // 2]); grp = collections.defaultdict(lambda: ([], []))
for r in rel:
    if r[5] in ho and r[3] != r[4] and r[2] in PV and r[2] not in SYM: k = tuple(sorted(r[3:5])); grp[(r[2], *k)][int(r[3] != k[0])].append(r)
te = []
for g in grp.values(): n = min(map(len, g)); te += [r for h in g for r in random.Random(1).sample(h, n)]
N = lambda w: w if V['n'](w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w; T = lambda p: ' '.join(w if V['t'](w) else LM['p'].get(w, w) for w in p.split())
ok = [r for r in te if V['n'](N(r[3])) and V['n'](N(r[4])) and N(r[3]) != N(r[4]) and any(V['t'](w) for w in T(r[2]).split())]; bal = collections.Counter((r[2], N(r[3]) < N(r[4]), *sorted((N(r[3]), N(r[4])))) for r in ok)
assert all(bal[(p, not d, a, b)] == c for (p, d, a, b), c in bal.items()), 'not balanced'; print('items', len(te), 'all words known', len(ok), 'photos', len({r[5] for r in ok}), flush=True)
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; imtr = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
row = torch.tensor([imtr[meta[r[5]]] for r in ok]); Str = G.load_sites('train', KIND if KIND in ('crop', 'both') else 'win' if GRID else ''); u, inv = torch.unique(row, return_inverse=True); S = {k: Str[k][u].clone() for k in ('feat', 'geom', 'mask', 'glob', 'box') + (('feat32', 'glob32') if KIND == 'both' else ('grid',) if GRID and not CROP else ())}; wh = torch.load('out/gg/reg/imsize.pt', weights_only=False)[u].float()
g = P['G']; tb = lambda j: (lambda q: torch.cat([q[:, :2] - q[:, 2:4] / 2, q[:, :2] + q[:, 2:4] / 2], 1))(g[torch.tensor([r[j] for r in ok])]); bx = (S['box'] if GRID else S['box'] / wh[:, None].repeat(1, 1, 2).clamp(min=1))[inv]; mk = S['mask'][inv]
if GRID: wb = G.windows(); bw = torch.cat([bx, wb.expand(len(bx), -1, -1)], 1); mw = torch.cat([mk, mk.new_ones(len(mk), len(wb))], 1)
def iou(t, bx=bx, mk=mk): lo, hi = torch.maximum(t[:, None, :2], bx[..., :2]), torch.minimum(t[:, None, 2:], bx[..., 2:]); q = (hi - lo).clamp(min=0).prod(-1); ar = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1); return torch.where(mk, q / (ar(t)[:, None] + ar(bx) - q).clamp(min=1e-9), torch.zeros(()))
(va, ja), (vb, jb) = iou(tb(0)).max(1), iou(tb(1)).max(1); cov = (va >= .5) & (vb >= .5) & (ja != jb); print('both objects detected, different boxes: %.3f' % cov.float().mean(), flush=True); DET = ((va, ja), (vb, jb))
if GRID: WIN = (iou(tb(0), bw, mw).max(1), iou(tb(1), bw, mw).max(1)); print('with windows: %.3f' % ((WIN[0][0] >= .5) & (WIN[1][0] >= .5) & (WIN[0][1] != WIN[1][1])).float().mean())
cap = lambda s, p, o: dict(nouns=[s, o], mods=[[], []], frames=[(0, p, 1)]); Cp = [c.to(dev) for c in G.encode_all([cap(N(r[3]), T(r[2]), N(r[4])) for r in ok], V)]; Cn = [c.to(dev) for c in G.encode_all([cap(N(r[4]), T(r[2]), N(r[3])) for r in ok], V)]; io = inv.to(dev); cl = torch.tensor([r[5] for r in ok]); win = lambda d: ((d > 0).float() + .5 * (d == 0).float()).cpu()
XG = torch.cat([P['X'].float(), g[:, :5], torch.ones(len(g), 1)], 1); XT = torch.stack([XG[torch.tensor([r[0] for r in ok])], XG[torch.tensor([r[1] for r in ok])]], 1).to(dev); W, Q = {}, {}
def LL(m, s, C, io, extra=None):   # in chunks: the untruncated sum needs M x M tables per caption
    q = 24 if 'TOPK' in os.environ else 1 << 30; return torch.cat([m.loglik(s, [c[j] for c in C], io[j], extra=None if extra is None else extra[j]) for j in torch.arange(len(io), device=dev).split(q)])
def fix(js, jo, M): e = torch.zeros(len(js), G.K + 1, M, device=dev); [e[:, k].copy_(torch.full((len(js), M), NEG, device=dev).scatter(1, (j + 2)[:, None].to(dev), 0.)) for k, j in ((0, js), (1, jo))]; return e
for run in runs:
    m = Bo.load(run, V); m.photo_only = m.words; (_, ja), (_, jb) = WIN if m.grid == 'win' else DET
    acc = collections.defaultdict(list); J = torch.stack([ja, jb], 1) + 2; order = []
    with torch.no_grad():
        for c in torch.arange(len(u)).split(64):                                               # 64 photos at a time: word tables are photos x sites x words
            s = m.image_state(S, c, dev); s['T'] = m.tables(s['phi']); M = s['phi'].shape[1]; it = ((inv >= c[0]) & (inv <= c[-1])).nonzero().flatten(); g_ = it.to(dev); ic = io[g_] - int(c[0]); order.append(it)
            cp, cn = [x[g_] for x in Cp], [x[g_] for x in Cn]; f1, f2 = fix(ja[it], jb[it], M), fix(jb[it], ja[it], M)
            acc['free'].append((LL(m, s, cp, ic) - LL(m, s, cn, ic)).cpu()); m.photo_only = False; acc['free_full'].append((LL(m, s, cp, ic) - LL(m, s, cn, ic)).cpu()); m.photo_only = m.words; acc['forced'].append((LL(m, s, cp, ic, f1) - LL(m, s, cn, ic, f2)).cpu()); e = m.eta(m.role_state(XT[g_]), cp[3][:, :1])[:, 0]; acc['true'].append((e[:, 0] - e[:, 1]).cpu())
            q = torch.stack([(s['logpi'][ic] + s['T']['n'][ic, :, cp[0][:, k]]).masked_fill(~s['valid'][ic], NEG).softmax(-1).cpu() for k in (0, 1)], 1); Jc = J[it]
            acc['right_box'].append((q.argmax(-1) == Jc).float().mean(1)); acc['p_right'].append(q.gather(2, Jc[..., None]).squeeze(-1).mean(1)); acc['null'].append(q[..., 0].mean(1)); acc['whole'].append(q[..., 1].mean(1))
            acc['contrast'].append((q[:, 0].gather(1, Jc[:, :1]) * q[:, 1].gather(1, Jc[:, 1:]) - q[:, 0].gather(1, Jc[:, 1:]) * q[:, 1].gather(1, Jc[:, :1])).abs().squeeze(1))
    od = torch.cat(order); assert (od.sort().values == torch.arange(len(ok))).all(); acc = {k: torch.empty(len(ok)).index_copy_(0, od, torch.cat(v).float()) for k, v in acc.items()}
    for k in ('free', 'forced', 'true', 'free_full'): W[f'{run}|{k}'] = win(acc[k])
    Q[run] = {k: acc[k][cov].mean().item() for k in ('right_box', 'p_right', 'null', 'whole', 'contrast')}
    print(run, {k.split('|')[1]: (round(W[k].mean().item(), 3), round(W[k][cov].mean().item(), 3)) for k in W if k.startswith(run + '|')}, {k: round(v, 3) for k, v in Q[run].items()}, flush=True)
if not GRID:   # CLIP B/32 control: scored once with the crop runs (the photo-pass files hold no B/32 embedding)
    gl = F.normalize(S['glob'][inv].float(), dim=-1).to(dev); tx = lambda f: Bo.clip_text([f(r) for r in ok]); W['clip|free'] = win((gl * (tx(lambda r: f'a {r[3]} {r[2]} a {r[4]}') - tx(lambda r: f'a {r[4]} {r[2]} a {r[3]}'))).sum(-1)); print('clip', W['clip|free'].mean().item())
json.dump(dict(W={k: v.tolist() for k, v in W.items()}, Q=Q, img=cl.tolist(), cov=cov.tolist(), pred=[r[2] for r in ok]), open(f"out/gg/probe/whole_{runs[0]}{'_k' + os.environ['TOPK'] if 'TOPK' in os.environ else ''}.json", 'w')); print('WHOLE DONE')
