"""1 frozen encoder = stored features (gridfeat.py) on the original photos, 2 same log-likelihood in a trained window model; 3 with trained blocks: same output at the start,
gradient in the trained blocks and the projection only.      test_enc.py <gg run dir>"""
import sys, os, io, json, zipfile, collections, pickle, numpy as np, torch, torch.nn.functional as F
sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), '../gg')]
import gg as G, train as T
from encoder import PhotoEncoder
from photos import Photos, ZP
from PIL import Image
D = 'data/'; dev = 'cuda'; ph = Photos('train'); BS = torch.load('out/gg/grid/basis.pt'); P0 = torch.load('out/gg/grid/train_0of2.pt', mmap=True); at = {int(r): k for k, r in enumerate(P0['rows'])}
rows = torch.tensor([r for r in torch.randperm(ph.n, generator=torch.Generator().manual_seed(1)).tolist() if r in at][:96]); k = torch.tensor([at[int(r)] for r in rows]); B = T.boxes('train'); key = torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False)['key']
z = zipfile.ZipFile(D + ZP['coco_train2017']); raw = torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(z.read(f'train2017/{int(key[r]):012d}.jpg'))).convert('RGB').resize((448, 448), Image.BICUBIC)) for r in rows.tolist()])).to(dev)
jpg = ph.get(ph.submit(rows)).to(dev); assert (jpg == raw).all(); print('loader = direct read'); e0 = PhotoEncoder(BS, 0, False).to(dev); e4 = PhotoEncoder(BS, 4).to(dev); bx, mk = B['box'][rows].to(dev), B['mask'][rows].to(dev); S0 = {f: P0[{'feat': 'box'}.get(f, f)][k].to(dev).float() for f in ('grid', 'feat', 'glob')}
cos = lambda a, b, f: (F.cosine_similarity(a[f], b[f], dim=-1)[mk] if f == 'feat' else F.cosine_similarity(a[f], b[f], dim=-1)).flatten()
with torch.no_grad(): R, J, E = e0(raw, bx, mk), e0(jpg, bx, mk), e4(jpg, bx, mk)
for n, s in (('frozen encoder', R),): print(n, {f: 'cosine mean %.4f min %.4f' % (cos(s, S0, f).mean(), cos(s, S0, f).min()) for f in S0})
assert min(cos(R, S0, f).mean() for f in S0) > .999; assert max((J[f] - E[f]).abs().max() for f in J) < 1e-3; print('4 trained blocks at the start = frozen encoder')
st = pickle.load(open(G.ST, 'rb')); c = [collections.Counter() for _ in 'nmt']
for ss in st['train']:
    for s in ss: c[0].update(s['nouns']); c[1].update(w for ms in s['mods'] for w in ms); c[2].update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(c[0], 3000), 'm': G.Vocab(c[1], 2000), 't': G.Vocab(c[2], 2000)}; m = G.GG(V, 'gg', d=64, geo=True, grid='win').to(dev); m.load_state_dict(torch.load(sys.argv[1] + '/best.pt', map_location=dev)); m.eval()
im = {int(a): int(b) for a, b in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}; pos = {r: q for q, r in enumerate(rows.tolist())}; caps = [(s, pos[im[int(i)]]) for i, s5 in zip(pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb'))['image_id'], st['train']) if im.get(int(i)) in pos for s in s5]
C = [x.to(dev) for x in G.encode_all([s for s, _ in caps], V)]; io_ = torch.tensor([q for _, q in caps], device=dev)
def ll(s): s = dict(s, geom=B['geom'][rows].to(dev), mask=mk); return m.loglik(m.image_state(s, torch.arange(len(rows), device=dev), dev), C, io_)
with torch.no_grad(): a, b = ll(S0), ll(R); wrong = ll({f: v.roll(1, 0) for f, v in R.items()})
print('captions', len(caps), 'log p stored %.4f | encoder %.4f | wrong photo %.4f; mean |difference| to stored %.4f' % (a.mean(), b.mean(), wrong.mean(), (a - b).abs().mean())); assert (a - b).abs().mean() < .02
(-ll(e4(jpg[:32].repeat(3, 1, 1, 1), bx, mk)).mean()).backward(); assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in list(e4.hi.parameters()) + list(e4.proj.parameters())) and all(p.grad is None for p in list(e4.lo.parameters()) + [e4.pe, e4.cls]); print('gradients only where wanted\nTEST ENC OK')
# how much do outlier patches rule the window states?  (stored features, 2,000 photos)
W = m.win_w; g = P0['grid'][:2000].float().flatten(1, 2).to(dev); n = g.norm(dim=-1); med = n.median(); big = n > 4 * med
wn = W[None] * n[:, None]; top = (wn.max(-1).values / wn.sum(-1)); u = lambda x: F.normalize(torch.einsum('wp,ipd->iwd', W, x), dim=-1); c_ = (u(g) * u(F.normalize(g, dim=-1))).sum(-1)
print('patch states: median size %.1f, share above 4x median %.4f, photos with one %.3f | windows holding one %.3f, windows where one patch has over half the total size %.3f | cosine of the window state with / without equal-size patches: mean %.3f, windows holding an outlier %.3f' % (med, big.float().mean(), big.any(1).float().mean(), ((W > 0).float() @ big.float().T > 0).float().mean(), (top > .5).float().mean(), c_.mean(), c_[((W > 0).float() @ big.float().T > 0).T].mean()))
