"""Patch states of ONE pass over the whole photo (448 px, CLIP ViT-B/16 tokens after block 11 of 12), projected to 128 principal directions: the position register for detector-free window sites.  A region's state is
the mean of the patch states inside it (window or detector box), normalised by the model.  Same images, detections, order and boxes as gg.sites (top 12 by score).
  gridfeat.py basis                -> out/gg/grid/basis.pt (mean + 128 directions from 2,000 training photos)
  gridfeat.py <eval|train> <k> <n> -> out/gg/grid/<split>_<k>of<n>.pt {rows, grid [r, 14, 14, 128] fp16 (2 x 2 patch means), box [r, 12, 128] fp16 (detector boxes, from the 28 x 28 patches), glob [r, 128]}
  gridfeat.py size <eval|train>    -> out/gg/grid/size_<split>.pt [I, 2] pixel width, height (from the file headers)
  gridfeat.py merge <split> <n>"""
import sys, os, io, time, json, zipfile, collections, numpy as np, torch, torch.nn.functional as F
D = 'data/'; O = 'out/gg/grid/'; os.makedirs(O, exist_ok=True); NOBJ = 12; dev = 'cuda'
if sys.argv[1] == 'merge':
    s, n = sys.argv[2], int(sys.argv[3]); P = [torch.load(O + f'{s}_{k}of{n}.pt') for k in range(n)]; r = torch.cat([p['rows'] for p in P]); assert (r.sort().values == torch.arange(len(r))).all()
    o = {}
    for k in ('grid', 'box', 'glob'): t = torch.zeros(len(r), *P[0][k].shape[1:], dtype=torch.float16); t[r] = torch.cat([p[k] for p in P]); o[k] = t
    torch.save(o, O + s + '.pt'); print('merged', {k: tuple(v.shape) for k, v in o.items()}); sys.exit()
BASIS = sys.argv[1] == 'basis'; SIZE = sys.argv[1] == 'size'; split = 'train' if BASIS else sys.argv[2] if SIZE else sys.argv[1]; k_, n_ = (0, 1) if BASIS or SIZE else (int(x) for x in sys.argv[2:4]); G = torch.load(D + f'react/graphs_{split}.pt', map_location='cpu', weights_only=False); st, sc, bx = G['obj_start'], G['obj_score'], G['obj_box']; I = len(st) - 1; ds = G['dataset']; key = G['key']
ZP = {'coco_train2017': 'mscoco/raw/images/train2017.zip', 'coco_val2017': 'mscoco/raw/images/val2017.zip', 'aro': 'aro/raw/images.zip', 'svo': 'svo-probes/raw/images.zip', 'winoground': 'winoground/raw/images.zip', 'vgx': 'vg/natural_pairs.zip'}
dn = lambda r: ds[r] if not isinstance(ds, str) else ds; names = sorted({dn(r) for r in range(I)}); print('datasets', names, 'images', I, flush=True); NM = {}
for d in names:
    NM[d] = {}
    for x in zipfile.ZipFile(D + ZP[d]).namelist():
        b = x.rsplit('/', 1)[-1].rsplit('.', 1)[0]
        if b.isdigit() and '__MACOSX' not in x: NM[d][int(b)] = x
_z = {}
def work(r):
    from PIL import Image; d = dn(r)
    if (os.getpid(), d) not in _z: _z[os.getpid(), d] = zipfile.ZipFile(D + ZP[d])
    im = Image.open(io.BytesIO(_z[os.getpid(), d].read(NM[d][int(key[r])]))).convert('RGB'); return r, im.size, np.asarray(im.resize((448, 448), Image.BICUBIC))
def size(r):
    from PIL import Image; d = dn(r)
    if (os.getpid(), d) not in _z: _z[os.getpid(), d] = zipfile.ZipFile(D + ZP[d])
    return Image.open(io.BytesIO(_z[os.getpid(), d].read(NM[d][int(key[r])]))).size
if SIZE:
    import multiprocessing as mp; Z = torch.tensor(mp.get_context('fork').Pool(int(os.environ.get('NW', 7))).map(size, range(I), chunksize=64)); torch.save(Z, O + f'size_{split}.pt'); mx = torch.tensor([bx[int(a):int(b)][:, 2:].max(0).values.tolist() if b > a else [0, 0] for a, b in zip(st[:-1], st[1:])]); print('SIZE DONE', Z[:3].tolist(), 'boxes beyond the image by > 2 px:', int(((mx - Z) > 2).any(1).sum())); sys.exit()
if __name__ == '__main__':
    import multiprocessing as mp; rows = torch.randperm(I, generator=torch.Generator().manual_seed(0))[:2000].tolist() if BASIS else list(range(k_, I, n_)); miss = [r for r in rows if int(key[r]) not in NM[dn(r)]]; assert not miss, miss[:5]
    pool = mp.get_context('fork').Pool(int(os.environ.get('NW', 7))); it = pool.imap(work, rows, chunksize=16); import clip
    m, _ = clip.load('ViT-B/16', device=dev); v = m.visual.eval(); mu = torch.tensor([.48145466, .4578275, .40821073], device=dev); sd = torch.tensor([.26862954, .26130258, .27577711], device=dev)
    pe = v.positional_embedding.detach().float(); g = 28; pe = torch.cat([pe[:1], F.interpolate(pe[1:].reshape(1, 14, 14, -1).permute(0, 3, 1, 2), size=(g, g), mode='bicubic').permute(0, 2, 3, 1).reshape(g * g, -1)]).half()
    @torch.no_grad()
    def tokens(x):
        x = v.conv1(((torch.from_numpy(x).to(dev).float() / 255 - mu) / sd).permute(0, 3, 1, 2).half()).flatten(2).permute(0, 2, 1); B = len(x)
        x = v.ln_pre(torch.cat([v.class_embedding.half().expand(B, 1, -1), x], 1) + pe).permute(1, 0, 2)
        for b in v.transformer.resblocks[:-1]: x = b(x)
        return x.permute(1, 0, 2)[:, 1:].float()                                         # [B, 784, 768]
    if BASIS:
        n = 0; mu_, C = torch.zeros(768, dtype=torch.double, device=dev), torch.zeros(768, 768, dtype=torch.double, device=dev); buf = []
        for k, r in enumerate(it):
            buf.append(r[2])
            if len(buf) == 50: T = tokens(np.stack(buf)).reshape(-1, 768).double(); n += len(T); mu_ += T.sum(0); C += T.T @ T; buf = []
        mu_ /= n; w, U = torch.linalg.eigh((C / n - torch.outer(mu_, mu_)).cpu()); torch.save(dict(mu=mu_.float().cpu(), U=U[:, -128:].flip(1).float()), O + 'basis.pt'); print('patches', n, 'variance kept %.3f' % (w[-128:].sum() / w.sum()), 'BASIS DONE'); pool.terminate(); sys.exit()
    BS = torch.load(O + 'basis.pt'); bm, bU = BS['mu'].to(dev), BS['U'].to(dev)
    e = torch.arange(g, device=dev) / g; ft = torch.zeros(len(rows), NOBJ, 128, dtype=torch.float16); gb = torch.zeros(len(rows), 128, dtype=torch.float16); gr = torch.zeros(len(rows), 14, 14, 128, dtype=torch.float16); t0 = time.time(); buf = []
    def flush(p):
        T = (tokens(np.stack([b[2] for b in buf])) - bm) @ bU; gr[p:p + len(buf)] = T.reshape(-1, 14, 2, 14, 2, 128).mean((2, 4)).half().cpu(); box = torch.zeros(len(buf), NOBJ, 4); n = []
        for q, (r, (W, H), _) in enumerate(buf):
            a, b = int(st[r]), int(st[r + 1]); o = torch.argsort(sc[a:b], descending=True)[:NOBJ]; n.append(len(o))
            if len(o): box[q, :len(o)] = bx[a:b][o] / torch.tensor([W, H, W, H])
        box = box.clamp(0, 1).to(dev); wx = (torch.minimum(e + 1 / g, box[..., 2:3]) - torch.maximum(e, box[..., 0:1])).clamp(min=0) + 1e-6; wy = (torch.minimum(e + 1 / g, box[..., 3:4]) - torch.maximum(e, box[..., 1:2])).clamp(min=0) + 1e-6
        w = (wy[..., :, None] * wx[..., None, :]).flatten(2); w = w / w.sum(-1, keepdim=True); f = w @ T; f = f * (torch.arange(NOBJ, device=dev)[None] < torch.tensor(n, device=dev)[:, None])[..., None]
        ft[p:p + len(buf)] = f.half().cpu(); gb[p:p + len(buf)] = T.mean(1).half().cpu()
    p = 0
    for r in it:
        assert r[0] == rows[p + len(buf)]; buf.append(r)
        if len(buf) == 64: flush(p); p += 64; buf = []
        if (p + len(buf)) % 8000 == 0 and not buf: print(p, f'{time.time() - t0:.0f}s', flush=True)
    if buf: flush(p)
    print('finite', bool(torch.isfinite(ft).all() and torch.isfinite(gr).all()), 'empty globals', int((gb.abs().sum(1) == 0).sum())); torch.save(dict(rows=torch.tensor(rows), grid=gr, box=ft, glob=gb), O + f'{split}_{k_}of{n_}.pt'); print('GRID DONE', f'{time.time() - t0:.0f}s')
