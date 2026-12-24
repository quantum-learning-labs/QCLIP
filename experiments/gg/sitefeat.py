"""Site features taken from ONE pass over the whole photo (448 px, CLIP ViT-B/16 tokens after block 11 of 12, pooled inside each detector box): every object is encoded in the context of
the others, unlike the separate crops.  Same detections, order and boxes as gg.sites (top 12 by score).
  sitefeat.py <eval|train> [k n]  -> out/gg/sites16/<split>_<k>of<n>.pt  {rows, feat [r, 12, 768] fp16, glob [r, 768] fp16 (mean of all tokens)}      sitefeat.py merge <split> <n>"""
import sys, os, io, time, json, zipfile, collections, numpy as np, torch, torch.nn.functional as F
D = 'data/'; O = 'out/gg/sites16/'; os.makedirs(O, exist_ok=True); NOBJ = 12; dev = 'cuda'
if sys.argv[1] == 'merge':
    s, n = sys.argv[2], int(sys.argv[3]); P = [torch.load(O + f'{s}_{k}of{n}.pt') for k in range(n)]; r = torch.cat([p['rows'] for p in P]); assert (r.sort().values == torch.arange(len(r))).all()
    o = {}
    for k in ('feat', 'glob'): t = torch.zeros(len(r), *P[0][k].shape[1:], dtype=torch.float16); t[r] = torch.cat([p[k] for p in P]); o[k] = t
    torch.save(o, O + s + '.pt'); print('merged', {k: tuple(v.shape) for k, v in o.items()}); sys.exit()
split = sys.argv[1]; k_, n_ = (int(x) for x in (sys.argv[2:4] or (0, 1))); G = torch.load(D + f'react/graphs_{split}.pt', map_location='cpu', weights_only=False); st, sc, bx = G['obj_start'], G['obj_score'], G['obj_box']; I = len(st) - 1; ds = G['dataset']; key = G['key']
ZP = {'coco_train2017': 'mscoco/raw/images/train2017.zip', 'coco_val2017': 'mscoco/raw/images/val2017.zip', 'aro': 'aro/raw/images.zip', 'svo': 'svo-probes/raw/images.zip', 'winoground': 'winoground/raw/images.zip'}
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
if __name__ == '__main__':
    import multiprocessing as mp; rows = list(range(k_, I, n_)); miss = [r for r in rows if int(key[r]) not in NM[dn(r)]]; assert not miss, miss[:5]
    pool = mp.get_context('fork').Pool(int(os.environ.get('NW', 7))); it = pool.imap(work, rows, chunksize=16); import clip
    m, _ = clip.load('ViT-B/16', device=dev); v = m.visual.eval(); mu = torch.tensor([.48145466, .4578275, .40821073], device=dev); sd = torch.tensor([.26862954, .26130258, .27577711], device=dev)
    pe = v.positional_embedding.detach().float(); g = 28; pe = torch.cat([pe[:1], F.interpolate(pe[1:].reshape(1, 14, 14, -1).permute(0, 3, 1, 2), size=(g, g), mode='bicubic').permute(0, 2, 3, 1).reshape(g * g, -1)]).half()
    @torch.no_grad()
    def tokens(x):
        x = v.conv1(((torch.from_numpy(x).to(dev).float() / 255 - mu) / sd).permute(0, 3, 1, 2).half()).flatten(2).permute(0, 2, 1); B = len(x)
        x = v.ln_pre(torch.cat([v.class_embedding.half().expand(B, 1, -1), x], 1) + pe).permute(1, 0, 2)
        for b in v.transformer.resblocks[:-1]: x = b(x)
        return x.permute(1, 0, 2)[:, 1:].float()                                         # [B, 784, 768]
    e = torch.arange(g, device=dev) / g; ft = torch.zeros(len(rows), NOBJ, 768, dtype=torch.float16); gb = torch.zeros(len(rows), 768, dtype=torch.float16); t0 = time.time(); buf = []
    def flush(p):
        T = tokens(np.stack([b[2] for b in buf])); box = torch.zeros(len(buf), NOBJ, 4); n = []
        for q, (r, (W, H), _) in enumerate(buf):
            a, b = int(st[r]), int(st[r + 1]); o = torch.argsort(sc[a:b], descending=True)[:NOBJ]; n.append(len(o))
            if len(o): box[q, :len(o)] = bx[a:b][o] / torch.tensor([W, H, W, H])
        box = box.clamp(0, 1).to(dev); wx = (torch.minimum(e + 1 / g, box[..., 2:3]) - torch.maximum(e, box[..., 0:1])).clamp(min=0) + 1e-6; wy = (torch.minimum(e + 1 / g, box[..., 3:4]) - torch.maximum(e, box[..., 1:2])).clamp(min=0) + 1e-6
        w = (wy[..., :, None] * wx[..., None, :]).flatten(2); w = w / w.sum(-1, keepdim=True); f = F.normalize(w @ T, dim=-1); f = f * (torch.arange(NOBJ, device=dev)[None] < torch.tensor(n, device=dev)[:, None])[..., None]
        ft[p:p + len(buf)] = f.half().cpu(); gb[p:p + len(buf)] = F.normalize(T.mean(1), dim=-1).half().cpu()
    p = 0
    for r in it:
        assert r[0] == rows[p + len(buf)]; buf.append(r)
        if len(buf) == 64: flush(p); p += 64; buf = []
        if (p + len(buf)) % 8000 == 0 and not buf: print(p, f'{time.time() - t0:.0f}s', flush=True)
    if buf: flush(p)
    print('finite', bool(torch.isfinite(ft).all()), 'empty globals', int((gb.abs().sum(1) == 0).sum())); torch.save(dict(rows=torch.tensor(rows), feat=ft, glob=gb), O + f'{split}_{k_}of{n_}.pt'); print('SITES DONE', f'{time.time() - t0:.0f}s')
