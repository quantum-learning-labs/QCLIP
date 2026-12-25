"""Every detector box as its OWN picture: box stretched to 224 x 224, CLIP ViT-B/16 tokens after block 11 of 12, mean over the patches.  Same encoder, layer, boxes and order as gridfeat.py (one pass over the whole photo), so the
two differ only in what the encoder saw.  Site 'glob' = the whole photo at 224.
  cropfeat.py <eval|train> <k> <n> -> out/gg/crop16/<split>_<k>of<n>.pt {rows, box [r, 12, 768] fp16, glob [r, 768] fp16, n, mu, C: patch moments of a sample of training crops}
  cropfeat.py basis <n>            -> out/gg/crop16/basis.pt (mean + 128 principal directions of the crop patches, as for the photo pass; CPU)
  cropfeat.py smoke                -> 64 photos, compared with joint.py's crop features on the same kind of input"""
import sys, os, io, time, zipfile, numpy as np, torch, torch.nn.functional as F
D = 'data/'; O = 'out/gg/crop16/'; os.makedirs(O, exist_ok=True); NOBJ = 12; dev = 'cuda'
if sys.argv[1] == 'basis':
    n = int(sys.argv[2]); P = [torch.load(O + f'train_{k}of{n}.pt', mmap=True) for k in range(n)]; N = sum(p['n'] for p in P); mu = sum(p['mu'] for p in P) / N; C = sum(p['C'] for p in P) / N - torch.outer(mu, mu); w, U = torch.linalg.eigh(C)
    torch.save(dict(mu=mu.float(), U=U[:, -128:].flip(1).float()), O + 'basis.pt'); print('patches', N, 'variance kept %.3f' % (w[-128:].sum() / w.sum()), 'BASIS DONE'); sys.exit()
SMOKE = sys.argv[1] == 'smoke'; split = 'eval' if SMOKE else sys.argv[1]; k_, n_ = (0, 1) if SMOKE else (int(x) for x in sys.argv[2:4]); G = torch.load(D + f'react/graphs_{split}.pt', map_location='cpu', weights_only=False); st, sc, bx = G['obj_start'], G['obj_score'], G['obj_box']; I = len(st) - 1; ds = G['dataset']; key = G['key']
ZP = {'coco_train2017': 'mscoco/raw/images/train2017.zip', 'coco_val2017': 'mscoco/raw/images/val2017.zip', 'aro': 'aro/raw/images.zip', 'svo': 'svo-probes/raw/images.zip', 'winoground': 'winoground/raw/images.zip'}
dn = lambda r: ds[r] if not isinstance(ds, str) else ds; NM = {}
for d in sorted({dn(r) for r in range(I)}):
    NM[d] = {}
    for x in zipfile.ZipFile(D + ZP[d]).namelist():
        b = x.rsplit('/', 1)[-1].rsplit('.', 1)[0]
        if b.isdigit() and '__MACOSX' not in x: NM[d][int(b)] = x
_z = {}
def work(r):
    from PIL import Image; d = dn(r)
    if (os.getpid(), d) not in _z: _z[os.getpid(), d] = zipfile.ZipFile(D + ZP[d])
    im = Image.open(io.BytesIO(_z[os.getpid(), d].read(NM[d][int(key[r])]))).convert('RGB'); W, H = im.size; a, b = int(st[r]), int(st[r + 1]); o = torch.argsort(sc[a:b], descending=True)[:NOBJ]; out = [np.asarray(im.resize((224, 224), Image.BICUBIC))]
    for x0, y0, x1, y1 in bx[a:b][o].tolist():
        x0, y0 = min(max(x0, 0), max(W - 2, 0)), min(max(y0, 0), max(H - 2, 0)); x1, y1 = min(max(x1, x0 + 2), W), min(max(y1, y0 + 2), H); out.append(np.asarray(im.resize((224, 224), Image.BICUBIC, box=(x0, y0, x1, y1))))
    return r, np.stack(out)
if __name__ == '__main__':
    import multiprocessing as mp, clip
    rows = list(range(k_, I, n_)); rows = rows[:64] if SMOKE else rows; miss = [r for r in rows if int(key[r]) not in NM[dn(r)]]; assert not miss, miss[:5]
    pool = mp.get_context('fork').Pool(int(os.environ.get('NW', 18))); it = pool.imap(work, rows, chunksize=8); m, _ = clip.load('ViT-B/16', device=dev); v = m.visual.eval(); mu = torch.tensor([.48145466, .4578275, .40821073], device=dev); sd = torch.tensor([.26862954, .26130258, .27577711], device=dev); pe = v.positional_embedding
    @torch.no_grad()
    def tokens(x):
        x = v.conv1(((x.to(dev, non_blocking=True).float() / 255 - mu) / sd).permute(0, 3, 1, 2).half()).flatten(2).permute(0, 2, 1); x = v.ln_pre(torch.cat([v.class_embedding.half().expand(len(x), 1, -1), x], 1) + pe.half()).permute(1, 0, 2)
        for b in v.transformer.resblocks[:-1]: x = b(x)
        return x.permute(1, 0, 2)[:, 1:].float()
    ft = torch.zeros(len(rows), NOBJ, 768, dtype=torch.float16); gb = torch.zeros(len(rows), 768, dtype=torch.float16); N = 0; mu_, C = torch.zeros(768, dtype=torch.double, device=dev), torch.zeros(768, 768, dtype=torch.double, device=dev); t0 = time.time(); buf = []; nb = 0
    def flush(p):
        global N, mu_, C, nb
        x = torch.from_numpy(np.concatenate([b[1] for b in buf])); f = []; nb += 1
        for q in x.split(512):
            T = tokens(q); f.append(T.mean(1))
        if nb % 30 == 1 and split == 'train': t = T.reshape(-1, 768).double(); N += len(t); mu_ += t.sum(0); C += t.T @ t
        f = torch.cat(f).half().cpu(); c = 0
        for q, (r, a) in enumerate(buf): gb[p + q] = f[c]; ft[p + q, :len(a) - 1] = f[c + 1:c + len(a)]; c += len(a)
    p = 0
    for r in it:
        assert r[0] == rows[p + len(buf)]; buf.append(r)
        if len(buf) == 48: flush(p); p += 48; buf = []
        if p % 9600 == 0 and not buf: print(p, len(rows), f'{time.time() - t0:.0f}s', flush=True)
    if buf: flush(p)
    n = (st[1:] - st[:-1]).clamp(max=NOBJ)[torch.tensor(rows)]; filled = (ft.float().abs().sum(-1) > 0).sum(1); print('finite', bool(torch.isfinite(ft).all() and torch.isfinite(gb).all()), 'boxes filled as expected', bool((filled == n).all()), 'largest value', ft.abs().max().item(), f'{time.time() - t0:.0f}s', flush=True)
    if SMOKE: print('photos per second %.0f' % (len(rows) / (time.time() - t0)), 'SMOKE DONE'); sys.exit()
    torch.save(dict(rows=torch.tensor(rows), box=ft, glob=gb, n=N, mu=mu_.cpu(), C=C.cpu()), O + f'{split}_{k_}of{n_}.pt'); print('CROP DONE', split, k_, f'{time.time() - t0:.0f}s')
