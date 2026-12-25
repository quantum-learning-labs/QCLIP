"""DINOv2 ViT-B/14 patch states of one pass over the photo at 392 px (28 x 28 patches, as CLIP B/16 at 448 px), 128 principal directions of its own patches; only the photos of the pointer gate.
-> out/gg/dino/sites.pt {rows, grid [r, 14, 14, 128] fp16 (2 x 2 patch means), box [r, 12, 128] fp16 (mean of the 28 x 28 patches inside each detector box)}"""
import sys, os, io, time, json, zipfile, pickle, numpy as np, torch
D = 'data/'; O = 'out/gg/dino/'; NOBJ = 12; dev = 'cuda'; sys.path.insert(0, O + 'hub/dinov2')
if os.path.exists(O + 'sites.pt'): print('have sites.pt'); sys.exit()
Gt = torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False); st, sc, bx, key = Gt['obj_start'], Gt['obj_score'], Gt['obj_box'], Gt['key']; imtr = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; test = {imtr[meta[i]] for i in json.load(open('out/gg/probe/whole_g2_e30d64_s0.json'))['img']}
rows = sorted(test | {x[0] for x in pickle.load(open('out/gg/reg/regions.pkl', 'rb')) if len(x[1]['nouns']) == 1 and not x[1]['frames']}); NM = {int(x.rsplit('/', 1)[-1][:-4]): x for x in zipfile.ZipFile(D + 'mscoco/raw/images/train2017.zip').namelist() if x.endswith('.jpg')}; _z = {}
def work(r):
    from PIL import Image; z = _z.get(os.getpid()) or _z.setdefault(os.getpid(), zipfile.ZipFile(D + 'mscoco/raw/images/train2017.zip')); im = Image.open(io.BytesIO(z.read(NM[int(key[r])]))).convert('RGB'); return r, im.size, np.asarray(im.resize((392, 392), Image.BICUBIC))
if __name__ == '__main__':
    import multiprocessing as mp; pool = mp.get_context('fork').Pool(18); it = pool.imap(work, rows, chunksize=16); from dinov2.hub.backbones import dinov2_vitb14
    m = dinov2_vitb14(pretrained=False); print(m.load_state_dict(torch.load(O + 'dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True))); m = m.to(dev).eval(); mu, sd = torch.tensor([.485, .456, .406], device=dev), torch.tensor([.229, .224, .225], device=dev)
    @torch.no_grad()
    def tokens(buf):
        x = ((torch.from_numpy(np.stack([b[2] for b in buf])).to(dev).float() / 255 - mu) / sd).permute(0, 3, 1, 2)
        with torch.autocast('cuda', dtype=torch.float16): return m.forward_features(x)['x_norm_patchtokens'].float()
    R = len(rows); gr, ft = torch.zeros(R, 14, 14, 128, dtype=torch.float16), torch.zeros(R, NOBJ, 128, dtype=torch.float16); e = torch.arange(28, device=dev) / 28; t0 = time.time(); buf, hold, B = [], [], None; p = 0
    def put(T, q, p):
        T = (T - B[0]) @ B[1]; gr[p:p + len(q)] = T.reshape(-1, 14, 2, 14, 2, 128).mean((2, 4)).half().cpu(); box = torch.zeros(len(q), NOBJ, 4); n = []
        for k, (r, (W, H), _) in enumerate(q):
            a, b = int(st[r]), int(st[r + 1]); o = torch.argsort(sc[a:b], descending=True)[:NOBJ]; n.append(len(o))
            if len(o): box[k, :len(o)] = bx[a:b][o] / torch.tensor([W, H, W, H])
        box = box.clamp(0, 1).to(dev); ov = lambda lo, hi: (torch.minimum(e + 1 / 28, hi[..., None]) - torch.maximum(e, lo[..., None])).clamp(min=0) + 1e-6; w = (ov(box[..., 1], box[..., 3])[..., :, None] * ov(box[..., 0], box[..., 2])[..., None, :]).flatten(2)
        ft[p:p + len(q)] = (((w / w.sum(-1, keepdim=True)) @ T) * (torch.arange(NOBJ, device=dev)[None] < torch.tensor(n, device=dev)[:, None])[..., None]).half().cpu()
    def flush(last=False):
        global B, hold, p
        q = [(r, s, None) for r, s, _ in buf]
        if B is None:                                                                       # directions from the first 1,280 photos of the sorted list
            hold.append((tokens(buf).cpu(), q))
            if len(hold) < 20 and not last: return
            X = torch.cat([h[0] for h in hold]).flatten(0, 1).double(); mu_ = X.mean(0); w, U = torch.linalg.eigh((X.T @ X) / len(X) - torch.outer(mu_, mu_)); B = (mu_.float().to(dev), U[:, -128:].flip(1).float().to(dev)); print('variance kept %.3f' % (w[-128:].sum() / w.sum()), f'{time.time() - t0:.0f}s', flush=True)
            for T, h in hold: put(T.to(dev), h, p); p += len(h)
            hold = []
        else: put(tokens(buf), q, p); p += len(q)
    for r in it:
        buf.append(r)
        if len(buf) == 64: flush(); buf = []
    if buf: flush(True)
    assert p == R; print('photos', R, 'finite', bool(torch.isfinite(gr).all() and torch.isfinite(ft).all()), 'empty', int((gr.float().abs().sum((1, 2, 3)) == 0).sum()), f'{time.time() - t0:.0f}s'); torch.save(dict(rows=torch.tensor(rows), grid=gr, box=ft), O + 'sites.pt'); pool.terminate(); print('DINO DONE')
