"""Native 28 x 28 patch states for the mask pointer (reports/2026-12-25_gg_all_directions_plan.md, job 1): CLIP B/16 (448 px, block 11, out/gg/grid/basis.pt) and DINOv2 B/14 (392 px, 128 directions of the first 1,280 photos,
now saved in out/gg/dino/basis.pt).  Photos: the pointer gate's (out/gg/dino/sites.pt rows, same order) + every held-back relation photo (whole.py's test half).
A cache on the node's own disk, rebuilt when missing: <out>/{clip,dino}.npy [R, 784, 128] fp16, rows.pt.      maskfeat.py [out=/tmp/tlimback_gg28]"""
import sys, os, io, time, json, zipfile, pickle, random, numpy as np, torch, torch.nn.functional as F
D = 'data/'; O = sys.argv[1] if len(sys.argv) > 1 else '/tmp/tlimback_gg28'; dev = 'cuda'; sys.path.insert(0, 'out/gg/dino/hub/dinov2'); os.makedirs(O, mode=0o700, exist_ok=True); assert os.stat(O).st_uid == os.getuid()
if os.path.exists(O + '/DONE'): print('have', O); sys.exit()
key = torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False)['key']; imtr = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}; old = torch.load('out/gg/dino/sites.pt', mmap=True); gate = old['rows'].tolist()
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; rel = torch.load('out/gg/probe/data.pt', weights_only=False, mmap=True)['rel']; im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); held = im[:len(im) // 2]
rows = gate + sorted({imtr[meta[i]] for i in held if meta.get(i) in imtr} - set(gate)); R = len(rows); NM = {int(x.rsplit('/', 1)[-1][:-4]): x for x in zipfile.ZipFile(D + 'mscoco/raw/images/train2017.zip').namelist() if x.endswith('.jpg')}; _z = {}; print('photos', R, 'gate', len(gate), 'held-back relation photos', len(held), flush=True)
def work(r):
    from PIL import Image; z = _z.get(os.getpid()) or _z.setdefault(os.getpid(), zipfile.ZipFile(D + 'mscoco/raw/images/train2017.zip')); i = Image.open(io.BytesIO(z.read(NM[int(key[r])]))).convert('RGB'); return np.asarray(i.resize((448, 448), Image.BICUBIC)), np.asarray(i.resize((392, 392), Image.BICUBIC))
if __name__ == '__main__':
    import multiprocessing as mp; pool = mp.get_context('fork').Pool(20); it = pool.imap(work, rows, chunksize=16); import clip; from dinov2.hub.backbones import dinov2_vitb14
    v = clip.load('ViT-B/16', device=dev)[0].visual.eval(); m = dinov2_vitb14(pretrained=False); m.load_state_dict(torch.load('out/gg/dino/dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True)); m = m.to(dev).eval(); T3 = lambda x: torch.tensor(x, device=dev)
    pe = v.positional_embedding.detach().float(); pe = torch.cat([pe[:1], F.interpolate(pe[1:].reshape(1, 14, 14, -1).permute(0, 3, 1, 2), size=(28, 28), mode='bicubic').permute(0, 2, 3, 1).reshape(784, -1)]).half(); C = torch.load('out/gg/grid/basis.pt'); cm, cU = C['mu'].to(dev), C['U'].to(dev)
    @torch.no_grad()
    def ctok(x):
        x = v.conv1(((torch.from_numpy(x).to(dev).float() / 255 - T3([.48145466, .4578275, .40821073])) / T3([.26862954, .26130258, .27577711])).permute(0, 3, 1, 2).half()).flatten(2).permute(0, 2, 1); x = v.ln_pre(torch.cat([v.class_embedding.half().expand(len(x), 1, -1), x], 1) + pe).permute(1, 0, 2)
        for b in v.transformer.resblocks[:-1]: x = b(x)
        return x.permute(1, 0, 2)[:, 1:].float()
    @torch.no_grad()
    def dtok(x):
        with torch.autocast('cuda', dtype=torch.float16): return m.forward_features(((torch.from_numpy(x).to(dev).float() / 255 - T3([.485, .456, .406])) / T3([.229, .224, .225])).permute(0, 3, 1, 2))['x_norm_patchtokens'].float()
    W = {k: np.lib.format.open_memmap(f'{O}/{k}.npy', 'w+', np.float16, (R, 784, 128)) for k in ('clip', 'dino')}; B, hold, p, t0, buf = None, [], 0, time.time(), []
    def put(d, q): W['dino'][q:q + len(d)] = ((d.to(dev) - B[0]) @ B[1]).half().cpu().numpy()
    def flush():
        global B, hold, p
        W['clip'][p:p + len(buf)] = ((ctok(np.stack([b[0] for b in buf])) - cm) @ cU).half().cpu().numpy(); d = dtok(np.stack([b[1] for b in buf]))
        if B is None:
            hold.append((p, d.cpu()))
            if len(hold) == 20:       # the same 1,280 photos as dinofeat.py
                X = torch.cat([h[1] for h in hold]).flatten(0, 1).double(); mu = X.mean(0); w, U = torch.linalg.eigh((X.T @ X) / len(X) - torch.outer(mu, mu)); B = (mu.float().to(dev), U[:, -128:].flip(1).float().to(dev)); print('DINO variance kept %.3f' % (w[-128:].sum() / w.sum()), flush=True)
                if not os.path.exists('out/gg/dino/basis.pt'): torch.save(dict(mu=B[0].cpu(), U=B[1].cpu()), 'out/gg/dino/basis.pt')
                [put(h[1], h[0]) for h in hold]; hold = []
        else: put(d, p)
        p += len(buf)
    for x in it:
        buf.append(x)
        if len(buf) == 64: flush(); buf = []
        if p % 6400 == 0 and not buf: print(p, f'{time.time() - t0:.0f}s', flush=True)
    if buf: flush()
    assert p == R; pool.terminate(); g = torch.load('out/gg/grid/train_0of2.pt', mmap=True); at = {int(r): i for i, r in enumerate(g['rows'].tolist())}; pool2 = lambda t: torch.from_numpy(np.array(t)).float().reshape(14, 2, 14, 2, 128).mean((1, 3)); cs = lambda a, b: F.cosine_similarity(a.flatten(0, 1), b.float().flatten(0, 1), dim=-1).mean().item()
    j = [i for i in range(0, R, 997) if rows[i] in at]; print('agreement with the stored 14 x 14 states: CLIP %.4f' % np.mean([cs(pool2(W['clip'][i]), g['grid'][at[rows[i]]]) for i in j]), 'DINO %.4f' % np.mean([cs(pool2(W['dino'][i]), old['grid'][i]) for i in range(0, len(gate), 997)]))
    [w.flush() for w in W.values()]; print('empty', sum(int((np.abs(np.asarray(w[i:i + 2048])).max((1, 2)) == 0).sum()) for w in W.values() for i in range(0, R, 2048))); torch.save(dict(rows=torch.tensor(rows), gate=len(gate), held=held), O + '/rows.pt'); open(O + '/DONE', 'w').write('ok'); print('MASKFEAT DONE', f'{time.time() - t0:.0f}s')
