"""States of the stored SAM regions (cluster): dis_in.pt + dis_photos.zip -> dis_sam.pt"""
import io, os, sys, zipfile, numpy as np, torch, torch.nn.functional as F; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
D, C = torch.load('dis_in.pt'), torch.load('../comb.pt', mmap=True); n = len(C['X']); pos = D['pos'] % n; q = C['B'][pos][:, :12]; print('detector boxes equal to comb.pt', torch.equal(q[D['dm']], D['det'].clamp(0, 1)[D['dm']])); assert torch.equal(q[D['dm']], D['det'].clamp(0, 1)[D['dm']])
dev, L = 'cuda', 28; W = dict(dev=dev, torch=torch, F=F, sys=sys, np=np, Image=Image); exec('@torch.no_grad()\ndef feats' + open('group.py').read().split('@torch.no_grad()\ndef feats')[1].split('def prep')[0], W); import ast; s = open('mask.py').read(); [exec(ast.get_source_segment(s, x), globals()) for x in ast.parse(s).body if getattr(x, 'name', '') in ('cut', 'profile')]
class Pre:
    def __init__(s, p): s.d = {z: np.asarray(p.resize((z, z), Image.BICUBIC)) for z in (448, 392)}
    def resize(s, z, _): return s.d[z[0]]
def pool(X, B): b = B.to(dev); a, h = profile(b[..., 1] * L, b[..., 3] * L, L), profile(b[..., 0] * L, b[..., 2] * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; return F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), X.to(dev).float()), dim=-1).flatten(2).half().cpu()
import zipfile as zf; z = zf.ZipFile('dis_photos.zip'); out = []
with ThreadPoolExecutor(4) as ex:
    for k in range(0, len(D['coco']), 512):
        im = list(ex.map(Pre, [Image.open(io.BytesIO(z.read(f'{c}.jpg'))).convert('RGB') for c in D['coco'][k:k + 512]])); R = W['feats'](im)
        if k == 0: a, b = pool(R[:128], C['B'][pos[:128]]).float(), C['X'][pos[:128]].float(); v = C['V'][pos[:128]]; e = ((a - b)[v].norm() / b[v].norm()).item(); print(f'states against comb.pt: relative difference {e:.4f}', flush=True); assert e < .02
        for j in torch.arange(len(im)).split(64): out.append(pool(R[j], D['B'][k + j]))
torch.save(dict(pos=pos, X=torch.cat(out), B=D['B'], V=D['V']), 'dis_sam.pt'); print('DIS FEAT DONE', len(pos))
