"""SAM regions and 28 x 28 states of the fresh photos, in group.pt's format (cluster; cwd holds out/gg/dino, out/gg/grid, sam-vit-huge)"""
import io, os, sys, time, zipfile, numpy as np, torch, torch.nn.functional as F; from PIL import Image
D = torch.load('fresh2_det.pt'); dev = 'cuda'; W = dict(dev=dev, torch=torch, F=F, sys=sys, np=np, Image=Image); g = open('group.py').read(); exec('@torch.no_grad()\ndef feats' + g.split('@torch.no_grad()\ndef feats')[1].split('def prep')[0], W)
r = open('regs.py').read(); a, b = r.index('def iou('), r.index('def pack('); m = r[r.index('M = SamModel'):r.index('def photo(')].replace("f'{R}/sam-vit-huge'", "'sam-vit-huge'"); R = dict(dev=dev, torch=torch, F=F, np=np, TOP=60); exec('import threading; from transformers import SamModel\n' + m + r[r.index('@torch.no_grad()\ndef regions'):a] + r[a:b], R)
def prep(zp, ids, det):
    z = zipfile.ZipFile(zp); im = [Image.open(io.BytesIO(z.read(f'{i}.jpg'))).convert('RGB') for i in ids]; X = torch.cat([W['feats'](im[k:k + 256]) for k in range(0, len(im), 256)]); sam, t0 = {}, time.time()
    for k, (i, p) in enumerate(zip(ids, im)):
        s = 1024 / max(p.size); q = R['regions'](np.array(p.resize(tuple(int(v * s + .5) for v in p.size), Image.BILINEAR))); sam[i] = torch.zeros(0, 4) if q is None else q[0][R['choose'](q, det[i].to(dev))[0]].cpu()[:38]
        if k % 100 == 99: print(k + 1, f'{(time.time() - t0) / (k + 1):.2f} s/photo', flush=True)
    return X, sam
c = D['ctl']; X, sam = prep('fresh2_ctl.zip', c['ids'], c['det']); e = [((X[:, :, j].float() - c['X'][:, :, j].float()).norm() / c['X'][:, :, j].float().norm()).item() for j in (0, 1)]; f = [(R['iou'](c['sam'][i], sam[i]).max(1).values >= .9).float().mean().item() for i in c['ids'] if len(c['sam'][i])]; print(f'CONTROL states, relative difference clip {e[0]:.4f} dino {e[1]:.4f}; stored SAM regions found again {np.mean(f):.3f}', flush=True); assert max(e) < .02 and np.mean(f) > .95
X, sam = prep('fresh2_photos.zip', D['ids'], D['det']); torch.save(dict(ids=D['ids'], X=X, det=D['det'], sam=sam), 'group_fresh2.pt.tmp'); os.replace('group_fresh2.pt.tmp', 'group_fresh2.pt'); print('FRESH2 PREP DONE regions per photo', np.mean([len(v) for v in sam.values()]))
