"""Every SAM region left by the overlap filter, in regs.py's order (cwd holds sam-vit-huge, regs.py, allsam_in.pt, allsam_photos.zip)"""
import io, os, time, zipfile, numpy as np, torch, torch.nn.functional as F; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
D = torch.load('allsam2_in.pt'); dev = 'cuda'; r = open('regs.py').read(); a, b = r.index('def iou('), r.index('def pack('); m = r[r.index('M = SamModel'):r.index('def photo(')].replace("f'{R}/sam-vit-huge'", "'sam-vit-huge'"); R = dict(dev=dev, torch=torch, F=F, np=np, TOP=400); exec('import threading; from transformers import SamModel\n' + m + r[r.index('@torch.no_grad()\ndef regions'):a] + r[a:b], R)
z = zipfile.ZipFile('fresh2_photos.zip'); f = 'allsam2_part.pt'; sam = torch.load(f) if os.path.exists(f) else {}; t0, n0 = time.time(), len(sam); todo = [i for i in sorted(D['ids'], key=lambda i: i not in D['sam38']) if i not in sam]; same = []
def photo(i): p = Image.open(io.BytesIO(z.read(f'{i}.jpg'))).convert('RGB'); s = 1024 / max(p.size); return np.array(p.resize(tuple(int(v * s + .5) for v in p.size), Image.BILINEAR))
for i in todo:
    q = R['regions'](photo(i)); sam[i] = torch.zeros(0, 4) if q is None else q[0][R['choose'](q, D['det'][i].to(dev))[0]].cpu(); k = len(sam) - n0
    if i in D['sam38'] and len(D['sam38'][i]): same.append((R['iou'](D['sam38'][i], sam[i][:38]).max(1).values >= .9).float().mean().item())
    if k == 16: print(f'CONTROL first 38 against the stored ones: found again {np.mean(same):.3f}, {(time.time() - t0) / k:.2f} s/photo', flush=True); assert np.mean(same) > .95
    if k % 200 == 0: torch.save(sam, f + '.tmp'); os.replace(f + '.tmp', f); print(len(sam), f'{(time.time() - t0) / k:.2f} s/photo', flush=True)
torch.save(sam, 'allsam2.pt'); print('ALLSAM DONE', len(sam), 'regions per photo', np.mean([len(v) for v in sam.values()]), 'same', np.mean(same))
