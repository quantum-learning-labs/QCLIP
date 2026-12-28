"""SAM regions for the pointer test: the setting chosen in cover.py (loose filter, overlap .7, ranked by votes, 12 detector boxes first), top 60 per photo.
  regs.py <out dir> <sam dir> [limit]   -> <out>/part_<k>.pt (500 photos each, finished parts are skipped): row -> box [n, 4] (image fractions), occ [n, 28, 28] uint8 (share of each patch of the photo inside the mask, 0..255), votes, iou, stab, masks (zlib, packed 256 x 256)
Photos: 9,500 training + 500 held-out photos of mask.py's fixed lists, + the 831 test photos."""
import sys, os, io, time, zlib, zipfile, threading, collections, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor; from PIL import Image; from transformers import SamModel
O, R = sys.argv[1:3]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else None; os.makedirs(O, exist_ok=True); dev = 'cuda'; GGD = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; TOP = 60
D = torch.load(GGD + 'out/gg/mask/items.pt', weights_only=False); test = sorted(set(D['old']['row'].tolist())); rows = test + D['held'][:500] + D['train'][:9500]; assert len(set(rows)) == len(rows) == 10000 + len(test); rows = sorted(set(D['select']['row'].tolist())) if os.environ.get('SET') == 'select' else rows; coco = {int(r): int(c) for c, r in torch.load(GGD + 'data/react/img_coco_train2017.pt', weights_only=False).items()}
M = SamModel.from_pretrained(f'{R}/sam-vit-huge').to(dev).eval(); loc = threading.local(); mu, sd = torch.tensor([123.675, 116.28, 103.53], device=dev), torch.tensor([58.395, 57.12, 57.375], device=dev); e = (torch.arange(32, device=dev) + .5) / 32; GR = torch.stack(torch.meshgrid(e, e, indexing='xy'), -1).reshape(-1, 2)
def photo(r):
    if not hasattr(loc, 'z'): loc.z = zipfile.ZipFile(GGD + 'data/mscoco/raw/images/train2017.zip')
    p = Image.open(io.BytesIO(loc.z.read(f'train2017/{coco[r]:012d}.jpg'))).convert('RGB'); s = 1024 / max(p.size); w, h = (int(v * s + .5) for v in p.size); return r, np.array(p.resize((w, h), Image.BILINEAR))
@torch.no_grad()
def regions(x):                                                                             # as sam.py
    h, w = x.shape[:2]; x = F.pad(((torch.from_numpy(x).to(dev).float() - mu) / sd).permute(2, 0, 1)[None], (0, 1024 - w, 0, 1024 - h))
    with torch.autocast('cuda', torch.float16): E = M.get_image_embeddings(x)
    E = E.float(); out = []; wh = torch.tensor([w, h], device=dev).float()
    for q in (GR * wh).split(128):
        o = M(image_embeddings=E, input_points=q[None, :, None], multimask_output=True); m, s_ = o.pred_masks[0].flatten(0, 1).float(), o.iou_scores[0].flatten().float(); k = s_ > .7; m, s_ = m[k], s_[k]
        for a, b in zip(m.split(64), s_.split(64)):
            if not len(a): continue
            L = F.interpolate(a[:, None], (1024, 1024), mode='bilinear', align_corners=False)[:, 0, :h, :w]; st = (L > 1).sum((1, 2)) / (L > -1).sum((1, 2)).clamp(min=1); B = L > 0; ok = (st > .85) & B.flatten(1).any(1); cx, cy = B.any(1), B.any(2)
            f = lambda c: (c.int().argmax(1), c.shape[1] - c.flip(1).int().argmax(1)); (x0, x1), (y0, y1) = f(cx), f(cy); out.append((torch.stack([x0 / w, y0 / h, x1 / w, y1 / h], 1)[ok], b[ok], st[ok], a[ok]))
    return [torch.cat(t) for t in zip(*out)] if out else None
def iou(a, b): q = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1); ar = lambda z: (z[:, 2:] - z[:, :2]).clamp(min=0).prod(-1); return q / (ar(a)[:, None] + ar(b)[None] - q).clamp(min=1e-9)
def choose(r, det):
    b, s = r[0], r[1]; q = iou(b, b); v = (q >= .8).sum(1); o = np.argsort(-(v.cpu().numpy().astype(float) + s.cpu().numpy()), kind='stable'); near = (q >= .7).cpu().numpy(); dead = (iou(b, det) >= .7).any(1).cpu().numpy() if len(det) else np.zeros(len(b), bool); kp = []
    for i in o:
        if dead[i]: continue
        kp.append(int(i)); dead |= near[i]
        if len(kp) == TOP: break
    return torch.tensor(kp, dtype=torch.long, device=dev), v
def pack(r, det, shape):
    k, v = choose(r, det); L = r[3][k]; h, w = shape
    if len(k): m = F.interpolate(L[:, None], (1024, 1024), mode='bilinear', align_corners=False)[:, :, :h, :w].gt(0).float(); occ = F.interpolate(m, (28, 28), mode='area')[:, 0].mul(255).round().byte().cpu()     # the photo pass squashes the photo to a square: 28 x 28 cells of the photo itself
    else: occ = torch.zeros(0, 28, 28, dtype=torch.uint8)
    return dict(box=r[0][k].cpu(), occ=occ, votes=v[k].cpu(), iou=r[1][k].cpu(), stab=r[2][k].cpu(), masks=zlib.compress(np.packbits((L > 0).cpu().numpy()).tobytes(), 3))
def stream(rs, n=24):
    with ThreadPoolExecutor(6) as P:
        q = collections.deque(); it = iter(rs)
        for r in it:
            q.append(P.submit(photo, r))
            if len(q) >= n: yield q.popleft().result()
        while q: yield q.popleft().result()
det = lambda r: D['det']['box'][r][D['det']['mask'][r]].to(dev).float()
if lim:                                                                                    # same regions as the coverage test?
    I, G = torch.load(R + '/items.pt', weights_only=False), torch.load(R + '/reg_huge.pt', weights_only=False); at = {c: i for i, c in enumerate(I['test']['coco'].tolist())}; t0 = time.time()
    for r, x in stream(rows[:lim]):
        z = regions(x); g = G[coco[r]]; k, v = choose(z, det(r)); k2, _ = choose([g['box'].to(dev), g['iou'].to(dev)], I['test']['det'][at[coco[r]]][I['test']['dmask'][at[coco[r]]]].to(dev)); n = min(38, len(k), len(k2)); p = pack(z, det(r), x.shape[:2]); a = p['occ'].float().mean((1, 2)) / 255; ba = (p['box'][:, 2:] - p['box'][:, :2]).prod(1)
        print(f"{r}: loose {len(z[0])} / stored {len(g['box'])}; of the top {n}, stored ones found again at IoU .9: {(iou(g['box'].to(dev)[k2[:n]], z[0][k[:n]]).max(1).values >= .9).float().mean():.3f}; mask area <= box area {bool((a <= ba + .02).all())}, median fill {(a / ba).median():.2f}", flush=True)
    print(f'CHECK DONE {(time.time() - t0) / lim:.2f} s/photo'); sys.exit()
t0, n0 = time.time(), 0
for c in range(0, len(rows), 500):
    f = f'{O}/part_{c // 500:02d}.pt'
    if os.path.exists(f): continue
    out = {}
    for r, x in stream(rows[c:c + 500]): z = regions(x); out[r] = None if z is None else pack(z, det(r), x.shape[:2])
    torch.save(out, f + '.tmp'); os.replace(f + '.tmp', f); n0 += len(out); print(f'part {c // 500} {n0} photos {(time.time() - t0) / n0:.2f} s/photo, no region {sum(v is None for v in out.values())}, kept {np.mean([len(v["box"]) for v in out.values() if v]):.1f}', flush=True)
print('REGS DONE', f'{time.time() - t0:.0f}s')
