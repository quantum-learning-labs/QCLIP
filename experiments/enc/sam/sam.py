"""Class-free regions: SAM on a 32 x 32 grid of points, one photo at a time.  sam.py <dir> <huge|base> [limit]  -> <dir>/reg_<model>.pt: per COCO id boxes (image fractions), predicted IoU, stability, area for a LOOSE set
(pred IoU > .7, stability > .85), and packed 256 x 256 masks of the default set (.88 / .95, box overlap .7)."""
import sys, io, time, zlib, zipfile, numpy as np, torch, torch.nn.functional as F
from PIL import Image; from transformers import SamModel, SamImageProcessor; from torchvision.ops import nms
R, name = sys.argv[1], sys.argv[2]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else None; dev = 'cuda'; M = SamModel.from_pretrained(f'{R}/sam-vit-{name}').to(dev).eval(); I = torch.load(R + '/items.pt'); ids = I['test']['coco'].tolist() + I['dev']['coco'].tolist(); ids = ids[:lim]
z = zipfile.ZipFile(R + '/photos.zip'); mu, sd = torch.tensor([123.675, 116.28, 103.53], device=dev), torch.tensor([58.395, 57.12, 57.375], device=dev); e = (torch.arange(32, device=dev) + .5) / 32; GR = torch.stack(torch.meshgrid(e, e, indexing='xy'), -1).reshape(-1, 2)
photo = lambda c: Image.open(io.BytesIO(z.read(f'{c:012d}.jpg'))).convert('RGB')
@torch.no_grad()
def regions(p):
    W, H = p.size; s = 1024 / max(W, H); w, h = int(W * s + .5), int(H * s + .5); x = torch.from_numpy(np.array(p.resize((w, h), Image.BILINEAR))).to(dev).float(); x = F.pad(((x - mu) / sd).permute(2, 0, 1)[None], (0, 1024 - w, 0, 1024 - h))
    with torch.autocast('cuda', torch.float16): E = M.get_image_embeddings(x)
    E = E.float(); out = []; wh = torch.tensor([w, h], device=dev).float()
    for q in (GR * wh).split(128):
        o = M(image_embeddings=E, input_points=q[None, :, None], multimask_output=True); m, s_ = o.pred_masks[0].flatten(0, 1).float(), o.iou_scores[0].flatten().float(); k = s_ > .7; m, s_ = m[k], s_[k]
        for a, b in zip(m.split(64), s_.split(64)):
            if not len(a): continue
            L = F.interpolate(a[:, None], (1024, 1024), mode='bilinear', align_corners=False)[:, 0, :h, :w]; st = (L > 1).sum((1, 2)) / (L > -1).sum((1, 2)).clamp(min=1); B = L > 0; ar = B.sum((1, 2)); cx, cy = B.any(1), B.any(2); ok = (st > .85) & (ar > 0)
            f = lambda c: (c.int().argmax(1), c.shape[1] - c.flip(1).int().argmax(1)); (x0, x1), (y0, y1) = f(cx), f(cy); out.append((torch.stack([x0 / w, y0 / h, x1 / w, y1 / h], 1)[ok], b[ok], st[ok], (ar / (w * h))[ok], (a > 0)[ok]))
    if not out: return None
    return [torch.cat(t) for t in zip(*out)]
def default(b, s, st): k = ((s > .88) & (st > .95)).nonzero().flatten(); return k[nms(b[k] * 1000, s[k], .7)]
# --- check against the library's own generator on 3 photos
if name == 'base' or lim:
    from transformers import pipeline; from torchvision.ops import box_iou, masks_to_boxes
    pg = pipeline('mask-generation', model=M, image_processor=SamImageProcessor.from_pretrained(f'{R}/sam-vit-{name}'), device=0)
    for c in ids[:3]:
        p = photo(c); r = regions(p); k = default(*r[:3]); o = pg(p, points_per_batch=64); mm = torch.from_numpy(np.stack([np.asarray(t) for t in o['masks']])); bb = masks_to_boxes(mm).to(dev) + torch.tensor([0, 0, 1, 1.], device=dev); q = box_iou(bb, r[0][k] * torch.tensor([*p.size, *p.size], device=dev)); print(f'check {c}: library {len(bb)} regions, mine {len(k)}, library regions found by mine at IoU .8: {(q.max(1).values > .8).float().mean():.3f}', flush=True)
out = {}; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
for n, c in enumerate(ids):
    r = regions(photo(c))
    if r is None: out[c] = None; print('no region', c); continue
    k = default(*r[:3]); out[c] = dict(box=r[0].cpu(), iou=r[1].cpu(), stab=r[2].cpu(), area=r[3].cpu(), keep=k.cpu(), masks=zlib.compress(np.packbits(r[4][k].cpu().numpy()).tobytes(), 3))
    if n in (9, 49) or n % 200 == 199: print(f'{n + 1}/{len(ids)} {(time.time() - t0) / (n + 1):.2f} s/photo, loose {len(r[0])}, default {len(k)}', flush=True)
torch.save(out, f'{R}/reg_{name}{"_smoke" if lim else ""}.pt'); torch.cuda.synchronize(); print(f'SAM DONE {name} {len(out)} photos {(time.time() - t0) / len(out):.3f} s/photo on {torch.cuda.get_device_name()} peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB; mean loose {np.mean([len(v["box"]) for v in out.values() if v]):.0f}, default {np.mean([len(v["keep"]) for v in out.values() if v]):.0f}')
