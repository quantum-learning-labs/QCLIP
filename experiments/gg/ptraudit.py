"""What does the trained pointer pick when it is scored wrong?  Saved pointers (CLIP + DINOv2; boxes, boxes + windows).  Per noun: overlap with the target box; right on ANOTHER annotated object of the same name; centre inside the target."""
import os, sys, torch, json, random
here = os.path.dirname(os.path.abspath(__file__)); s2 = open(here + '/point2.py').read().replace("exec(head); va_ = {}", "exec(head.split('roles = {')[0]); va_ = {}"); exec(s2.split("for f_, w_, r_ in")[0])
names = collections.defaultdict(list); tp = {r[5] for r in ok}; meta_ = {int(r['image_id']): (r['width'], r['height']) for r in json.load(open(D + 'vg/raw/image_data.json')) if int(r['image_id']) in tp}
for x in json.load(open(D + 'vg/raw/attributes.json')):
    i = int(x['image_id'])
    if i in tp:
        W_, H_ = meta_[i]
        for o in x['attributes']: names[i] += [(N(n.lower().strip()), (o['x'] / W_, o['y'] / H_, (o['x'] + o['w']) / W_, (o['y'] + o['h']) / H_)) for n in o['names']]
FEAT = 'both'; res = {}; key_ = lambda r, j: N(r[3 + j])
def iou1(a, b): lo, hi = torch.maximum(a[:2], b[:, :2]), torch.minimum(a[2:], b[:, 2:]); q = (hi - lo).clamp(min=0).prod(-1); return q / ((a[2:] - a[:2]).clamp(min=0).prod() + (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1) - q).clamp(min=1e-9)
for w_ in (0, 1):
    M = Point('mlp', True).to(dev); M.load_state_dict(torch.load(f'out/gg/dino/point_both_{w_}0.pt')); M.eval(); pick = torch.zeros(len(ok), 2, 4); ex = torch.zeros(len(ok), 2)
    with torch.no_grad():
        for c in torch.arange(len(u)).split(64):
            f, g, b, m = sites_of(S, c, bool(w_)); L = M(f, g, m); it = ((inv >= c[0]) & (inv <= c[-1])).nonzero().flatten(); ic = inv[it].to(dev) - int(c[0])
            for j in (0, 1): a = L[ic, :, nid[it.to(dev), j]].argmax(-1); pick[it, j] = b[ic, a].cpu(); ex[it, j] = ((IOU(TB[it.to(dev), j], b[ic]) * m[ic]).max(1).values >= .5).float().cpu()
    T_ = TB.cpu(); lo, hi = torch.maximum(pick[..., :2], T_[..., :2]), torch.minimum(pick[..., 2:], T_[..., 2:]); q = (hi - lo).clamp(min=0).prod(-1); ap, at = [(z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1) for z in (pick, T_)]; I_ = q / (ap + at - q).clamp(min=1e-9); ctr = (pick[..., :2] + pick[..., 2:]) / 2; inside = ((ctr >= T_[..., :2]) & (ctr <= T_[..., 2:])).all(-1); oth = torch.zeros(len(ok), 2); many = torch.zeros(len(ok), 2)
    for k, r in enumerate(ok):
        for j in (0, 1): B_ = [b for n, b in names[r[5]] if n == key_(r, j)]; many[k, j] = len(B_) > 1; oth[k, j] = bool(B_) and (iou1(pick[k, j], torch.tensor(B_)) >= .5).any().item()
    hit = I_ >= .5; nm = 'boxes + windows' if w_ else 'boxes'; mean = lambda x, k=None: round((x.float() if k is None else x.float()[k]).mean().item(), 3)
    print(f'\n{nm}: right region {mean(hit)} | region exists {mean(ex)} | right when it exists {mean(hit, ex.bool())} | + another annotated object of that name {mean(hit | oth.bool())} | overlap >= .3 {mean(I_ >= .3)} | centre inside the target {mean(inside)}'); miss = ~hit & ex.bool()
    print('   misses whose target had a region:', int(miss.sum()), '| picked another object of the same name', mean(oth.bool(), miss), '| centre inside target', mean(inside, miss), '| no overlap at all', mean(I_ < .05, miss), '| several annotated of that name', mean(many, miss), '| both objects counted right with same-name allowed', mean((hit | oth.bool()).all(1)))
    if not w_: ar = at.flatten(); print('   by target size (share of photo):', {f'{a}-{b}': (mean(hit.flatten(), (ar >= a) & (ar < b)), mean(ex.flatten(), (ar >= a) & (ar < b)), int(((ar >= a) & (ar < b)).sum())) for a, b in ((0, .01), (.01, .05), (.05, .2), (.2, 1.01))}, '(right, region exists, n)'); wn = collections.defaultdict(list); [wn[key_(r, j)].append(hit[k, j].item()) for k, r in enumerate(ok) for j in (0, 1)]; print('   commonest nouns:', {k: (round(sum(v) / len(v), 2), len(v)) for k, v in sorted(wn.items(), key=lambda z: -len(z[1]))[:16]})
    res[nm] = dict(pick=pick, iou=I_, miss=miss)
print('PTR AUDIT DONE')
