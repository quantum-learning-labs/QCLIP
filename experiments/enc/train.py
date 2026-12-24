"""GG window model (--geo --grid win, region text) with a trainable photo encoder; positives only, same likelihood as gg.py.
  train.py --out out/gg/runs/<run> --seed 0 --blocks 4 [--init <gg run>]   (--blocks 0 --freeze_proj = frozen control on the same photos)
  train.py --speed 60 ...            -> images/s, memory and the loss of the first steps; nothing is saved
Photos behind the word-free direction tests (balanced.py, whole.py) are left out of ALL training text: a trained encoder could memorise their captions."""
import argparse, collections, json, math, os, pickle, random, sys, time, torch
sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), '../gg')]
import gg as G
from encoder import PhotoEncoder
from photos import Photos
D = 'data/'; dev = 'cuda'


def test_rows():
    """REACT rows of the photos used by the word-free tests: the held-out half of the VG relation photos (balanced.py's split)"""
    rel = torch.load('out/gg/probe/data.pt', weights_only=False)['rel']; im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); ho = set(im[:len(im) // 2])
    meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; m = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
    return {m[meta[i]] for i in ho if meta.get(i) in m}


def boxes(split):
    """detector boxes, scores and masks as gg.grid_sites, without loading the stored features"""
    q = torch.load(D + f'react/graphs_{split}.pt', map_location='cpu', weights_only=False); st, sc, bx = q['obj_start'], q['obj_score'], q['obj_box']; I = len(st) - 1; wh = torch.load(f'out/gg/grid/size_{split}.pt').float()
    geom, mask, box = torch.zeros(I, G.NOBJ, 6), torch.zeros(I, G.NOBJ, dtype=torch.bool), torch.zeros(I, G.NOBJ, 4)
    for r in range(I):
        a, b = int(st[r]), int(st[r + 1])
        if a < b: o = torch.argsort(sc[a:b], descending=True)[:G.NOBJ]; k = len(o); box[r, :k] = (bx[a:b][o] / wh[r].repeat(2)).clamp(0, 1); mask[r, :k] = True; geom[r, :k, 5] = sc[a:b][o]
    geom[..., :5] = G.box_geom(box); geom[~mask] = 0; return dict(geom=geom, mask=mask, box=box)


def state(enc, model, B, rows, x):
    """photos x of REACT rows -> GG image state"""
    m = B['mask'][rows].to(dev); s = enc(x.to(dev, non_blocking=True), B['box'][rows].to(dev), m); s['geom'], s['mask'] = B['geom'][rows].to(dev), m
    st = model.image_state(s, torch.arange(len(rows), device=dev), dev); st['T'] = model.tables(st['phi']); return st


def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A('--out', required=True); A('--seed', type=int, default=0); A('--epochs', type=int, default=30); A('--bs', type=int, default=128); A('--d', type=int, default=64); A('--lr', type=float, default=2e-3)
    A('--blocks', type=int, default=4); A('--freeze_proj', action='store_true'); A('--elr', type=float, default=1e-5); A('--plr', type=float, default=1e-4); A('--warm', type=int, default=500)
    A('--init', default=''); A('--limit', type=int, default=0); A('--speed', type=int, default=0); A('--threads', type=int, default=8); a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); os.makedirs(a.out, exist_ok=True); log = open(f'{a.out}/' + ('speed.txt' if a.speed else 'log.txt'), 'a')
    def say(*x): t = ' '.join(map(str, x)); print(t, flush=True); log.write(t + '\n'); log.flush()
    say('args', dict(vars(a), arm='gg', geo=True, grid='win', regions='whole', topk=32, noglobal=False, excl=False)); t0 = time.time()
    st = pickle.load(open(G.ST, 'rb')); cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}; ph = Photos('train', a.threads); B = boxes('train'); use = torch.ones(ph.n, dtype=torch.bool)
    if a.limit: use[:] = False; use[torch.randperm(ph.n, generator=torch.Generator().manual_seed(0))[:a.limit]] = True   # speed tests
    ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); held = test_rows(); im = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
    def rows(f, ss):
        caps, img = [], []
        for iid, s5 in zip(pickle.load(open(D + f'mscoco/processed/tn/{f}.pkl', 'rb'))['image_id'], ss):
            r = im.get(int(iid), -1)
            if r < 0 or int(iid) in ex or r in held or not use[r]: continue
            caps += s5; img += [r] * len(s5)
        return caps, torch.tensor(img)
    trc, tri = rows('train', st['train']); vac, vai = rows('val_holdout', st['val']); TR, VA = G.encode_all(trc, V), G.encode_all(vac, V)
    trs = set(tri.tolist()); reg = [x for x in pickle.load(open('out/gg/reg/regions.pkl', 'rb')) if x[0] in trs]; assert not held & {x[0] for x in reg}; RC = G.encode_all([x[1] for x in reg], V)
    def group(img): o = collections.defaultdict(list); [o[r].append(k) for k, r in enumerate(img)]; return o
    gt, gv, gr = group(tri.tolist()), group(vai.tolist()), group(x[0] for x in reg); ids = torch.tensor(sorted(gt)); vid = torch.tensor(sorted(gv))
    say(f'train photos {len(ids)} captions {len(trc)} region phrases {len(reg)} | val photos {len(vid)} captions {len(vac)} | held-out test photos {len(held)} | setup {time.time() - t0:.0f}s')
    model = G.GG(V, 'gg', d=a.d, geo=True, grid='win').to(dev); enc = PhotoEncoder(torch.load('out/gg/grid/basis.pt'), a.blocks, not a.freeze_proj).to(dev)
    if a.init: model.load_state_dict(torch.load(f'out/gg/runs/{a.init}/best.pt', map_location=dev)); say('GG weights from', a.init)
    hi, pj = list(enc.hi.parameters()), [p for p in enc.proj.parameters() if p.requires_grad]
    P = [dict(params=list(model.parameters()), lr=a.lr, base=a.lr, weight_decay=1e-4)] + [dict(params=p, lr=l, base=l, weight_decay=w) for p, l, w in ((hi, a.elr, .05), (pj, a.plr, 0.)) if p]
    opt = torch.optim.AdamW(P); sc = torch.amp.GradScaler('cuda', init_scale=1024., growth_interval=1000); say('trained parameters: GG', sum(p.numel() for p in model.parameters()), 'encoder', sum(p.numel() for p in hi + pj))
    def ll(s, C, grp, rs):
        pos = {r: q for q, r in enumerate(rs.tolist())}; k = [(z, pos[r]) for r in rs.tolist() for z in grp.get(r, ())]
        if not k: return None
        z, io = map(torch.tensor, zip(*k)); return model.loglik(s, [c[z].to(dev) for c in C], io.to(dev))
    @torch.no_grad()
    def val():
        o, n = 0., 0
        for rs, x in ph.stream(vid.split(a.bs)): l = ll(state(enc, model, B, rs, x), VA, gv, rs); o += l.sum().item(); n += len(l)
        return o / n
    step, best, ep0, last = 0, -1e9, 0, f'{a.out}/last.pt'
    if os.path.exists(last) and not a.speed: q = torch.load(last, map_location=dev); model.load_state_dict(q['model']); enc.load_state_dict(q['enc']); opt.load_state_dict(q['opt']); sc.load_state_dict(q['sc']); ep0, best, step = q['ep'] + 1, q['best'], q['step']; say('RESUMED at epoch', ep0)
    if not a.speed and not ep0: say(f'before training val_ll {val():.4f}')
    for ep in range(ep0, a.epochs):
        torch.manual_seed(1000 * (a.seed + 1) + ep); t1, seen, wait = time.time(), 0, 0.; tw = t1
        for rs, x in ph.stream(ids[torch.randperm(len(ids))].split(a.bs)):
            wait += time.time() - tw; s = state(enc, model, B, rs, x); loss = -ll(s, TR, gt, rs).mean(); r = ll(s, RC, gr, rs)
            if r is not None: loss = loss - r.mean()
            for q in opt.param_groups[1:]: q['lr'] = q['base'] * min(1., (step + 1) / a.warm)
            opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if hi or pj: torch.nn.utils.clip_grad_norm_(hi + pj, 1.)
            sc.step(opt); sc.update(); step += 1; seen += len(rs)
            if a.speed and step == 10: torch.cuda.synchronize(); t1, seen, wait = time.time(), 0, 0.          # skip warm-up steps
            if step % (20 if a.speed else 200) == 0: say(f'ep {ep} step {step} loss {loss.item():.3f} {seen / max(time.time() - t1, 1e-6):.0f} photos/s, waiting for photos {wait / max(time.time() - t1, 1e-6):.0%}')
            if a.speed and step >= a.speed + 10:
                torch.cuda.synchronize(); v = seen / (time.time() - t1); say(f'SPEED blocks {a.blocks} bs {a.bs}: {v:.0f} photos/s, loss scale {sc.get_scale():.0f}, peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, one epoch of 107,000 photos {107000 / v / 60:.1f} min'); return
            tw = time.time()
        v = val(); say(f'EPOCH {ep} val_ll {v:.4f} {time.time() - t1:.0f}s')
        if v > best: best = v; torch.save(model.state_dict(), f'{a.out}/best.pt'); torch.save(enc.state_dict(), f'{a.out}/encoder.pt')
        torch.save(dict(model=model.state_dict(), enc=enc.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), ep=ep, best=best, step=step), last + '.tmp'); os.replace(last + '.tmp', last)
    say('TRAIN DONE best val_ll', best)


if __name__ == '__main__': main()
