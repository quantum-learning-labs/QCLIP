"""Ceiling probe: is subject/object direction (ARO-Rel) and attribute binding (ARO-Att) readable from the site inputs GG gets
(CLIP ViT-B/32 crop of a box + box geometry), given the TRUE boxes?  Supervised on Visual Genome, tested zero-shot on ARO.
Diagnostic only (it is told the subject): it bounds what any model on these inputs could do; it is not a model proposal.
  probe.py prep      VG train images (COCO train2017 ones, no ARO test image, no COCO val) + ARO test items -> out/gg/probe/data.pt
  probe.py fit <seed>                                                                                          -> out/gg/probe/fit_s<seed>.json
Fixed before running: test = ARO items whose true boxes are found (Rel: VG object ids; Att: name-matched pair whose union is ARO's box within 3 px);
"words mislead" = mean margin of the 4 GG text-only runs < 0 (out/gg/board/text_blind_e30_s*.pt); spatial = left of / right of; checkpoint = best val acc
on held-out VG images; ties count 1/2. Crop = CLIP's own preprocessing (short side 224, centre crop) of the exact box."""
import sys, os, io, json, ast, math, time, random, zipfile, collections, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
D = '/cs/research/pplv/comp_bridge/qclip/data/'; OUT = 'out/gg/probe/'; os.makedirs(OUT, exist_ok=True)
NIMG, CAPR, CAPA = 20000, 30, 30
norm = lambda s: ' '.join(str(s).lower().strip().split())
Z = {}
def zf(p):
    k = (os.getpid(), p)
    if k not in Z: Z[k] = zipfile.ZipFile(p)
    return Z[k]
def work(a):
    """(zip, member, vg_w, vg_h, boxes[x,y,w,h] in VG pixels) -> uint8 crops [n,224,224,3], geom [n,6]  (None if the image size disagrees)"""
    from PIL import Image
    zp, mem, vw, vh, bxs = a
    im = Image.open(io.BytesIO(zf(zp).read(mem))).convert('RGB'); W, H = im.size; sx, sy = W / vw, H / vh
    if abs(sx - sy) / sx > .02: return None
    cr, ge = [], []
    for x, y, w, h in bxs:
        x0, y0 = max(0, x * sx), max(0, y * sy); x1, y1 = min(W, (x + w) * sx), min(H, (y + h) * sy)
        if x1 - x0 < 2 or y1 - y0 < 2: x0, y0, x1, y1 = 0, 0, W, H
        c = im.crop((round(x0), round(y0), round(x1), round(y1))); s = 224 / min(c.size); c = c.resize((max(224, round(c.size[0] * s)), max(224, round(c.size[1] * s))), Image.BICUBIC)
        l, t = (c.size[0] - 224) // 2, (c.size[1] - 224) // 2; cr.append(np.asarray(c.crop((l, t, l + 224, t + 224))))
        bw, bh = (x1 - x0) / W, (y1 - y0) / H; ge.append([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, bw, bh, math.log(max(bw * bh, 1e-6)), 1.])
    return np.stack(cr), np.array(ge, 'f')

if sys.argv[1] == 'prep':
    t0 = time.time(); say = lambda *x: print(*x, f'{time.time() - t0:.0f}s', flush=True)
    meta = {int(r['image_id']): r for r in json.load(open(D + 'vg/raw/image_data.json'))}
    rel = pickle.load(open(D + 'aro/processed/test_rel.pkl', 'rb')); att = pickle.load(open(D + 'aro/processed/test_att.pkl', 'rb'))
    aro = set(int(x) for x in rel['image_id']) | set(int(x) for x in att['image_id'])
    excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json')))   # ARO images that are in COCO train: also excluded by coco id
    cz = D + 'mscoco/raw/images/train2017.zip'; have = set(n for n in zf(cz).namelist() if n.endswith('.jpg'))
    cand = sorted(i for i, r in meta.items() if r.get('coco_id') and i not in aro and int(r['coco_id']) not in excl and f'train2017/{int(r["coco_id"]):012d}.jpg' in have)
    random.Random(0).shuffle(cand); tr = set(cand[:NIMG]); say('candidates', len(cand), 'train images', len(tr))
    boxes = collections.defaultdict(dict)                                                         # image -> {box tuple: index}
    def bid(i, o): b = (int(o['x']), int(o['y']), int(o['w']), int(o['h'])); return boxes[i].setdefault(b, len(boxes[i]))
    oname = lambda o: norm(o.get('name') or (o.get('names') or [''])[0])
    R, A, objbox = [], [], collections.defaultdict(dict)
    for x in json.load(open(D + 'vg/raw/relationships.json')):
        i = int(x['image_id'])
        if i in aro:
            for r in x['relationships']:
                for o in (r['subject'], r['object']): objbox[i][int(o['object_id'])] = (int(o['x']), int(o['y']), int(o['w']), int(o['h']))
        if i not in tr: continue
        n = 0
        for r in x['relationships']:
            s, o = r['subject'], r['object']
            if (s['x'], s['y'], s['w'], s['h']) == (o['x'], o['y'], o['w'], o['h']) or oname(s) == oname(o) or min(s['w'], s['h'], o['w'], o['h']) < 4: continue
            R.append((i, bid(i, s), bid(i, o), norm(r['predicate']), oname(s), oname(o))); n += 1
            if n == CAPR: break
    say('relations', len(R))
    attobj = collections.defaultdict(list)
    for x in json.load(open(D + 'vg/raw/attributes.json')):
        i = int(x['image_id'])
        if i in aro:
            for o in x['attributes']:
                objbox[i][int(o['object_id'])] = (int(o['x']), int(o['y']), int(o['w']), int(o['h'])); attobj[i].append((set(norm(n) for n in o['names']), (int(o['x']), int(o['y']), int(o['w']), int(o['h']))))
        if i not in tr: continue
        n = 0
        for o in x['attributes']:
            at = [norm(a) for a in o.get('attributes') or [] if norm(a)]
            if not at or min(o['w'], o['h']) < 4: continue
            A.append((i, bid(i, o), sorted(set(at)), oname(o))); n += 1
            if n == CAPA: break
    say('attribute objects', len(A))
    # ARO test items with true boxes
    TR_, TA_ = [], []
    for k, r in enumerate(rel.itertuples()):
        i = int(r.image_id); ri = r.relation_info if isinstance(r.relation_info, dict) else ast.literal_eval(r.relation_info); ob = ri['object']; b = objbox[i]
        s, o = b.get(int(r.primary_object_id)), b.get(int(ob))
        if s and o and s != o: TR_.append((k, i, boxes[i].setdefault(s, len(boxes[i])), boxes[i].setdefault(o, len(boxes[i])), norm(r.relation_name)))
    for k, r in enumerate(att.itertuples()):
        i = int(r.image_id); a, b = norm(r.obj1_name), norm(r.obj2_name); u = (int(r.bbox_x), int(r.bbox_y), int(r.bbox_x) + int(r.bbox_w), int(r.bbox_y) + int(r.bbox_h)); f = None
        for na, ba in attobj[i]:
            if a not in na: continue
            for nb, bb in attobj[i]:
                if b in nb and ba != bb and max(abs(min(ba[0], bb[0]) - u[0]), abs(min(ba[1], bb[1]) - u[1]), abs(max(ba[0] + ba[2], bb[0] + bb[2]) - u[2]), abs(max(ba[1] + ba[3], bb[1] + bb[3]) - u[3])) <= 3: f = (ba, bb); break
            if f: break
        at = [norm(x) for x in (r.attributes if isinstance(r.attributes, (list, tuple)) else ast.literal_eval(r.attributes))]
        if f and len(at) == 2 and at[0] != at[1]: TA_.append((k, i, boxes[i].setdefault(f[0], len(boxes[i])), boxes[i].setdefault(f[1], len(boxes[i])), at[0], at[1], a, b))
    say('ARO-Rel items with true boxes', len(TR_), 'of', len(rel), '| ARO-Att', len(TA_), 'of', len(att))
    az = D + 'aro/raw/images.zip'; amem = {n.rsplit('/', 1)[-1]: n for n in zf(az).namelist() if n.endswith('.jpg')}
    imgs = sorted(boxes); jobs, off = [], {}
    for i in imgs:
        bl = sorted(boxes[i], key=boxes[i].get); m = meta[i]
        jobs.append((cz, f'train2017/{int(m["coco_id"]):012d}.jpg', m['width'], m['height'], bl) if i in tr else (az, amem.get(f'{i}.jpg'), m['width'], m['height'], bl))
    keep = [j for j in range(len(jobs)) if jobs[j][1]]; jobs = [jobs[j] for j in keep]; imgs = [imgs[j] for j in keep]
    nb = sum(len(j[4]) for j in jobs); say('images', len(jobs), 'boxes', nb)
    import multiprocessing as mp
    pool = mp.get_context('fork').Pool(8); it = pool.imap(work, jobs, chunksize=8)
    import clip
    m_, _ = clip.load('ViT-B/32', device='cuda'); m_.eval(); mu = torch.tensor([.48145466, .4578275, .40821073]).cuda(); sd = torch.tensor([.26862954, .26130258, .27577711]).cuda()
    X = torch.zeros(nb, 512, dtype=torch.float16); G = torch.zeros(nb, 6); ok = torch.zeros(nb, dtype=torch.bool); buf, pos = [], 0
    def flush():
        global buf
        x = torch.from_numpy(np.concatenate([b[0] for b in buf])).cuda()
        with torch.no_grad(): e = torch.cat([m_.encode_image(((x[q:q + 512].float() / 255 - mu) / sd).permute(0, 3, 1, 2).half()) for q in range(0, len(x), 512)])
        k = 0
        for b in buf: n = len(b[0]); X[b[2]:b[2] + n] = F.normalize(e[k:k + n].float(), dim=-1).half().cpu(); G[b[2]:b[2] + n] = torch.from_numpy(b[1]); ok[b[2]:b[2] + n] = True; k += n
        buf = []
    for j, r in enumerate(it):
        n = len(jobs[j][4]); off[imgs[j]] = pos
        if r is not None:
            buf.append((r[0], r[1], pos))
            if sum(len(b[0]) for b in buf) >= 1024: flush()
        pos += n
        if j % 2000 == 0: say('images', j)
    if buf: flush()
    pool.close()
    g = lambda i, b: off[i] + b if i in off and ok[off[i] + b] else -1
    out = dict(X=X, G=G, rel=[(g(i, s), g(i, o), p, a, b, i) for i, s, o, p, a, b in R], att=[(g(i, b), at, n, i) for i, b, at, n in A],
               trel=[(k, g(i, s), g(i, o), p) for k, i, s, o, p in TR_], tatt=[(k, g(i, b1), g(i, b2), a1, a2, n1, n2) for k, i, b1, b2, a1, a2, n1, n2 in TA_])
    for k in ('rel', 'att', 'trel', 'tatt'): n0 = len(out[k]); out[k] = [r for r in out[k] if min(x for x in r[:3] if isinstance(x, int)) >= 0] if k in ('rel', 'trel', 'tatt') else [r for r in out[k] if r[0] >= 0]; print(k, n0, '->', len(out[k]))
    torch.save(out, OUT + 'data.pt'); say('DONE')

if sys.argv[1] == 'fit':
    seed = int(sys.argv[2]); torch.manual_seed(seed); random.seed(seed); dev = 'cuda'; t0 = time.time()
    Dd = torch.load(OUT + 'data.pt', weights_only=False); X = Dd['X'].float().to(dev); Gm = Dd['G'].to(dev); XG = torch.cat([X, Gm], 1)
    rimg = sorted(set(r[5] for r in Dd['rel']) | set(r[3] for r in Dd['att'])); random.Random(0).shuffle(rimg); vimg = set(rimg[:len(rimg) // 20])
    art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))   # VG writes 'to left of', ARO 'to the left of'
    Dd['rel'] = [(a, b, art(p), *x) for a, b, p, *x in Dd['rel']]; Dd['trel'] = [(k, a, b, art(p)) for k, a, b, p in Dd['trel']]
    pc = collections.Counter(r[2] for r in Dd['rel']); nc = collections.Counter(n for r in Dd['rel'] for n in r[3:5]) + collections.Counter(r[2] for r in Dd['att'])
    ac = collections.Counter(a for r in Dd['att'] for a in r[1])
    P = {w: k + 1 for k, (w, _) in enumerate(pc.most_common(600))}; N = {w: k + 1 for k, (w, _) in enumerate(nc.most_common(4000))}; AV = {w: k + 1 for k, (w, _) in enumerate(ac.most_common(1500))}
    print('predicate vocab covers ARO-Rel test', round(np.mean([t[3] in P for t in Dd['trel']]), 3), '| attribute vocab covers ARO-Att', round(np.mean([t[3] in AV and t[4] in AV for t in Dd['tatt']]), 3), flush=True)
    T = lambda rows, f: torch.tensor([f(r) for r in rows], device=dev)
    rtr = [r for r in Dd['rel'] if r[5] not in vimg]; rva = [r for r in Dd['rel'] if r[5] in vimg]
    def relT(rows): return T(rows, lambda r: r[0]), T(rows, lambda r: r[1]), T(rows, lambda r: P.get(r[2], 0)), T(rows, lambda r: N.get(r[3], 0)), T(rows, lambda r: N.get(r[4], 0))
    # ---- direction probes: f(pred, a, b) = logit that a is the subject; decision d = f(a,b) - f(b,a)
    class Pair(nn.Module):
        def __init__(s, src):
            super().__init__(); s.src = src; din = {'full': 518, 'crop': 512, 'geom': 6, 'name': 128}[src]; s.p = nn.Embedding(len(P) + 1, 64)
            if src == 'name': s.n = nn.Embedding(len(N) + 1, 128)
            s.f = nn.Sequential(nn.Linear(2 * din + 64, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))
        def feat(s, b, n): return {'full': XG, 'crop': X, 'geom': Gm}[s.src][b] if s.src != 'name' else s.n(n)
        def forward(s, a, b, p, na, nb): return s.f(torch.cat([s.feat(a, na), s.feat(b, nb), s.p(p)], -1)).squeeze(-1)
    class Pot(nn.Module):   # GG's role-layer form: one score per box per predicate, no pair interaction
        def __init__(s, src='full'):
            super().__init__(); s.h = nn.Sequential(nn.Linear(518, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 128)); s.p = nn.Embedding(len(P) + 1, 128)
        def forward(s, a, b, p, na, nb): return (s.p(p) * (s.h(XG[a]) - s.h(XG[b]))).sum(-1)
    def dec(m, a, b, p, na, nb, bs=8192):
        o = []
        with torch.no_grad():
            for q in range(0, len(a), bs): sl = slice(q, q + bs); o.append(m(a[sl], b[sl], p[sl], na[sl], nb[sl]) - m(b[sl], a[sl], p[sl], nb[sl], na[sl]))
        return torch.cat(o)
    acc = lambda d: ((d > 0).float() + .5 * (d == 0).float())
    def train(m, data, val, ep=6, bs=1024):
        m.to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); best = (-1, None); n = len(data[0])
        for e in range(ep):
            m.train()
            for idx in torch.randperm(n, device=dev).split(bs):
                a, b, p, na, nb = (x[idx] for x in data); sw = torch.rand(len(idx), device=dev) < .5
                A_, B_ = torch.where(sw, b, a), torch.where(sw, a, b); NA, NB = torch.where(sw, nb, na), torch.where(sw, na, nb)
                l = F.binary_cross_entropy_with_logits(m(A_, B_, p, NA, NB) - m(B_, A_, p, NB, NA), (~sw).float()); opt.zero_grad(); l.backward(); opt.step()
            m.eval(); v = acc(dec(m, *val)).mean().item()
            if v > best[0]: best = (v, {k: x.clone() for k, x in m.state_dict().items()})
        m.load_state_dict(best[1]); m.eval(); return m, best[0]
    # prior and test subsets
    def prior(test):
        f = [OUT + f'../board/text_blind_e30_s{s}.pt' for s in range(4)]; return torch.stack([torch.load(x, weights_only=False)[test]['true'] for x in f]).mean(0)
    res = {'seed': seed, 'rel_train': len(rtr), 'att_train': len(Dd['att'])}
    pr = prior('aro_rel'); tr_ = Dd['trel']; k = torch.tensor([t[0] for t in tr_]); TRt = (T(tr_, lambda t: t[1]), T(tr_, lambda t: t[2]), T(tr_, lambda t: P.get(t[3], 0)), torch.zeros(len(tr_), dtype=torch.long, device=dev), torch.zeros(len(tr_), dtype=torch.long, device=dev))
    rel = pickle.load(open(D + 'aro/processed/test_rel.pkl', 'rb')); names = [(norm(rel['primary_object_name'].iloc[i]), norm(rel['true_caption'].iloc[i]).split(' ' + norm(rel['relation_name'].iloc[i]) + ' the ')[-1]) for i in k.tolist()]
    TRt = TRt[:3] + (T(names, lambda x: N.get(x[0], 0)), T(names, lambda x: N.get(x[1], 0)))
    sub = {'all': torch.ones(len(k), dtype=torch.bool), 'spatial': torch.tensor([t[3] in ('to left of', 'to right of') for t in tr_]), 'words_mislead': pr[k] < 0}
    sub['other'] = ~sub['spatial']; sub['other_words_mislead'] = sub['other'] & sub['words_mislead']
    res['rel_n'] = {s: int(v.sum()) for s, v in sub.items()}; res['rel_text_only_GG'] = {s: round(acc(pr[k][v]).mean().item(), 3) for s, v in sub.items()}
    for nm, mk in (('pair_full', lambda: Pair('full')), ('potential_full', lambda: Pot()), ('pair_geom', lambda: Pair('geom')), ('pair_crop', lambda: Pair('crop')), ('pair_names', lambda: Pair('name'))):
        torch.manual_seed(seed); m, v = train(mk(), relT(rtr), relT(rva)); d = dec(m, *TRt).cpu()
        res['rel_' + nm] = dict(val=round(v, 3), **{s: round(acc(d[x]).mean().item(), 3) for s, x in sub.items()}); print(nm, res['rel_' + nm], f'{time.time() - t0:.0f}s', flush=True)
    # ---- attribute probes: per-box attribute distribution; binding decision = l(a1|b1)+l(a2|b2)-l(a2|b1)-l(a1|b2)
    atr = [r for r in Dd['att'] if r[3] not in vimg]; ava = [r for r in Dd['att'] if r[3] in vimg]
    class Att(nn.Module):
        def __init__(s, src):
            super().__init__(); s.src = src; din = {'full': 518, 'crop': 512, 'geom': 6, 'name': 128}[src]
            if src == 'name': s.n = nn.Embedding(len(N) + 1, 128)
            s.f = nn.Sequential(nn.Linear(din, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, len(AV) + 1))
        def forward(s, b, n): return F.log_softmax(s.f({'full': XG, 'crop': X, 'geom': Gm}[s.src][b] if s.src != 'name' else s.n(n)), -1)
    def flat(rows):
        b, n, y = [], [], []
        for r in rows:
            for a in r[1]:
                if a in AV: b.append(r[0]); n.append(N.get(r[2], 0)); y.append(AV[a])
        return torch.tensor(b, device=dev), torch.tensor(n, device=dev), torch.tensor(y, device=dev)
    ta = Dd['tatt']; ka = torch.tensor([t[0] for t in ta]); pra = prior('aro_att'); b1, b2 = T(ta, lambda t: t[1]), T(ta, lambda t: t[2]); a1, a2 = T(ta, lambda t: AV.get(t[3], 0)), T(ta, lambda t: AV.get(t[4], 0)); n1, n2 = T(ta, lambda t: N.get(t[5], 0)), T(ta, lambda t: N.get(t[6], 0))
    suba = {'all': torch.ones(len(ka), dtype=torch.bool), 'words_mislead': pra[ka] < 0}
    res['att_n'] = {s: int(v.sum()) for s, v in suba.items()}; res['att_text_only_GG'] = {s: round(acc(pra[ka][v]).mean().item(), 3) for s, v in suba.items()}
    Ftr, Fva = flat(atr), flat(ava)
    for src in ('full', 'crop', 'geom', 'name'):
        torch.manual_seed(seed); m = Att(src).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); best = (-1, None)
        for e in range(6):
            m.train()
            for idx in torch.randperm(len(Ftr[0]), device=dev).split(1024):
                l = -m(Ftr[0][idx], Ftr[1][idx]).gather(1, Ftr[2][idx, None]).mean(); opt.zero_grad(); l.backward(); opt.step()
            m.eval()
            with torch.no_grad(): v = -m(Fva[0], Fva[1]).gather(1, Fva[2][:, None]).mean().item()
            if best[1] is None or v < best[0]: best = (v, {k: x.clone() for k, x in m.state_dict().items()})
        m.load_state_dict(best[1]); m.eval()
        with torch.no_grad(): L1, L2 = m(b1, n1), m(b2, n2); d = (L1.gather(1, a1[:, None]) + L2.gather(1, a2[:, None]) - L1.gather(1, a2[:, None]) - L2.gather(1, a1[:, None])).squeeze(1).cpu()
        res['att_' + src] = dict(val_nll=round(best[0], 3), **{s: round(acc(d[x]).mean().item(), 3) for s, x in suba.items()}); print('att', src, res['att_' + src], flush=True)
    json.dump(res, open(OUT + f'fit2_s{seed}.json', 'w'), indent=1); print(json.dumps(res)); print('DONE', f'{time.time() - t0:.0f}s')
