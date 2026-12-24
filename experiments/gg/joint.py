"""Do object states that were encoded TOGETHER carry direction that separately encoded crops do not?  Word-free balanced test (balanced.py), 2 folds, so every image is tested once.
  joint.py feat      CLIP ViT-B/16 penultimate patch tokens pooled over each object, three ways: sep (own crop) | ctx (crop of the pair's union box) | roi / roi448 (whole photo at 224 / 448 px);
                     + ViT-B/32 embedding of the union crop.  Same encoder, layer and pooling: sep vs ctx vs roi differ only in what the encoder saw.
  joint.py fit       supervised role potentials eta(a|p) - eta(b|p) on true boxes (union arm: antisymmetrised pair score); 3 seeds averaged in logits -> paired image-clustered bootstrap"""
import sys, os, json, random, collections, zipfile, io, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
D = 'data/'; O = 'out/gg/probe/'; part = sys.argv[1]; dev = 'cuda'; art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
P = torch.load(O + 'data.pt', weights_only=False); G = P['G']; rel = [(a, b, art(p), s, o, i) for a, b, p, s, o, i in P['rel']]; pc = collections.Counter(r[2] for r in rel); PV = {w: k + 1 for k, (w, _) in enumerate(pc.most_common(600))}
im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); half = [set(im[:len(im) // 2]), set(im[len(im) // 2:])]; dirr = [r for r in rel if r[3] != r[4] and r[2] in PV and r[2] not in SYM]
FO = []
for f in (0, 1):
    grp = collections.defaultdict(lambda: ([], []))
    for r in dirr:
        if r[5] in half[f]: k = tuple(sorted(r[3:5])); grp[(r[2], *k)][int(r[3] != k[0])].append(r)
    te = []
    for g in grp.values(): n = min(map(len, g)); te += [r for h in g for r in random.Random(1).sample(h, n)]
    tr = [r for r in dirr if r[5] in half[1 - f]]; random.Random(2).shuffle(tr); FO.append((tr[:50000], te))
pairs = sorted({(r[5], r[0], r[1]) for tr, te in FO for r in tr + te}); pid = {(a, b): k for k, (_, a, b) in enumerate(pairs)}; bx = sorted({x for _, a, b in pairs for x in (a, b)}); bid = {b: k for k, b in enumerate(bx)}
xyxy = torch.cat([G[:, :2] - G[:, 2:4] / 2, G[:, :2] + G[:, 2:4] / 2], 1).clamp(0, 1)
def union(a, b): A, B = xyxy[a], xyxy[b]; return torch.cat([torch.minimum(A[:2], B[:2]), torch.maximum(A[2:], B[2:])])
if part == 'feat':
    import clip, multiprocessing as mp; from PIL import Image
    meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; cz = D + 'mscoco/raw/images/train2017.zip'
    by = collections.defaultdict(lambda: ([], []))
    for k, (i, a, b) in enumerate(pairs): by[i][0].append((k, union(a, b).tolist()))
    ib = {x: i for i, a, b in pairs for x in (a, b)}
    for x, i in ib.items(): by[i][1].append((bid[x], xyxy[x].tolist()))
    jobs = [(i, *by[i]) for i in sorted(by)]; _z = {}
    def work(j):
        z = _z.setdefault(os.getpid(), None) or _z.__setitem__(os.getpid(), zipfile.ZipFile(cz)) or _z[os.getpid()]
        I = Image.open(io.BytesIO(z.read(f'train2017/{meta[j[0]]:012d}.jpg'))).convert('RGB'); W, H = I.size
        def crop(b): return np.asarray(I.resize((224, 224), Image.BICUBIC, box=(b[0] * W, b[1] * H, max(b[2] * W, b[0] * W + 2), max(b[3] * H, b[1] * H + 2)) if b[2] * W <= W and b[3] * H <= H and b[0] * W + 2 <= W and b[1] * H + 2 <= H else None))
        return j, np.asarray(I.resize((448, 448), Image.BICUBIC)), np.stack([crop(b) for _, b in j[1]]), np.stack([crop(b) for _, b in j[2]])
    pool = mp.get_context('fork').Pool(14); it = pool.imap_unordered(work, jobs, chunksize=4)
    m, _ = clip.load('ViT-B/16', device=dev); v = m.visual.eval(); m32, _ = clip.load('ViT-B/32', device=dev); mu = torch.tensor([.48145466, .4578275, .40821073], device=dev); sd = torch.tensor([.26862954, .26130258, .27577711], device=dev)
    nx = lambda x: ((torch.as_tensor(x).to(dev).float() / 255 - mu) / sd).permute(0, 3, 1, 2).half()
    @torch.no_grad()
    def tokens(x):
        """patch tokens after block 11 of 12 [B, g, g, 768]"""
        x = v.conv1(x); g = x.shape[-1]; x = x.flatten(2).permute(0, 2, 1); pe = v.positional_embedding
        if g != 14: q = F.interpolate(pe[1:].float().reshape(1, 14, 14, -1).permute(0, 3, 1, 2), size=(g, g), mode='bicubic').permute(0, 2, 3, 1).reshape(g * g, -1); pe = torch.cat([pe[:1], q.to(pe.dtype)])
        x = v.ln_pre(torch.cat([v.class_embedding.to(x.dtype).expand(len(x), 1, -1), x], 1) + pe.to(x.dtype)).permute(1, 0, 2)
        for b in v.transformer.resblocks[:-1]: x = b(x)
        return x.permute(1, 0, 2)[:, 1:].float().reshape(len(x[0]), g, g, -1)
    def pool_(T, box):
        """mean of the tokens inside each box, by overlap; T [N, g, g, d], box [N, 4] in the frame of the encoded picture"""
        g = T.shape[1]; e = torch.arange(g, device=dev) / g; wx = (torch.minimum(e + 1 / g, box[:, None, 2]) - torch.maximum(e, box[:, None, 0])).clamp(min=0) + 1e-6; wy = (torch.minimum(e + 1 / g, box[:, None, 3]) - torch.maximum(e, box[:, None, 1])).clamp(min=0) + 1e-6
        w = wy[:, :, None] * wx[:, None]; return F.normalize(torch.einsum('nyx,nyxd->nd', w / w.sum((1, 2), keepdim=True), T), dim=-1).half().cpu()
    N, B = len(pairs), len(bx); X = dict(sep=torch.zeros(B, 768).half(), roi=torch.zeros(B, 768).half(), roi448=torch.zeros(B, 768).half(), ctxa=torch.zeros(N, 768).half(), ctxb=torch.zeros(N, 768).half(), uni=torch.zeros(N, 512).half()); t0 = time.time(); buf = []
    print('images', len(jobs), 'pairs', N, 'boxes', B, flush=True); PT = torch.tensor([(a, b) for _, a, b in pairs]); BXT = xyxy[torch.tensor(bx)]
    def flush(buf):
        ii = torch.cat([torch.full((len(z[3]),), k) for k, z in enumerate(buf)]); bi = torch.tensor([k for z in buf for k, _ in z[0][2]]); pi = torch.tensor([k for z in buf for k, _ in z[0][1]]); U = torch.tensor([u for z in buf for _, u in z[0][1]]); full = nx(np.stack([z[1] for z in buf]))
        for nm, x in (('roi448', full), ('roi', F.interpolate(full.float(), size=224, mode='bicubic', antialias=True).half())):
            T = torch.cat([tokens(q) for q in x.split(64)])
            for q in torch.arange(len(bi)).split(2048): X[nm][bi[q]] = pool_(T[ii[q].to(dev)], BXT[bi[q]].to(dev))
        c = np.concatenate([z[3] for z in buf]); one = torch.tensor([0, 0, 1, 1.], device=dev)
        for q in torch.arange(len(bi)).split(256): X['sep'][bi[q]] = pool_(tokens(nx(c[q.numpy()])), one.expand(len(q), 4))
        c = np.concatenate([z[2] for z in buf]); rl = lambda bb, u: ((bb - u[:, [0, 1, 0, 1]]) / (u[:, [2, 3]] - u[:, [0, 1]]).clamp(min=1e-3).repeat(1, 2)).to(dev)
        for q in torch.arange(len(pi)).split(256):
            x = nx(c[q.numpy()]); T = tokens(x); X['ctxa'][pi[q]] = pool_(T, rl(xyxy[PT[pi[q], 0]], U[q])); X['ctxb'][pi[q]] = pool_(T, rl(xyxy[PT[pi[q], 1]], U[q]))
            with torch.no_grad(): X['uni'][pi[q]] = F.normalize(m32.encode_image(x).float(), dim=-1).half().cpu()
    for k, r in enumerate(it):
        buf.append(r)
        if len(buf) == 64: flush(buf); buf = []
        if k % 2000 == 0: print('image', k, f'{time.time() - t0:.0f}s', flush=True)
    if buf: flush(buf)
    X['pairs'] = pairs; X['bx'] = bx; print('all filled', {k: bool((x.abs().sum(1) > 0).all()) for k, x in X.items() if torch.is_tensor(x)}); torch.save(X, O + 'joint.pt'); print('FEAT DONE', f'{time.time() - t0:.0f}s')
if part == 'fit':
    X = torch.load(O + 'joint.pt', weights_only=False); assert X['pairs'] == pairs and X['bx'] == bx; g5 = G.clone(); g5[:, 5] = 1; C32 = P['X'].float()
    def side(nm, r):      # features of (subject, object) [N, 2, d]
        A, B = torch.tensor([z[0] for z in r]), torch.tensor([z[1] for z in r]); ia, ib = torch.tensor([bid[z[0]] for z in r]), torch.tensor([bid[z[1]] for z in r]); q = torch.tensor([pid[z[0], z[1]] for z in r])
        o = []
        for n in nm:
            o.append(torch.stack([g5[A], g5[B]], 1) if n == 'geom' else torch.stack([C32[A], C32[B]], 1) if n == 'sep32' else torch.stack([X['ctxa'][q], X['ctxb'][q]], 1).float() if n == 'ctx' else X[n][torch.stack([ia, ib], 1)].float())
        return torch.cat(o, -1).to(dev), X['uni'][q].float().to(dev)
    class Pot(nn.Module):
        def __init__(s, d, uni): super().__init__(); s.uni = uni; s.h = nn.Sequential(nn.Linear(d * 2 + 512 if uni else d, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 128)); s.p = nn.Embedding(len(PV) + 1, 128)
        def forward(s, x, u, p):
            f = lambda z: (s.h(z) * s.p(p)).sum(-1)
            return f(torch.cat([x[:, 0], x[:, 1], u], -1)) - f(torch.cat([x[:, 1], x[:, 0], u], -1)) if s.uni else f(x[:, 0]) - f(x[:, 1])
    ARMS = {'geom': (['geom'], 0), 'sep32+geom (now)': (['sep32', 'geom'], 0), 'sep+geom': (['sep', 'geom'], 0), 'ctx+geom': (['ctx', 'geom'], 0), 'roi+geom': (['roi', 'geom'], 0), 'roi448+geom': (['roi448', 'geom'], 0), 'sep+roi448+geom': (['sep', 'roi448', 'geom'], 0), 'sep+ctx+geom': (['sep', 'ctx', 'geom'], 0), 'sep+geom, pair': (['sep', 'geom'], 2), 'sep+geom+union, pair': (['sep', 'geom'], 1), 'ctx only': (['ctx'], 0), 'sep only': (['sep'], 0), 'roi448 only': (['roi448'], 0)}
    te_all = FO[0][1] + FO[1][1]; cl = torch.tensor([r[5] for r in te_all]); prep = collections.Counter(r[2] for r in te_all); print('test items', len(te_all), prep.most_common(12)); W = {}; t0 = time.time()
    for n, (nm, uni) in ARMS.items():
        L = []
        for tr, te in FO:
            x, u = side(nm, tr); xt, ut = side(nm, te); p, pt = (torch.tensor([PV[r[2]] for r in z], device=dev) for z in (tr, te)); s = 0
            if uni == 2: u, ut = u * 0, ut * 0
            for sd in range(3):
                torch.manual_seed(sd); m = Pot(x.shape[-1], uni > 0).to(dev); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
                for e in range(4):
                    for i in torch.randperm(len(p), device=dev).split(1024): l = -F.logsigmoid(m(x[i], u[i], p[i])).mean(); o.zero_grad(); l.backward(); o.step()
                m.eval()
                with torch.no_grad(): s = s + m(xt, ut, pt)
            L.append(s.cpu())
        W[n] = (torch.cat(L) > 0).float(); print(f'{n:24s} {W[n].mean():.3f}  folds {(L[0] > 0).float().mean():.3f} {(L[1] > 0).float().mean():.3f}  {time.time() - t0:.0f}s', flush=True)
    uq, inv = torch.unique(cl, return_inverse=True); c = torch.zeros(len(uq)).index_add_(0, inv, torch.ones(len(cl))); ix = torch.randint(len(uq), (4000, len(uq)), generator=torch.Generator().manual_seed(0)); R = {n: w.mean().item() for n, w in W.items()}
    def diff(a, b, mk=None):
        w = (W[a] - W[b]) * (1 if mk is None else mk); cc = c if mk is None else torch.zeros(len(uq)).index_add_(0, inv, mk.float()); s = torch.zeros(len(uq)).index_add_(0, inv, w); t = s[ix].sum(1) / cc[ix].sum(1).clamp(min=1); return '%+.3f [%+.3f, %+.3f]' % (s.sum() / cc.sum(), t.quantile(.025), t.quantile(.975))
    for a, b in (('ctx+geom', 'sep+geom'), ('roi+geom', 'sep+geom'), ('roi448+geom', 'sep+geom'), ('sep+roi448+geom', 'sep+geom'), ('sep+ctx+geom', 'sep+geom'), ('sep+geom+union, pair', 'sep+geom, pair'), ('sep+geom', 'sep32+geom (now)'), ('roi448+geom', 'sep32+geom (now)'), ('sep+roi448+geom', 'sep32+geom (now)'), ('ctx only', 'sep only'), ('roi448 only', 'sep only')): R[a + ' - ' + b] = diff(a, b); print(a, '-', b, R[a + ' - ' + b])
    json.dump(R, open(O + 'joint.json', 'w'), indent=1); print('FIT DONE')
