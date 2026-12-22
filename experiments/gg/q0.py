"""Q0: how much do neighbouring patch labels still depend on each other once the photo is known?  (gate of the quantum module)
Labels: COCO panoptic category (133) of each cell of a g x g grid over the CLIP centre crop (majority pixel category; cells whose majority is unlabelled
are ignored).  Features: frozen CLIP patch tokens (input of the last block + its value projection, i.e. MaskCLIP).
Estimate = held-out cross-entropy differences (nats) on val2017:
  local    p(y_v | f_v)              MLP on the patch's own features = product state with a per-site encoder
  context  p(y_v | f)                transformer over all patches     = product state with a contextual encoder
  reveal   p(y_v | f, y_R)           the same transformer with the labels of a set R shown (R empty / one / random / raster prefix)
  pair gain(delta) = CE context - CE reveal{v+delta};   joint gain = CE context - CE raster chain, per cell.   Unary = the better of context and reveal{}.
Null: the same reveal model trained and tested on labels SAMPLED from the context model (true gain 0).
GATE, fixed before running: stop the quantum module if pair gain at distance 1 GIVEN THE WHOLE PHOTO (context) < .1 nats.
  q0.py extract <arch> <g>;  q0.py fit <g> <seed>"""
import sys, os, io, json, math, time, zipfile, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = '/cs/research/pplv/comp_bridge/qclip/data/mscoco/'; PZ = R + 'panoptic/panoptic_annotations_trainval2017.zip'; OUT = 'out/gg/q0/'; os.makedirs(OUT, exist_ok=True)
NTR, NVA = 30000, 2000
MEAN, STD = np.array([.48145466, .4578275, .40821073], 'f'), np.array([.26862954, .26130258, .27577711], 'f')
Z = {}
def zf(p):
    k = (os.getpid(), p)
    if k not in Z: Z[k] = zipfile.ZipFile(p)
    return Z[k]
def work(a):
    from PIL import Image
    split, fn, segs, g = a
    im = Image.open(io.BytesIO(zf(R + f'raw/images/{split}.zip').read(f'{split}/{fn}'))).convert('RGB'); W, H = im.size; s = 224 / min(W, H); w, h = max(224, round(W * s)), max(224, round(H * s)); l, t = (w - 224) // 2, (h - 224) // 2
    x = np.asarray(im.resize((w, h), Image.BICUBIC).crop((l, t, l + 224, t + 224)))
    m = Image.open(io.BytesIO(zf(R + f'panoptic/panoptic_{split}.zip').read(f'panoptic_{split}/{fn[:-4]}.png'))).convert('RGB').resize((w, h), Image.NEAREST).crop((l, t, l + 224, t + 224))
    m = np.asarray(m).astype(np.int64); ids = m[..., 0] + 256 * m[..., 1] + 65536 * m[..., 2]; lab = np.zeros_like(ids)
    for i, c in segs: lab[ids == i] = c
    c = 224 // g; cells = lab.reshape(g, c, g, c).transpose(0, 2, 1, 3).reshape(g * g, -1)
    return x, np.array([np.bincount(z, minlength=134).argmax() for z in cells], np.int16)

if sys.argv[1] == 'extract':
    import multiprocessing as mp
    arch, g = sys.argv[2], int(sys.argv[3]); Zp = zipfile.ZipFile(PZ)
    jobs = []
    for split, n in (('train2017', NTR + NVA), ('val2017', 5000)):
        J = json.loads(Zp.read(f'annotations/panoptic_{split}.json')); cat = {c['id']: i + 1 for i, c in enumerate(sorted(J['categories'], key=lambda c: c['id']))}
        if not os.path.exists(R + f'panoptic/panoptic_{split}.zip'): Zp.extract(f'annotations/panoptic_{split}.zip', '/tmp/q0_x'); raise SystemExit('inner zip missing')
        an = sorted(J['annotations'], key=lambda a: a['image_id']); random.Random(0).shuffle(an)
        jobs += [(split, a['file_name'][:-4] + '.jpg', [(s['id'], cat[s['category_id']]) for s in a['segments_info']], g) for a in an[:n]]
    names = [None] * 134
    for c in J['categories']: names[cat[c['id']]] = c['name']
    pool = mp.get_context('fork').Pool(8); it = pool.imap(work, jobs, chunksize=16)       # forked before CUDA starts
    import clip
    m, _ = clip.load(arch, device='cuda'); v = m.visual.float().eval(); blk = v.transformer.resblocks[-1]; keep = {}; blk.register_forward_pre_hook(lambda _, i: keep.update(x=i[0]))
    X = torch.zeros(len(jobs), g * g, v.conv1.out_channels, dtype=torch.float16); Y = torch.zeros(len(jobs), g * g, dtype=torch.int16); mu, sd = torch.tensor(MEAN).cuda(), torch.tensor(STD).cuda(); t0 = time.time(); buf = []; k = 0
    def flush():
        global k, buf
        x = (torch.from_numpy(np.stack([b[0] for b in buf])).cuda().float() / 255 - mu) / sd
        with torch.no_grad(): v(x.permute(0, 3, 1, 2))
        X[k:k + len(buf)] = keep['x'][1:].permute(1, 0, 2).half().cpu(); Y[k:k + len(buf)] = torch.from_numpy(np.stack([b[1] for b in buf])); k += len(buf); buf = []
    for i, r in enumerate(it):
        buf.append(r)
        if len(buf) == 256: flush()
        if i % 5000 == 0: print(i, f'{time.time() - t0:.0f}s', flush=True)
    if buf: flush()
    torch.save(dict(X=X, Y=Y, names=names, last={n: p.cpu() for n, p in blk.state_dict().items()}, ln_post={n: p.cpu() for n, p in v.ln_post.state_dict().items()}, proj=v.proj.detach().cpu()), f'{OUT}feat_{g}.pt')
    print('labelled cells', (Y > 0).float().mean().item(), 'k', k, 'DONE')

class Net(nn.Module):
    def __init__(s, din, g, d=384, L=4):
        super().__init__(); s.inp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d)); s.pos = nn.Parameter(torch.randn(g * g, d) * .02); s.lab = nn.Embedding(135, d); nn.init.normal_(s.lab.weight, std=.02)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 4 * d, .1, 'gelu', batch_first=True, norm_first=True), L, enable_nested_tensor=False); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 134))
    def forward(s, x, r=None):                                                                  # r [B, N] shown label (0 = hidden)
        h = s.inp(x) + s.pos
        if r is not None: h = h + s.lab(r)
        return s.out(s.tr(h))
class Loc(nn.Module):
    def __init__(s, din, g, d=768):
        super().__init__(); s.pos = nn.Parameter(torch.zeros(g * g, din)); s.f = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, 134))
    def forward(s, x, r=None): return s.f(x + s.pos)

if sys.argv[1] == 'fit':
    g, seed = int(sys.argv[2]), int(sys.argv[3]); torch.manual_seed(seed); dev = 'cuda'; N = g * g; Q = torch.load(f'{OUT}feat_{g}.pt', weights_only=False); Y = Q['Y'].long().to(dev); t0 = time.time()
    L = Q['last']; w = 768
    def feats(i):                                                                               # [last-block input | MaskCLIP value projection]
        x = Q['X'][i.cpu()].to(dev).float(); z = F.layer_norm(x, (w,), L['ln_1.weight'].float().to(dev), L['ln_1.bias'].float().to(dev))
        val = F.linear(z, L['attn.in_proj_weight'][2 * w:].float().to(dev), L['attn.in_proj_bias'][2 * w:].float().to(dev)); o = F.linear(val, L['attn.out_proj.weight'].float().to(dev), L['attn.out_proj.bias'].float().to(dev))
        o = F.layer_norm(o, (w,), Q['ln_post']['weight'].float().to(dev), Q['ln_post']['bias'].float().to(dev)) @ Q['proj'].float().to(dev); return torch.cat([x, o], -1)
    tr, va, te = torch.arange(NTR), torch.arange(NTR, NTR + NVA), torch.arange(NTR + NVA, len(Y)); din = w + Q['proj'].shape[1]
    def shown(y, mode):                                                                         # -> shown labels, target mask
        B = len(y); ok = y > 0
        if mode == 'none': R_ = torch.zeros_like(ok)
        elif mode == 'one': R_ = torch.zeros_like(ok).scatter_(1, torch.randint(N, (B, 1), device=dev), True)
        elif mode == 'rand': R_ = torch.rand(B, N, device=dev) < torch.rand(B, 1, device=dev)
        else: R_ = torch.arange(N, device=dev)[None] < torch.randint(N, (B, 1), device=dev)
        return torch.where(R_, y, torch.zeros_like(y)), ok & ~R_
    def ce(net, x, y, r=None): return F.cross_entropy(net(x, r).float().transpose(1, 2), y, reduction='none')
    def valloss(net, rev, Yl):
        net.eval(); s = c = 0; rs, rg = torch.get_rng_state(), torch.cuda.get_rng_state(); torch.manual_seed(1)
        with torch.no_grad():
            for i in va.split(500):
                x, y = feats(i), Yl[i.to(dev)]
                for md in (('none', 'one', 'rand', 'pre') if rev else ('none',)):
                    r, k = shown(y, md); l = ce(net, x, y, r if rev else None); s += l[k].sum().item(); c += k.sum().item()
        torch.set_rng_state(rs); torch.cuda.set_rng_state(rg); net.train(); return s / c
    def train(kind, Yl, ep):
        torch.manual_seed(seed); rev = kind == 'reveal'; net = (Loc if kind == 'local' else Net)(din, g).to(dev); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=.05); bs = 256; T = ep * (NTR // bs); st = 0; best = (1e9, None, 0)
        for e in range(ep):
            for i in torch.randperm(NTR)[:NTR // bs * bs].split(bs):
                for gr in opt.param_groups: gr['lr'] = 3e-4 * min(1, st / 200) * .5 * (1 + math.cos(math.pi * st / T))
                x, y = feats(i), Yl[i.to(dev)]
                if rev:
                    a = [shown(y[q], md) for q, md in zip(torch.arange(bs, device=dev).chunk(4), ('none', 'one', 'rand', 'pre'))]; r = torch.cat([u[0] for u in a]); k = torch.cat([u[1] for u in a])
                else: r, k = None, y > 0
                with torch.autocast('cuda', dtype=torch.bfloat16): lo = net(x, r)
                l = F.cross_entropy(lo.float().transpose(1, 2), y, reduction='none'); loss = l[k].mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); st += 1
            q = valloss(net, rev, Yl)
            if q < best[0]: best = (q, {n: p.detach().clone() for n, p in net.state_dict().items()}, e)
        net.load_state_dict(best[1]); net.eval(); print(kind, 'best epoch', best[2], 'of', ep, 'val', round(best[0], 4), f'{time.time() - t0:.0f}s', flush=True); return net
    @torch.no_grad()
    def table(net, Yl, mode):
        """test CE per cell [I, N]; mode None | 'none' | 'chain' | (dy, dx) (nan where the shown cell is missing/unlabelled)"""
        o = []
        for i in te.split(250):
            x, y = feats(i), Yl[i.to(dev)]
            if mode is None: l = ce(net, x, y)
            elif mode == 'none': l = ce(net, x, y, torch.zeros_like(y))
            else:
                l = torch.full(y.shape, float('nan'), device=dev)
                for v in range(N):
                    if mode == 'chain': r = torch.where(torch.arange(N, device=dev)[None] < v, y, torch.zeros_like(y)); good = torch.ones(len(y), dtype=torch.bool, device=dev)
                    else:
                        a, b = v // g + mode[0], v % g + mode[1]
                        if not (0 <= a < g and 0 <= b < g): continue
                        u = a * g + b; r = torch.zeros_like(y); r[:, u] = y[:, u]; good = y[:, u] > 0
                    l[:, v] = torch.where(good, ce(net, x, y, r)[:, v], l[:, v])
            o.append(torch.where(y > 0, l, torch.full_like(l, float('nan'))))
        return torch.cat(o)
    def gain(a, b):                                                                             # image-clustered mean and 95% interval of a - b on common cells
        d = (a - b); k = ~d.isnan(); s, c = torch.where(k, d, torch.zeros_like(d)).sum(1).double().cpu(), k.sum(1).double().cpu(); r = torch.randint(len(s), (1000, len(s))); b_ = s[r].sum(1) / c[r].sum(1)
        return [round((s.sum() / c.sum()).item(), 4), round(b_.quantile(.025).item(), 4), round(b_.quantile(.975).item(), 4)]
    out = {'g': g, 'seed': seed}; ep = int(os.environ.get('EP', 15)); mean = lambda a: round(a[~a.isnan()].mean().item(), 4); D_ = {1: [(0, 1), (1, 0), (0, -1), (-1, 0)], 2: [(0, 2), (2, 0)], 3: [(0, 3), (3, 0)], g - 2: [(0, g - 2), (g - 2, 0)]}
    def report(ctx, rev, Yl, loc=None):
        a, b = table(ctx, Yl, None), table(rev, Yl, 'none'); un = a if mean(a) <= mean(b) else b; r = {'CE_context': mean(a), 'CE_reveal_none': mean(b)}; ch = table(rev, Yl, 'chain'); r['CE_chain'] = mean(ch); r['joint_gain_per_cell'] = gain(un, ch)
        if loc is not None: lo = table(loc, Yl, None); r['CE_local'] = mean(lo); r['joint_gain_vs_local'] = gain(lo, ch)
        for dist, ds in D_.items():
            p = [table(rev, Yl, dd) for dd in ds]; r[f'pair_gain_d{dist}'] = gain(torch.cat([un] * len(ds)), torch.cat(p))
            if loc is not None: r[f'pair_gain_vs_local_d{dist}'] = gain(torch.cat([lo] * len(ds)), torch.cat(p))
        return r
    loc = train('local', Y, ep); ctx = train('context', Y, ep); rev = train('reveal', Y, 2 * ep); out['real'] = report(ctx, rev, Y, loc); print(json.dumps(out['real']), flush=True)
    s = [];
    with torch.no_grad():
        for i in torch.arange(len(Y)).split(500): lo = ctx(feats(i)).float(); lo[..., 0] = -1e9; s.append(torch.distributions.Categorical(logits=lo).sample())
    Ys = torch.where(Y > 0, torch.cat(s), Y); del loc
    # null: labels drawn independently per cell from the context model
    c2 = train('context', Ys, ep); r2 = train('reveal', Ys, 2 * ep); out['null'] = report(c2, r2, Ys); print('null', json.dumps(out['null']), flush=True)
    json.dump(out, open(f'{OUT}q0_g{g}_s{seed}.json', 'w'), indent=1); print('DONE', f'{time.time() - t0:.0f}s')
