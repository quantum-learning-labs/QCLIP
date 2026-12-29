"""Two instances of a noun, two facts each (reports/2026-12-28_two_instances.md).  group.py <regs dir (unused)> <joint out> prep | score"""
import os, sys, io, json, zipfile, collections, time, numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); E = os.path.abspath(HERE + '/../../..'); A = sys.argv[:]
import joint as Jn; import ptr; from ptr import K, dev, L; import gg as G   # joint first: the gg folder has a joint.py too
from PIL import Image
O = A[2]; FR = os.environ.get('FRESH'); DATA = f'{E}/out/enc/sam/group' + (os.environ.get('GDATA', '_fresh.pt') if FR else '.pt'); D0 = ptr.data(); IT = json.load(open(FR or 'out/gg/vgx/group_items.json')); meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}
imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; bad = set(D0['train']) | set(D0['held']); crow = lambda i: imtr.get(int(meta[i]['coco_id'])) if meta[i].get('coco_id') else None
IT = [x for x in IT if x['pool'] == 0]; n0 = len(IT); IT = [x for x in IT if crow(x['i']) not in bad]; ids = sorted({x['i'] for x in IT}); print('items', n0, 'kept', len(IT), 'photos', len(ids), flush=True)
@torch.no_grad()
def feats(ims):
    """28 x 28 states [n, 784, 2, 128], copied from maskfeat.py"""
    import clip; sys.path.insert(0, 'out/gg/dino/hub/dinov2'); from dinov2.hub.backbones import dinov2_vitb14
    v = clip.load('ViT-B/16', device=dev)[0].visual.eval(); m = dinov2_vitb14(pretrained=False); m.load_state_dict(torch.load('out/gg/dino/dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True)); m = m.to(dev).eval(); T3 = lambda x: torch.tensor(x, device=dev)
    pe = v.positional_embedding.detach().float(); pe = torch.cat([pe[:1], F.interpolate(pe[1:].reshape(1, 14, 14, -1).permute(0, 3, 1, 2), size=(28, 28), mode='bicubic').permute(0, 2, 3, 1).reshape(784, -1)]).half(); C, B = torch.load('out/gg/grid/basis.pt', map_location=dev), torch.load('out/gg/dino/basis.pt', map_location=dev); out = []
    for k in range(0, len(ims), 32):
        x, y = [torch.from_numpy(np.stack([np.asarray(i.resize((s, s), Image.BICUBIC)) for i in ims[k:k + 32]])).to(dev).float() / 255 for s in (448, 392)]
        x = v.conv1(((x - T3([.48145466, .4578275, .40821073])) / T3([.26862954, .26130258, .27577711])).permute(0, 3, 1, 2).half()).flatten(2).permute(0, 2, 1); x = v.ln_pre(torch.cat([v.class_embedding.half().expand(len(x), 1, -1), x], 1) + pe).permute(1, 0, 2)
        for b in v.transformer.resblocks[:-1]: x = b(x)
        c = (x.permute(1, 0, 2)[:, 1:].float() - C['mu']) @ C['U']
        with torch.autocast('cuda', dtype=torch.float16): d = m.forward_features(((y - T3([.485, .456, .406])) / T3([.229, .224, .225])).permute(0, 3, 1, 2))['x_norm_patchtokens'].float()
        out.append(torch.stack([c, (d - B['mu']) @ B['U']], 2).half().cpu())
    return torch.cat(out)
def prep():
    if FR:
        z = zipfile.ZipFile('data/mscoco/raw/images/train2017.zip'); d = D0['det']; X = [feats([Image.open(io.BytesIO(z.read(f"train2017/{int(meta[i]['coco_id']):012d}.jpg"))).convert('RGB') for i in ids[k:k + 256]]) for k in range(0, len(ids), 256)]
        K.save(dict(ids=ids, X=torch.cat(X), det={i: d['box'][crow(i)][d['mask'][crow(i)]].float() for i in ids}, sam={i: torch.zeros(0, 4) for i in ids}), DATA); return print('PREP DONE', flush=True)
    z = zipfile.ZipFile('data/vg/natural_pairs.zip'); im = {i: Image.open(io.BytesIO(z.read(f'{i}.jpg'))).convert('RGB') for i in ids}
    cz = zipfile.ZipFile('data/mscoco/raw/images/train2017.zip'); coco = {r: c for c, r in imtr.items()}; ff = '/tmp/tlimback_enc_sel/'; rr = torch.load(ff + 'rows.pt')['rows'].tolist()[:32]; st = [torch.from_numpy(np.load(ff + k + '.npy', mmap_mode='c')[:32]).float() for k in ('clip', 'dino')]
    q = feats([Image.open(io.BytesIO(cz.read(f'train2017/{coco[r]:012d}.jpg'))).convert('RGB') for r in rr]).float(); print('my states against the stored ones, relative difference: clip %.4f dino %.4f' % tuple(((q[:, :, j] - st[j]).norm() / st[j].norm()).item() for j in (0, 1)), flush=True)
    X = feats([im[i] for i in ids]); g = torch.load('data/react/graphs_vgx.pt', map_location='cpu', weights_only=False); at = {int(k): int(v) for k, v in torch.load('data/react/img_vgx.pt', weights_only=False).items()}; sz = torch.load('out/gg/grid/size_vgx.pt', map_location='cpu', weights_only=False); det = {}
    for i in ids: r = at[i]; assert int(g['key'][r]) == i; a, b = int(g['obj_start'][r]), int(g['obj_start'][r + 1]); o = g['obj_score'][a:b].argsort(descending=True)[:12]; det[i] = (g['obj_box'][a:b][o] / sz[r].repeat(2)).float().clamp(0, 1)
    s = open(HERE + '/regs.py').read().split('det = lambda r')[0]; sys.argv = ['regs.py', f'{E}/out/enc/sam/regs_group', f'{E}/out/enc/sam']; os.environ['SET'] = 'select'; W = dict(__name__='regs'); exec(s, W)
    def photo(i): p = im[i]; s = 1024 / max(p.size); return i, np.array(p.resize(tuple(int(v * s + .5) for v in p.size), Image.BILINEAR))
    W['photo'] = photo; sam, t0 = {}, time.time()
    for k, (i, x) in enumerate(W['stream'](ids)):
        r = W['regions'](x); sam[i] = torch.zeros(0, 4) if r is None else r[0][W['choose'](r, det[i].to(dev))[0]].cpu()[:38]
        if k % 100 == 99: print(k + 1, f'{(time.time() - t0) / (k + 1):.2f} s/photo', flush=True)
    K.save(dict(ids=ids, X=X, det=det, sam=sam, size={i: im[i].size for i in ids}), DATA); print('PREP DONE', flush=True)
def score():
    import pickle
    P = torch.load(DATA); d0 = torch.load(Jn.DATA); st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); assert (len(Vn), len(Vt)) == (d0['nn'], d0['nt'])
    def N(w): w = str(w).lower().strip(); return Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w)
    def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.lower().split() if w not in ('the', 'a', 'an')][:4]; return t + [-1] * (4 - len(t))
    at = {i: k for k, i in enumerate(P['ids'])}; n = len(IT); ph = torch.tensor([at[x['i']] for x in IT]); noun = torch.tensor([[[N(x['noun']), N(f['o'])] for f in x['facts']] for x in IT]); pred = torch.tensor([[tok(f['p']) for f in x['facts']] for x in IT]); known = (noun > 0).all(2).all(1) & (pred.max(2).values > 0).all(1); print('items with every word known', int(known.sum()), 'of', n)
    fr = lambda b, s: [b[0] / s[0], b[1] / s[1], (b[0] + b[2]) / s[0], (b[1] + b[3]) / s[1]]; T = [torch.tensor([fr(b, x['size']) for b in [*x['men'], *(f['box'] for f in x['facts'])]]).clamp(0, 1) for x in IT]
    KEEP = {}
    def regs(kind):
        full = [torch.cat([P['det'][x['i']], P['sam'][x['i']]]) for x in IT]; q = [K.iou(t[:, None], f[None]) for t, f in zip(T, full)]
        if kind == 'snap':
            c = [z.max(1).values >= .5 for z in q]; m = torch.tensor([bool(z[:-4].all()) for z in c]); o = torch.stack([z[-4:] for z in c]); KEEP['all boxed'] = m & o.all(1); KEEP['instances + 3 objects'] = m & (o.sum(1) >= 3)
            print(f'boxes per item {sum(map(len, c)) / n:.1f}; with a region at IoU .5: all instances {m.float().mean():.3f}, an object {o.float().mean():.3f}, everything {KEEP["all boxed"].float().mean():.3f}')
        l = [f[z.argmax(1).unique()] for f, z in zip(full, q)] if kind == 'snap' else [torch.cat([t, f]) for t, f in zip(T, full)] if kind == 'mix' else T if kind == 'true' else [torch.cat([P['det'][x['i']], P['sam'][x['i']]]) if kind == 'sam' else P['det'][x['i']] for x in IT]; m = max(map(len, l)); b, v = torch.zeros(n, m, 4), torch.zeros(n, m, dtype=torch.bool)
        for i, q in enumerate(l): b[i, :len(q)], v[i, :len(q)] = q, True
        X = []
        for j in torch.arange(n).split(64): a, h = K.profile(b[j][..., 1].to(dev) * L, b[j][..., 3].to(dev) * L, L), K.profile(b[j][..., 0].to(dev) * L, b[j][..., 2].to(dev) * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), P['X'][ph[j]].to(dev).float()), dim=-1).flatten(2))
        return torch.cat(X), b.to(dev), v.to(dev)
    PA, WT = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], torch.tensor([1., 1., -.5, -.5, -.5, -.5], device=dev, dtype=torch.float64)
    @torch.no_grad()
    def D(M, R, sh, hand):
        out = []
        for j in torch.arange(n, device=dev).split(64):
            i = (j + sh) % n if sh else j; x, b, v = (z[i] for z in R); S, base = [], None
            for f in range(4):
                nn_, p = noun[j.cpu(), f].to(dev), pred[j.cpu(), f].to(dev); s = M(x, b, v, nn_, p).double()
                if hand: c, w = (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]; gap = ((c[:, :, None] - c[:, None]).abs() - (w[:, :, None] + w[:, None]) / 2).clamp(min=0).norm(dim=-1); s = s - 2 * gap / (w[..., 0] * w[..., 1]).clamp(min=1e-4).sqrt()[:, :, None]
                S.append(torch.logsumexp(s, 2))
            z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); base = ((M.h(z) * M.E(noun[j.cpu(), 0, 0].to(dev))[:, None]).sum(-1) + M.g(z)[..., 0]).double()
            out.append(torch.stack([torch.logsumexp((S[a] + S[c] - base).masked_fill(~v, -1e9), 1) for a, c in PA], 1) @ WT)
        return torch.cat(out)
    acc = lambda d: ((d > 1e-6).double() + .5 * (d.abs() <= 1e-6)).cpu(); inv = ph.unique(return_inverse=True)[1]; u = int(inv.max()) + 1; B = torch.randint(u, (10000, u), generator=torch.Generator().manual_seed(0)); cnt = torch.zeros(10000, u).scatter_add_(1, B, torch.ones(B.shape))[:, inv].double()
    def ci(v, k=None): w = cnt * (torch.ones(n) if k is None else k.float()).double(); q = ((w @ v) / w.sum(1)).quantile(torch.tensor([.025, .975]).double()); m = v.mean() if k is None else v[k].mean(); return f'{m:+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]', m.item(), q[0].item()
    Z, KINDS = {}, A[4].split(',') if len(A) > 4 else ['sam', 'det', 'true']
    for kind in KINDS:
        R = regs(kind)
        for a in ('I', 'C', 'J', 'H') + (('Jg', 'Ja') if FR else ()):
            r, w, md = [], [], []
            for s in range(3):
                m = 'C' if a == 'H' else a[0]; M = Jn.Joint(d0['nn'], d0['nt'], m).to(dev); M.load_state_dict(torch.load(f'{O}/{m}_s{s}.pt', map_location=dev)['model']); M.eval()
                if a in ('Jg', 'Ja'): k_ = M.r[-1].out_features // 2; q_ = slice(k_, None) if a == 'Jg' else slice(0, k_); M.r[-1].weight.data[q_] = 0; M.r[-1].bias.data[q_] = 0
                d = D(M, R, 0, a == 'H'); r.append(acc(d)); md.append(d.abs().mean().item()); w.append(torch.stack([acc(D(M, R, k, a == 'H')) for k in (1, 7)]).mean(0))
            r, w = torch.stack(r).mean(0), torch.stack(w).mean(0); Z[kind, a] = (r, w); print(f'{kind:5s}{a}: right {ci(r)[0][1:]} other photo {w.mean():.3f} right - other {ci(r - w)[0]} | all words known {ci(r - w, known)[0]} | mean |D| {sum(md) / 3:.2g}' + ''.join(f' | {nm} n {int(k.sum())}: right {r[k].mean():.3f} diff {ci(r - w, k)[0]}' for nm, k in KEEP.items()), flush=True)
    if FR:
        for t, a, b, need in (('MARK 1, J - C, needs +.15', 'J', 'C', .15), ('MARK 2, J - H, needs > 0', 'J', 'H', 0.), ('Jg - C', 'Jg', 'C', None), ('Ja - C', 'Ja', 'C', None), ('J - Jg', 'J', 'Jg', None)): q, m, lo = ci(Z['true', a][0] - Z['true', b][0]); print(f'{t}, labelled boxes: {q}', '' if need is None else 'PASS' if m >= need and lo > 0 else 'MISS', '| with detector boxes added:', ci(Z['mix', a][0] - Z['mix', b][0])[0])
        torch.save((Z, KEEP), O + '/group' + os.environ.get('GDATA', '_fresh.pt')); return print('FRESH DONE')
    if len(A) > 4:
        for kd in KINDS: print(f'J - C on {kd}:', ci(Z[kd, 'J'][0] - Z[kd, 'C'][0])[0], ''.join(f' | {nm}: {ci(Z[kd, "J"][0] - Z[kd, "C"][0], k)[0]}' for nm, k in KEEP.items()))
        torch.save((Z, KEEP), O + '/group_' + '_'.join(KINDS) + '.pt'); return print('WHY DONE')
    s, m, lo = ci(Z['sam', 'J'][0] - Z['sam', 'J'][1]); print('MARK 1, J on sam, right - other photo >= +.05, lower limit > 0:', s, 'PASS' if m >= .05 and lo > 0 else 'MISS')
    for t, a, b in (('MARK 2, J - C on sam', ('sam', 'J'), ('sam', 'C')), ('MARK 3, H on sam - H on det', ('sam', 'H'), ('det', 'H')), ('J on sam - J on det', ('sam', 'J'), ('det', 'J')), ('J - H on sam', ('sam', 'J'), ('sam', 'H')), ('J - C on true', ('true', 'J'), ('true', 'C')), ('J - H on true', ('true', 'J'), ('true', 'H'))): s, m, lo = ci(Z[a][0] - Z[b][0]); print(f'{t}: {s}' + ((' PASS' if lo > 0 else ' MISS') if 'MARK' in t else ''))
    torch.save(Z, O + '/group.pt'); print('GROUP DONE')
if __name__ == '__main__': dict(prep=prep, score=score)[A[3]]()
