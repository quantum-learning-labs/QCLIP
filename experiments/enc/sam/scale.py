"""Region states for all captioned COCO photos and the three caption cells (reports/2026-12-29_weak_pair.md, 'More captions').  scale.py feat [limit] | cells"""
import os, sys, io, json, pickle, random, collections, time, zipfile, numpy as np
GG = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; S0 = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; T = '/tmp/tlimback_scale/'; HERE = os.path.dirname(os.path.abspath(__file__)); cmd = sys.argv[1]; lim = int(sys.argv[2]) if len(sys.argv) > 2 else None; os.makedirs(T, mode=0o700, exist_ok=True)
class Pre:
    """two resized copies made by a worker, handed to feats() in place of a PIL image"""
    def __init__(s, a, b): s.d = {448: a, 392: b}
    def resize(s, z, _): return s.d[z[0]]
_z = {}
def work(c):
    from PIL import Image; z = _z.get(os.getpid()) or _z.setdefault(os.getpid(), zipfile.ZipFile(GG + 'data/mscoco/raw/images/train2017.zip')); i = Image.open(io.BytesIO(z.read(f'train2017/{c:012d}.jpg'))).convert('RGB'); return np.asarray(i.resize((448, 448), Image.BICUBIC)), np.asarray(i.resize((392, 392), Image.BICUBIC))
def iou(a, b): w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return w / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w)
if __name__ == '__main__':
    import multiprocessing as mp; pool = mp.get_context('fork').Pool(14) if cmd == 'feat' else None
    os.environ['ENC_FEATS'] = '/tmp/tlimback_enc/'; sys.argv = ['x', S0 + 'regs', S0 + 'joint', 'x']; sys.path.insert(0, HERE); import torch, torch.nn.functional as F, joint as Jn, ptr, gg as G; from ptr import K, dev, L; from PIL import Image
    imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; coco = {r: c for c, r in imtr.items()}; full = torch.load(K.OUT + 'items.pt', weights_only=False); meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}
    st = pickle.load(open(G.ST, 'rb')); C = {}
    for f, k in (('train', 'train'), ('val_holdout', 'val')): ids = [int(i) for i in pickle.load(open(f'data/mscoco/processed/tn/{f}.pkl', 'rb'))['image_id']]; assert len(ids) == len(st[k]); C.update({imtr[i]: ss for i, ss in zip(ids, st[k]) if i in imtr})
    test = {imtr[int(meta[x['i']]['coco_id'])] for x in json.load(open(S0 + 'fresh_items.json'))}; [test.update(full[k]['row'].tolist()) for k in ('old', 'select', 'sealed')]; first, held = [r for r in full['train'][:9500] if r in C], [r for r in full['held'][:500] if r in C]; assert not (set(first) | set(held)) & test
    rest = sorted(set(C) - test - set(first) - set(held)); random.Random(0).shuffle(rest); rows = first + rest + held
    if cmd == 'feat':
        rows = rows[:lim] if lim else rows; W = dict(K=K, dev=dev, torch=torch, F=F, sys=sys, np=np, Image=Image); exec('@torch.no_grad()\ndef feats' + open(HERE + '/group.py').read().split('@torch.no_grad()\ndef feats')[1].split('def prep')[0], W); lab, t0 = {}, time.time(); inv = {}
        for i, m in meta.items():
            r = imtr.get(int(m['coco_id'])) if m.get('coco_id') else None
            if r is not None: inv[i] = r
        want = set(rows)
        for im in json.load(open('data/vg/raw/relationships.json')):
            i = int(im['image_id']); r = inv.get(i)
            if r not in want or r in lab: continue
            node, m = [], meta[i]
            for q in im['relationships']:
                for o in (q['subject'], q['object']):
                    n, b = (o.get('name') or (o.get('names') or [''])[0]).lower().strip(), (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])
                    if not any(n == a and iou(b, c) > .5 for a, c in node): node.append((n, b))
            if node: lab[r] = [[b[0] / m['width'], b[1] / m['height'], b[2] / m['width'], b[3] / m['height']] for _, b in node[:24]]
        N = len(rows); B, V = torch.zeros(N, 36, 4), torch.zeros(N, 36, dtype=torch.bool); rt = torch.tensor(rows); B[:, :12], V[:, :12] = full['det']['box'][rt].float(), full['det']['mask'][rt]
        for i, r in enumerate(rows):
            if r in lab: b = torch.tensor(lab[r]); B[i, 12:12 + len(b)], V[i, 12:12 + len(b)] = b, True
        B = B.clamp(0, 1); X = torch.zeros(N, 36, 256, dtype=torch.float16); it = pool.imap(work, [coco[r] for r in rows], chunksize=16); print('photos', N, 'with labels', len(lab), f'{time.time() - t0:.0f}s', flush=True)
        for k in range(0, N, 4096):
            m = min(4096, N - k); raw = W['feats']([Pre(*next(it)) for _ in range(m)])
            for j in torch.arange(m).split(256): b = B[k + j].to(dev); a, h = K.profile(b[..., 1] * L, b[..., 3] * L, L), K.profile(b[..., 0] * L, b[..., 2] * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X[k + j] = F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), raw[j].to(dev).float()), dim=-1).flatten(2).half().cpu()
            print(k + m, f'{time.time() - t0:.0f}s', flush=True)
        o = torch.load(S0 + 'weak_rows.pt'); at = {r: i for i, r in enumerate(o['rows'].tolist())}; q = [(i, at[r]) for i, r in enumerate(rows[:300]) if r in at]; a, b = X[[x[0] for x in q], 12:].float(), o['X'][[x[1] for x in q]].float(); v = V[[x[0] for x in q], 12:] & o['V'][[x[1] for x in q]]; e = ((a - b)[v].norm() / b[v].norm()).item(); print(f'labelled-region states against weak_rows.pt, {len(q)} photos: relative difference {e:.4f}'); assert e < .01
        torch.save(dict(rows=rt, X=X, B=B, V=V, held=len(held), first=len(first)), T + ('smoke.pt' if lim else 'feat.pt')); pool.terminate(); print('FEAT DONE', f'{time.time() - t0:.0f}s')
    else:
        d = torch.load(T + 'feat.pt'); assert d['rows'].tolist() == rows; cn, ct = collections.Counter(), collections.Counter()
        for ss in st['train']:
            for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
        Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); d0 = torch.load(Jn.DATA, mmap=True); assert (len(Vn), len(Vt)) == (d0['nn'], d0['nt']); tid, f1 = {}, []
        def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.split() if w not in ('the', 'a', 'an')][:4]; return tuple(t + [-1] * (4 - len(t)))
        for x in rows:
            q = set()
            for s in C[x]:
                for a, p, b in s['frames']:
                    n1, n2, t = Vn(s['nouns'][a]), Vn(s['nouns'][b]), tok(p)
                    if n1 and n2 and max(t) > 0: q.add(tid.setdefault((n1, n2, *t), len(tid)))
            f1.append(sorted(q))
        n, nh = len(rows), d['held']; two = d['V'][:, 12:].sum(1) >= 2; dt = d['V'][:, :12].sum(1) >= 2; tr = torch.tensor(list(tid)); print('photos', n, 'facts per photo', sum(map(len, f1)) / n, 'triples', len(tid), 'labelled', int(two.sum()), 'two detector boxes', int(dt.sum()))
        cut = lambda keep: [f if keep(i) else [] for i, f in enumerate(f1)]; h = lambda i: i >= n - nh
        for k, sl, f in (('D1', slice(0, 12), cut(lambda i: (i < d['first'] or h(i)) and dt[i])), ('D2', slice(0, 12), cut(lambda i: dt[i])), ('L2', slice(12, 36), cut(lambda i: two[i]))): torch.save(dict(X=d['X'][:, sl].clone(), B=d['B'][:, sl].clone(), V=d['V'][:, sl].clone(), f1=f, f2=[[] for _ in f], triple=tr, ntr=n - nh, nn=len(Vn), nt=len(Vt)), f'{T}weak_{k}.pt'); print(k, 'photos', sum(bool(q) for q in f[:n - nh]), 'held', sum(bool(q) for q in f[n - nh:]))
        print('SCALE CELLS DONE')
