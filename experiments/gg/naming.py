"""Can objects be named from features pooled out of ONE pass over the photo (needed for detector-free windows) as well as from separate crops?  Linear softmax over the 400 commonest VG names, true boxes, trained on one half of
the photos and tested on the other (both ways); top-1, also by object size.  Features saved by joint.py + B/32 crops (what GG uses now).  -> out/gg/probe/naming.json"""
import torch, random, collections, json, torch.nn as nn, torch.nn.functional as F
O = 'out/gg/probe/'; dev = 'cuda'; P = torch.load(O + 'data.pt', weights_only=False); X = torch.load(O + 'joint.pt', weights_only=False); bx = torch.tensor(X['bx']); g = P['G'][bx]; nm, img = {}, {}
for a, b, p, s, o, i in P['rel']: nm[a] = s; nm[b] = o; img[a] = img[b] = i
c = collections.Counter(nm[b] for b in X['bx']); V = {w: k for k, (w, _) in enumerate(c.most_common(400))}; y = torch.tensor([V.get(nm[b], -1) for b in X['bx']]); im = sorted({img[b] for b in X['bx']}); random.Random(0).shuffle(im); h = set(im[:len(im) // 2]); half = torch.tensor([img[b] in h for b in X['bx']])
ar = g[:, 2] * g[:, 3]; print('objects', int((y >= 0).sum()), 'names', len(V), 'most common share %.3f' % (torch.bincount(y[y >= 0]).max() / (y >= 0).sum()))
def pca(x, d): x = x.float(); mu = x.mean(0); w, U = torch.linalg.eigh(((x - mu).T @ (x - mu) / len(x)).double()); print('  PCA', d, 'variance kept %.3f' % (w[-d:].sum() / w.sum())); return F.normalize((x - mu) @ U[:, -d:].float(), dim=-1)
FE = {'B/32 separate crops (now)': P['X'][bx].float(), 'B/16 separate crops': X['sep'].float(), 'B/16 photo 224': X['roi'].float(), 'B/16 photo 448': X['roi448'].float(), 'B/16 photo 448, PCA 128': pca(X['roi448'], 128), 'B/16 photo 448, PCA 256': pca(X['roi448'], 256)}; R = {}
for n, x in FE.items():
    ok = torch.zeros(len(y))
    for f in (True, False):
        tr, te = (y >= 0) & (half == f), (y >= 0) & (half != f); a = x[tr]; mu, sd = a.mean(0), a.std(0) + 1e-6; a = ((a - mu) / sd).to(dev); b = ((x[te] - mu) / sd).to(dev); t = y[tr].to(dev); torch.manual_seed(0); m = nn.Linear(x.shape[1], len(V)).to(dev); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
        for e in range(8):
            for i in torch.randperm(len(t), device=dev).split(1024): l = F.cross_entropy(m(a[i]), t[i], label_smoothing=.1); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad(): ok[te] = (m(b).argmax(-1).cpu() == y[te]).float()
    k = y >= 0; R[n] = {s: round(ok[k & q].mean().item(), 3) for s, q in (('all', ar > 0), ('area < 2%', ar < .02), ('2-10%', (ar >= .02) & (ar < .1)), ('> 10%', ar >= .1))}; print(f'{n:28s}', R[n], flush=True)
json.dump(R, open(O + 'naming.json', 'w'), indent=1); print('NAMING DONE')
