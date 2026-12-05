# Two-slot VQC on SVO-Probes (port of slot_vqc.py, ARO): caption "subject verb object" = noun states on two 3-qubit wires,
# verb = 6-qubit circuit on subject (x) object; image = MaskCLIP patch-mean feature -> LayerNorm -> trainable Linear ->
# 64 amplitudes on two 3-qubit slots. s = log |<V (x (x) y) | h>|; unit norm everywhere, no post-selection.
# Same v1 split (configs/data/svo-probes.yaml, assign) and the repo's own swap sets (build_swap_set, build_swap95), so test
# sets equal v1's: std (choose the image: pos vs neg), swap_full and swap95 (choose the caption on the positive image).
# Training: positives only, in-batch InfoNCE both directions, duplicate captions and duplicate images masked. No negatives.
import argparse, json, time, torch, yaml, pandas as pd, numpy as np
import torch.nn as nn, torch.nn.functional as F
from modules.data_pipeline.splits import assign
from modules.data_pipeline.datasets import build_swap_set, build_swap95

ap = argparse.ArgumentParser()
ap.add_argument('--tokens', required=True); ap.add_argument('--data', default='data/svo-probes'); ap.add_argument('--out', required=True)
ap.add_argument('--split_seed', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--L', type=int, default=12); ap.add_argument('--Lverb', type=int, default=12)
ap.add_argument('--lr', type=float, default=0.01); ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--epochs', type=int, default=80); ap.add_argument('--patience', type=int, default=15)
ap.add_argument('--ent', default='crz', choices=['crz', 'crzxx'])   # crzxx: + an XX-rotation ring per layer (non-diagonal, identity at 0)
ap.add_argument('--tau', type=float, default=0.25)
ap.add_argument('--anc_noun', type=int, default=0)   # post-selected ancillas on the noun state circuits too
ap.add_argument('--sel', default='cal', choices=['cal', 'raw'])   # val selection: (std + swap_full_calibrated)/2 or (std + swap_full)/2
ap.add_argument('--anc', type=int, default=0)
ap.add_argument('--wtxt', type=float, default=0.5)  # weight of the caption-choice direction (image -> caption) in InfoNCE; 0.5 = symmetric
ap.add_argument('--drop', type=float, default=0.0)   # dropout on the image feature (training only)
ap.add_argument('--wd', type=float, default=0.0)     # weight decay on the image map only (AdamW)
ap.add_argument('--ens', default='')                 # comma-separated checkpoints (same split): no training, evaluate the mean log-score   # post-selected ancilla qubits on the verb: caption norm p0 <= 1 = learned caption prior (M1)
ap.add_argument('--feat', default='maskclip', choices=['maskclip', 'pooled', 'both'])   # pooled = v1's CLIP image vector (image_embeddings.pt)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda'; CD = torch.complex64

# ---------------- data
pool = pd.read_pickle(f'{args.data}/processed/all.pkl')
spec = yaml.safe_load(open('configs/data/svo-probes.yaml'))['split']; spec['seed'] = args.split_seed
labels, record = assign(pool, spec); pool['split'] = labels
print('split', record['id'], record['rows'], flush=True)
tok = torch.load(args.tokens); id2row = {int(i): k for k, i in enumerate(tok['ids'].tolist())}
T = tok['tokens'].float().mean(1)                                   # per-image mean patch feature
if args.feat != 'maskclip':
    emb = torch.load(f'{args.data}/processed/image_embeddings.pt')
    Pm = torch.stack([emb[int(i)].float() if int(i) in emb else torch.zeros(T.shape[1]) for i in tok['ids'].tolist()])
    T = Pm if args.feat == 'pooled' else torch.cat([T, Pm], 1)
print('image feature', args.feat, tuple(T.shape), flush=True)
w = lambda x: str(x).strip().lower() if isinstance(x, str) and x.strip() else '<none>'
nouns, verbs = {}, {}
def enc(s, v, o, add):
    get = (lambda dct, k: dct.setdefault(k, len(dct))) if add else (lambda dct, k: dct.get(k, dct.setdefault(k, len(dct))))
    return (get(nouns, w(s)), get(verbs, w(v)), get(nouns, w(o)))
tr = pool[pool.split == 'train']
for r in tr.itertuples(): enc(r.subj, r.verb, r.obj, True)
def prep(df):
    df = df[df.pos_image_id.isin(id2row) & df.neg_image_id.isin(id2row)].copy()
    df['cap'] = [enc(r.subj, r.verb, r.obj, False) for r in df.itertuples()]
    df['pi'] = df.pos_image_id.map(id2row); df['ni'] = df.neg_image_id.map(id2row)
    return df.reset_index(drop=True)
def prep_swap(df):
    df = prep(df); df['swp'] = [(c[2], c[1], c[0]) for c in df.cap]; return df
sets = {s: prep(pool[pool.split == s]) for s in ['train', 'val', 'test']}
swaps = {'val_swap_full': prep_swap(build_swap_set(pool[pool.split == 'val'])), 'swap_full': prep_swap(build_swap_set(pool[pool.split == 'test'])),
         'swap95': prep_swap(build_swap95(pool[pool.split == 'test']))}
print('rows', {k: len(v) for k, v in sets.items()}, {k: len(v) for k, v in swaps.items()}, 'nouns/verbs', len(nouns), len(verbs),
      'no-object captions', int((pool.obj.map(w) == '<none>').sum()), flush=True)

# ---------------- model: qubit circuits (as slot_vqc.py)
NQ = 3; DIM = 2 ** NQ; NP_ENT = 5 if args.ent == 'crzxx' else 4
def bits(n): s = torch.arange(2 ** n); return torch.stack([(s >> (n - 1 - q)) & 1 for q in range(n)], 1).float()
BITS = {n: bits(n).to(dev) for n in (3, 4, 5, 6, 7, 8)}
def u3(t):
    th, ph, la = t[..., 0], t[..., 1], t[..., 2]
    c, s_ = torch.cos(th / 2).to(CD), torch.sin(th / 2).to(CD)
    e = lambda x: torch.exp(1j * x.to(CD))
    return torch.stack([torch.stack([c, -e(la) * s_], -1), torch.stack([e(ph) * s_, e(ph + la) * c], -1)], -2)
def circuit(prm, n):
    B, L = prm.shape[:2]; b = BITS[n]; U = None
    for l in range(L):
        g = u3(prm[:, l, :, :3]); K = g[:, 0]
        for q in range(1, n): K = torch.einsum('bij,bkl->bikjl', K, g[:, q]).reshape(B, 2 ** (q + 1), 2 ** (q + 1))
        ph = (prm[:, l, :, 3][:, None, :] * (b[None] * (torch.roll(b, -1, 1)[None] - 0.5))).sum(-1)
        Ul = torch.exp(1j * ph.to(CD))[:, :, None] * K
        if NP_ENT == 5:                                         # XX ring: prod_q exp(-i a_q/2 X_q X_q+1) (all commute)
            for q in range(n):
                a = prm[:, l, q, 4].to(CD); flip = (1 << (n - 1 - q)) | (1 << (n - 1 - (q + 1) % n))
                perm = torch.arange(2 ** n, device=prm.device) ^ flip
                Ul = torch.cos(a / 2)[:, None, None] * Ul - 1j * torch.sin(a / 2)[:, None, None] * Ul[:, perm, :]
        U = Ul if U is None else Ul @ U
    return U

class SlotSVO(nn.Module):
    def __init__(s):
        super().__init__()
        s.noun = nn.Parameter(torch.randn(len(nouns), args.L, NQ + args.anc_noun, NP_ENT))
        s.verb = nn.Parameter(torch.randn(len(verbs), args.Lverb, 2 * NQ + args.anc, NP_ENT) * 0.01)
        s.ln = nn.LayerNorm(T.shape[-1]); s.img = nn.Linear(T.shape[-1], 2 * DIM * DIM)
    def image(s, idx):
        v = torch.view_as_complex(s.img(F.dropout(s.ln(T[idx].to(dev)), args.drop, s.training)).reshape(len(idx), -1, 2).contiguous())
        return v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
    def text(s, caps):
        c = torch.tensor(caps, device=dev); ns = lambda i: circuit(s.noun[i], NQ + args.anc_noun)[:, :, 0].reshape(len(i), DIM, -1)[:, :, 0]
        xy = torch.einsum('ca,cb->cab', ns(c[:, 0]), ns(c[:, 2])).reshape(len(caps), -1)
        if args.anc:                                                # xy (x) |0..0>_anc, verb on 6+anc qubits, keep the anc = 0 branch
            xy = F.pad(xy[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(caps), -1)
            return torch.einsum('cxy,cy->cx', circuit(s.verb[c[:, 1]], 2 * NQ + args.anc), xy).reshape(len(caps), DIM * DIM, -1)[:, :, 0]
        return torch.einsum('cxy,cy->cx', circuit(s.verb[c[:, 1]], 2 * NQ), xy)
    def score(s, caps, h): return torch.log(torch.einsum('cx,ix->ci', s.text(caps).conj(), h).abs() + 1e-12)
    def pair(s, caps, idx): return torch.log((s.text(caps).conj() * s.image(idx)).sum(-1).abs() + 1e-12)

model = SlotSVO().to(dev)
print('params', sum(p.numel() for p in model.parameters()), f'L {args.L} Lverb {args.Lverb}', flush=True)
opt = torch.optim.AdamW([{'params': [model.noun, model.verb], 'weight_decay': 0.0}, {'params': list(model.ln.parameters()) + list(model.img.parameters()), 'weight_decay': args.wd}], lr=args.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)
acc = lambda p_, n_: ((p_ > n_).float() + 0.5 * (p_ == n_).float()).mean().item()

@torch.no_grad()
def evaluate(split):
    model.eval(); res = {}
    d = sets[split]; P, N = [], []
    for a in range(0, len(d), 512):
        b = d.iloc[a:a + 512]; caps = list(b.cap)
        P.append(model.pair(caps, torch.tensor(b.pi.values))); N.append(model.pair(caps, torch.tensor(b.ni.values)))
    res['std'] = acc(torch.cat(P), torch.cat(N))
    if args.anc or args.anc_noun: res['p0_mean'] = torch.cat([model.text(list(d.cap.iloc[k:k + 512])).abs().pow(2).sum(-1) for k in range(0, len(d), 512)]).mean().item()
    for name in (['val_swap_full'] if split == 'val' else ['swap_full', 'swap95']):
        d = swaps[name]; key = name.replace('val_', '')
        u = sets[split].pi.drop_duplicates(); ref = model.image(torch.tensor(u.sample(min(1024, len(u)), random_state=0).values))
        perm = torch.randperm(len(d), generator=torch.Generator().manual_seed(0))
        pos, neg, sp, sn, mp, mn = [], [], [], [], [], []
        for a in range(0, len(d), 256):
            b = d.iloc[a:a + 256]; cp, cn = list(b.cap), list(b.swp); im = torch.tensor(b.pi.values)
            ims = torch.tensor(d.pi.values[perm[a:a + 256].numpy()])
            pos.append(model.pair(cp, im)); neg.append(model.pair(cn, im)); sp.append(model.pair(cp, ims)); sn.append(model.pair(cn, ims))
            mp.append(model.score(cp, ref).mean(1)); mn.append(model.score(cn, ref).mean(1))
        pos, neg, mp, mn = torch.cat(pos), torch.cat(neg), torch.cat(mp), torch.cat(mn)
        res[key] = acc(pos, neg); res[f'{key}_shuffled'] = acc(torch.cat(sp), torch.cat(sn))
        res[f'{key}_calibrated'] = acc(pos - mp, neg - mn); res[f'{key}_n'] = len(d)
    model.train(); return res

if args.ens:
    models = []
    for p in args.ens.split(','):
        m_ = SlotSVO().to(dev); m_.load_state_dict(torch.load(p)); m_.eval(); models.append(m_)
    class Ens(nn.Module):
        def text(s, caps): return models[0].text(caps)
        def image(s, idx): return idx                                  # images are evaluated per member
        def pair(s, caps, idx): return torch.stack([m_.pair(caps, idx) for m_ in models]).mean(0)
        def score(s, caps, idx): return torch.stack([m_.score(caps, m_.image(idx)) for m_ in models]).mean(0)
    model = Ens()
    res = {'ens': args.ens.split(','), 'split_id': record['id'], 'val': evaluate('val'), 'test': evaluate('test'), 'args': vars(args)}
    json.dump(res, open(args.out + '.json', 'w'), indent=1); print('TEST', res['test'], flush=True); raise SystemExit
best, best_ep, bad, hist = -1, -1, 0, []
trd = sets['train']
for ep in range(args.epochs):
    t0 = time.time(); trp = trd.sample(frac=1, random_state=args.seed * 1000 + ep); tot = 0
    for a in range(0, len(trp) - args.batch + 1, args.batch):
        b = trp.iloc[a:a + args.batch]
        S = model.score(list(b.cap), model.image(torch.tensor(b.pi.values))) / args.tau
        same = torch.tensor([[ci == cj for cj in b.cap] for ci in b.cap], device=dev) | \
               torch.tensor(b.pi.values[:, None] == b.pi.values[None, :], device=dev)
        S = S.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=dev), -1e4)
        lab = torch.arange(len(b), device=dev)
        loss = (1 - args.wtxt) * F.cross_entropy(S, lab) + args.wtxt * F.cross_entropy(S.T, lab)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    v = evaluate('val'); m = (v['std'] + v['swap_full_calibrated' if args.sel == 'cal' else 'swap_full']) / 2
    sched.step(m); hist.append({'epoch': ep, 'loss': tot, **v})
    print(f'ep {ep} loss {tot:.1f} val {v} ({time.time() - t0:.0f}s)', flush=True)
    if m > best + 1e-3: best, best_ep, bad = m, ep, 0; torch.save(model.state_dict(), args.out + '.pt')
    else:
        bad += 1
        if bad >= args.patience: break
model.load_state_dict(torch.load(args.out + '.pt'))
res = {'best_epoch': best_ep, 'split_id': record['id'], 'val': evaluate('val'), 'test': evaluate('test'), 'args': vars(args), 'history': hist}
json.dump(res, open(args.out + '.json', 'w'), indent=1)
print('TEST', res['test'], flush=True)
