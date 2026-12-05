# Option B (qclip): caption words act as gates on a register of image-patch qubits.
# Image: GxG pooled MaskCLIP patch tokens -> LayerNorm -> shared Linear -> one qubit state per patch; image state = (x)_p psi_p
#   (optionally + a global register of --glob qubits amplitude-encoding the patch-mean feature).
# Text: |t_c> = W_wk ... W_w1 U_pre |0...0>, words in caption order (att: n1 a1 n2 a2, rel: x r y); each word = --Lw sublayers of
#   [per-site U3, then exp(i theta_e/2 Z_a Z_b) on every grid edge]; U_pre = a shared learned prefix (--Lpre sublayers).
# Score s = log |<t_c | psi_i>|: an amplitude of a 2D GxG circuit whose depth grows with caption length (classical contraction
#   cost ~ 2^(G * min(depth, G)) once depth >= G). Loss, data, selection and evaluation as slot_vqc.py.
import argparse, re, json, time, torch, yaml, pandas as pd, numpy as np
import torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from modules.data_pipeline.splits import assign

ap = argparse.ArgumentParser()
ap.add_argument('--tokens', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--split_seed', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--Lw', type=int, default=2); ap.add_argument('--Lpre', type=int, default=2)
ap.add_argument('--glob', type=int, default=0)   # extra qubits amplitude-encoding the patch-mean feature (0 = patches only)
ap.add_argument('--lr', type=float, default=0.01); ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--epochs', type=int, default=80); ap.add_argument('--patience', type=int, default=15)
ap.add_argument('--tau', type=float, default=0.25); ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; CD = torch.complex64

# ---------------- data (as slot_vqc.py)
d = pd.read_pickle(f'{args.data}/processed/all.pkl')
spec = yaml.safe_load(open('configs/data/aro.yaml'))['split']; spec['seed'] = args.split_seed
d['split'] = assign(d, spec)[0]
def parse(c, subset):
    if subset == 'att':
        m = re.match(r'^the (.+) and the (.+)$', c)
        if not m: return None
        out = []
        for part in m.groups():
            w = part.split()
            if len(w) < 2: return None
            out.append((' '.join(w[:-1]), w[-1]))
        return ('att', out)
    m = re.match(r'^the (.+?) (is|are) (.+?) the (.+)$', c)
    return ('rel', (m.group(1), m.group(3), m.group(4))) if m else None
for col in ['true_caption', 'false_caption']:
    d[col + '_p'] = [parse(c, s) for c, s in zip(d[col], d.subset)]
d = d[d.true_caption_p.notna() & d.false_caption_p.notna()].reset_index(drop=True)
tok = torch.load(args.tokens); id2row = {int(i): k for k, i in enumerate(tok['ids'].tolist())}
T = tok['tokens'].float(); NIMG, P, FD = T.shape; G = int(round(P ** 0.5)); assert G * G == P
print('patch tokens', tuple(T.shape), flush=True)
d['tok'] = d.image_id.map(lambda i: id2row.get(int(i), -1)); d = d[d.tok >= 0].reset_index(drop=True)
if args.smoke:
    d = pd.concat([d[d.split == s].head(n) for s, n in [('train', 2048), ('val', 512), ('test', 512)]]).reset_index(drop=True)
vocab = {}
def wid(kind, w): return vocab.setdefault((kind, w), len(vocab))
def enc(p):                                                         # caption -> word-id sequence in application order
    if p[0] == 'att': return tuple(i for a, n in p[1] for i in (wid('n', n), wid('a', a)))
    x, r, y = p[1]; return (wid('n', x), wid('r', r), wid('n', y))
for p_ in d[d.split == 'train'].true_caption_p: enc(p_)
ntrain = len(vocab)
for col in ['true_caption_p', 'false_caption_p']:
    d[col[:-2] + '_e'] = d[col].map(enc)
kinds = torch.tensor([{'n': 0, 'a': 1, 'r': 2}[k[0]] for k in vocab])
print('rows', d.split.value_counts().to_dict(), 'vocab train', ntrain, 'all', len(vocab), flush=True)
tr, val, test = d[d.split == 'train'], d[d.split == 'val'], d[d.split == 'test']

# ---------------- circuits on Q = P (+ glob) qubits
Q = P + args.glob; DIMQ = 2 ** Q
edges = [(r * G + c, r * G + c + 1) for r in range(G) for c in range(G - 1)] + [(r * G + c, (r + 1) * G + c) for r in range(G - 1) for c in range(G)]
edges += [(P + j, p) for j in range(args.glob) for p in range(P)] + [(P + j, P + (j + 1) % args.glob) for j in range(args.glob) if args.glob > 1]
E = len(edges); NPS = 3 * Q + E                                      # parameters per sublayer
st = torch.arange(DIMQ); Z = torch.stack([1 - 2 * ((st >> (Q - 1 - q)) & 1) for q in range(Q)], 1).float()
ZE = torch.stack([Z[:, a] * Z[:, b] for a, b in edges], 1).to(dev)  # [2^Q, E]
print(f'grid {G}x{G}, qubits {Q}, edges {E}, params/sublayer {NPS}', flush=True)
def u3(t):
    th, ph, la = t[..., 0], t[..., 1], t[..., 2]
    c, s_ = torch.cos(th / 2).to(CD), torch.sin(th / 2).to(CD)
    e = lambda x: torch.exp(1j * x.to(CD))
    return torch.stack([torch.stack([c, -e(la) * s_], -1), torch.stack([e(ph) * s_, e(ph + la) * c], -1)], -2)
def sublayer(s, prm):                                               # s [C, 2^Q], prm [C, NPS]
    C = s.shape[0]; g = u3(prm[:, :3 * Q].reshape(C, Q, 3))
    for q in range(Q):
        s = torch.einsum('cji,caib->cajb', g[:, q], s.reshape(C, 2 ** q, 2, 2 ** (Q - q - 1)))
    s = s.reshape(C, -1)
    return s * torch.exp(0.5j * (prm[:, 3 * Q:] @ ZE.T).to(CD))
def word(s, prm):                                                   # prm [C, Lw, NPS]
    for l in range(prm.shape[1]): s = sublayer(s, prm[:, l])
    return s

class PatchVQC(nn.Module):
    def __init__(s):
        super().__init__()
        init = torch.tensor([0.3, 0.01, 0.01])[kinds][:, None, None]
        s.words = nn.Parameter(torch.randn(len(vocab), args.Lw, NPS) * init)
        s.pre = nn.Parameter(torch.randn(max(args.Lpre, 1), NPS) * (1.0 if args.Lpre else 0.0), requires_grad=args.Lpre > 0)
        s.ln = nn.LayerNorm(FD); s.img = nn.Linear(FD, 4)
        if args.glob: s.gln = nn.LayerNorm(FD); s.gimg = nn.Linear(FD, 2 * 2 ** args.glob)
    def text(s, caps):
        c = torch.tensor(caps, device=dev); C = len(caps)
        st0 = torch.zeros(C, DIMQ, dtype=CD, device=dev); st0[:, 0] = 1
        st0 = checkpoint(word, st0, s.pre[None].expand(C, -1, -1), use_reentrant=False)
        for j in range(c.shape[1]):
            st0 = checkpoint(word, st0, s.words[c[:, j]], use_reentrant=False)
        return st0
    def image(s, idx):
        x = T[idx].to(dev); B = len(idx)
        v = torch.view_as_complex(s.img(s.ln(x)).reshape(B, P, 2, 2).contiguous())        # [B, P, 2]
        v = v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        if args.glob:
            gv = torch.view_as_complex(s.gimg(s.gln(x.mean(1))).reshape(B, -1, 2).contiguous())
            gv = gv / gv.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        psi = v[:, 0]
        for p in range(1, P): psi = torch.einsum('ba,bc->bac', psi, v[:, p]).reshape(B, -1)
        if args.glob: psi = torch.einsum('ba,bc->bac', psi, gv).reshape(B, -1)
        return psi
    def score(s, caps, h):
        out = torch.zeros(len(caps), h.shape[0], device=h.device)
        for L_ in sorted({len(c) for c in caps}):                   # att (4 words) and rel (3 words) batched separately
            ii = [k for k, c in enumerate(caps) if len(c) == L_]
            out[ii] = torch.log((s.text([caps[k] for k in ii]).conj() @ h.T).abs() + 1e-12)
        return out

model = PatchVQC().to(dev)
print('params', sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)
def feats(rows): return model.image(torch.tensor(rows.tok.values))

@torch.no_grad()
def evaluate(rows, controls=False):
    model.eval(); res = {}
    for sub in ['att', 'rel']:
        r = rows[rows.subset == sub].reset_index(drop=True)
        if len(r) == 0: continue
        pos, neg, shp, shn = [], [], [], []
        perm = torch.randperm(len(r), generator=torch.Generator().manual_seed(0))
        for a in range(0, len(r), 256):
            b = r.iloc[a:a + 256]; H = feats(b); Hs = feats(r.iloc[perm[a:a + 256].numpy()])
            cp, cn = list(b.true_caption_e), list(b.false_caption_e)
            pos.append(model.score(cp, H).diagonal()); neg.append(model.score(cn, H).diagonal())
            if controls: shp.append(model.score(cp, Hs).diagonal()); shn.append(model.score(cn, Hs).diagonal())
        pos, neg = torch.cat(pos), torch.cat(neg)
        acc = lambda p_, n_: ((p_ > n_).float() + 0.5 * (p_ == n_).float()).mean().item()
        res[f'{sub}_acc'] = acc(pos, neg)
        if controls:
            res[f'{sub}_shuffled'] = acc(torch.cat(shp), torch.cat(shn)); res[f'{sub}_gap'] = res[f'{sub}_acc'] - res[f'{sub}_shuffled']
            ref = feats(r.sample(min(1024, len(r)), random_state=0))
            mp = torch.cat([model.score(list(r.true_caption_e.iloc[a:a + 256]), ref).mean(1) for a in range(0, len(r), 256)])
            mn = torch.cat([model.score(list(r.false_caption_e.iloc[a:a + 256]), ref).mean(1) for a in range(0, len(r), 256)])
            res[f'{sub}_calibrated'] = acc(pos - mp, neg - mn); res[f'{sub}_prior_only'] = acc(mp, mn)
    model.train(); return res

best, best_ep, bad, hist = -1, -1, 0, []
for ep in range(args.epochs):
    t0 = time.time(); trp = tr.sample(frac=1, random_state=args.seed * 1000 + ep); tot = 0
    for a in range(0, len(trp) - args.batch + 1, args.batch):
        b = trp.iloc[a:a + args.batch]; H = feats(b)
        S = model.score(list(b.true_caption_e), H) / args.tau
        same = torch.tensor([[ci == cj for cj in b.true_caption] for ci in b.true_caption], device=dev)
        S = S.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=dev), -1e4)
        lab = torch.arange(len(b), device=dev)
        loss = (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    v = evaluate(val, controls=True)
    m = (v.get('att_calibrated', 0) + v.get('rel_calibrated', 0)) / 2
    sched.step(m); hist.append({'epoch': ep, 'loss': tot, **v})
    if ep == 0: assert abs(model.text([tr.true_caption_e.iloc[0]]).abs().pow(2).sum().item() - 1) < 1e-3, 'text state not unit norm'
    print(f'ep {ep} loss {tot:.1f} val {v} ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)', flush=True)
    if m > best + 1e-3: best, best_ep, bad = m, ep, 0; torch.save(model.state_dict(), args.out + '.pt')
    else:
        bad += 1
        if bad >= args.patience: break
model.load_state_dict(torch.load(args.out + '.pt'))
res = {'best_epoch': best_ep, 'val': evaluate(val, True), 'test': evaluate(test, True), 'args': vars(args), 'history': hist}
json.dump(res, open(args.out + '.json', 'w'), indent=1)
print('TEST', res['test'], flush=True)
