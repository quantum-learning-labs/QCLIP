# Structured region probe on CLIP patch tokens (feasibility test: does the un-annotated patch grid carry attribute/relation
# binding that a compositional scorer can use WITHOUT any negatives?). Trained on positive pairs only (in-batch InfoNCE over
# images), v1 ARO split (seed k), selection on val, test att/rel scored as text choice with grounding controls.
#   att "the A N and the B M":  s = sum_k LSE_r [ log sig(a_k . p_r + b_a) + log sig(n_k . p_r + b_n) ]   (A and N at one region)
#   rel "the X <R> the Y":      s = LSE_{r,r'} [ log sig(x . p_r) + log sig(y . p_r') + u_R[offset(r, r')] ]
# p_r = W tok_r (learned linear of the 49 patch tokens). Pooled variant (--regions pooled, 1 region = CLS) is the control:
# there swapped captions tie by construction.
import argparse, re, math, json, time, torch, yaml, pandas as pd, numpy as np
import torch.nn as nn, torch.nn.functional as F
from modules.data_pipeline.splits import assign

ap = argparse.ArgumentParser()
ap.add_argument('--tokens', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--split_seed', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--dim', type=int, default=256); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--batch', type=int, default=256); ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--patience', type=int, default=6); ap.add_argument('--tau', type=float, default=0.25)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda'

# ---- data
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
    if not m: return None
    return ('rel', (m.group(1), m.group(3), m.group(4)))

for col in ['true_caption', 'false_caption']:
    d[col + '_p'] = [parse(c, s) for c, s in zip(d[col], d.subset)]
ok = d.true_caption_p.notna() & d.false_caption_p.notna()
print('parsed', ok.mean().round(4), 'unparsed by subset', d[~ok].subset.value_counts().to_dict(), flush=True)
d = d[ok].reset_index(drop=True)

tok = torch.load(args.tokens); id2row = {int(i): k for k, i in enumerate(tok['ids'].tolist())}
T = tok['tokens']                                    # [N, 49, 512] half, CPU
d['tok'] = d.image_id.map(lambda i: id2row.get(int(i), -1)); d = d[d.tok >= 0].reset_index(drop=True)

vocab = {}
def vid(w): return vocab.setdefault(w, len(vocab))
def enc(p):
    if p[0] == 'att': return ('att', [(vid('A:' + a), vid('N:' + n)) for a, n in p[1]])
    x, r, y = p[1]; return ('rel', (vid('N:' + x), vid('R:' + r), vid('N:' + y)))
for p in d[d.split == 'train'].true_caption_p: enc(p)                     # vocabulary from training captions
n_train_vocab = len(vocab)
for col in ['true_caption_p', 'false_caption_p']:
    d[col[:-2] + '_e'] = d[col].map(enc)
print('rows', d.split.value_counts().to_dict(), 'vocab', n_train_vocab, '(+%d unseen in val/test)' % (len(vocab) - n_train_vocab), flush=True)

# ---- model
G = int(round(T.shape[1] ** 0.5)); assert G * G == T.shape[1]
EV, NREF, CC = (512, 1024, 256) if G == 7 else (128, 256, 64)   # eval chunks (rel term is C x I x R^2)
rr = torch.arange(G * G); dy = (rr[:, None] // G - rr[None, :] // G) + G - 1; dx = (rr[:, None] % G - rr[None, :] % G) + G - 1
OFF = (dy * (2 * G - 1) + dx).to(dev)                  # [49, 49] relative-offset index in [0, 169)

class Probe(nn.Module):
    def __init__(s, V, D):
        super().__init__()
        s.proj = nn.Sequential(nn.LayerNorm(T.shape[-1]), nn.Linear(T.shape[-1], D))
        s.emb = nn.Embedding(V, D); nn.init.normal_(s.emb.weight, std=D ** -0.5)
        s.bias = nn.Embedding(V, 1); nn.init.zeros_(s.bias.weight)
        s.off = nn.Embedding(V, (2 * G - 1) ** 2); nn.init.zeros_(s.off.weight)
    def det(s, P, w):                                  # P [I, R, D], w [C] -> log sig [C, I, R]
        return F.logsigmoid(torch.einsum('cd,ird->cir', s.emb(w), P) + s.bias(w)[:, :, None])
    def score(s, caps, P):                             # caps: list of encoded captions -> [C, I]
        out = torch.zeros(len(caps), P.shape[0], device=P.device)
        ai = [k for k, c in enumerate(caps) if c[0] == 'att']; ri = [k for k, c in enumerate(caps) if c[0] == 'rel']
        if ai:
            for j in range(2):
                a = torch.tensor([caps[k][1][j][0] for k in ai], device=P.device); n = torch.tensor([caps[k][1][j][1] for k in ai], device=P.device)
                out[ai] += torch.logsumexp(s.det(P, a) + s.det(P, n), dim=-1)
        if ri:
            x = torch.tensor([caps[k][1][0] for k in ri], device=P.device); r = torch.tensor([caps[k][1][1] for k in ri], device=P.device)
            y = torch.tensor([caps[k][1][2] for k in ri], device=P.device)
            lx, ly = s.det(P, x), s.det(P, y)                               # [C, I, R]
            u = s.off(r)[:, OFF]                                            # [C, R, R]
            out[ri] = torch.logsumexp(lx[:, :, :, None] + ly[:, :, None, :] + u[:, None], dim=(-1, -2))
        return out

model = Probe(len(vocab), args.dim).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)
def feats(rows): return model.proj(T[torch.tensor(rows.tok.values)].to(dev).float())

@torch.no_grad()
def evaluate(rows, controls=False):
    model.eval(); res = {}
    for sub in ['att', 'rel']:
        r = rows[rows.subset == sub].reset_index(drop=True)
        if len(r) == 0: continue
        pos, neg, shp, shn = [], [], [], []
        perm = torch.randperm(len(r), generator=torch.Generator().manual_seed(0))
        for a in range(0, len(r), EV):
            b = r.iloc[a:a + EV]; P = feats(b); Ps = feats(r.iloc[perm[a:a + EV].numpy()])
            caps_p, caps_n = list(b.true_caption_e), list(b.false_caption_e)
            sp, sn = model.score(caps_p, P).diagonal(), model.score(caps_n, P).diagonal()
            pos.append(sp); neg.append(sn)
            if controls:
                shp.append(model.score(caps_p, Ps).diagonal()); shn.append(model.score(caps_n, Ps).diagonal())
        pos, neg = torch.cat(pos), torch.cat(neg)
        acc = lambda p, n: ((p > n).float() + 0.5 * (p == n).float()).mean().item()
        res[f'{sub}_acc'] = acc(pos, neg)
        if controls:
            res[f'{sub}_shuffled'] = acc(torch.cat(shp), torch.cat(shn)); res[f'{sub}_gap'] = res[f'{sub}_acc'] - res[f'{sub}_shuffled']
            # calibrated: subtract each caption's mean score over (up to) 1024 test images (removes image-independent prior)
            ref = feats(r.sample(min(NREF, len(r)), random_state=0))
            mp = torch.cat([model.score(list(r.true_caption_e.iloc[a:a + CC]), ref).mean(1) for a in range(0, len(r), CC)])
            mn = torch.cat([model.score(list(r.false_caption_e.iloc[a:a + CC]), ref).mean(1) for a in range(0, len(r), CC)])
            res[f'{sub}_calibrated'] = acc(pos - mp, neg - mn); res[f'{sub}_prior_only'] = acc(mp, mn)
    model.train(); return res

tr, val, test = d[d.split == 'train'], d[d.split == 'val'], d[d.split == 'test']
best, best_ep, bad, hist = -1, -1, 0, []
for ep in range(args.epochs):
    t0 = time.time(); trp = tr.sample(frac=1, random_state=args.seed * 1000 + ep); tot = 0
    for a in range(0, len(trp) - args.batch + 1, args.batch):
        b = trp.iloc[a:a + args.batch]; P = feats(b)
        caps = list(b.true_caption_e); S = model.score(caps, P) / args.tau          # [B captions, B images]
        same = torch.tensor([[ci == cj for cj in b.true_caption] for ci in b.true_caption], device=dev)
        S = S.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=dev), -1e4)   # duplicate captions: not negatives
        lab = torch.arange(len(b), device=dev)
        loss = (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    v = evaluate(val); m = (v.get('att_acc', 0) + v.get('rel_acc', 0)) / 2
    sched.step(m); hist.append({'epoch': ep, 'loss': tot, **v})
    print(f'ep {ep} loss {tot:.1f} val {v} ({time.time() - t0:.0f}s)', flush=True)
    if m > best + 1e-3: best, best_ep, bad = m, ep, 0; torch.save(model.state_dict(), args.out + '.pt')
    else:
        bad += 1
        if bad >= args.patience: break
model.load_state_dict(torch.load(args.out + '.pt'))
res = {'best_epoch': best_ep, 'val': evaluate(val, True), 'test': evaluate(test, True), 'args': vars(args), 'history': hist}
json.dump(res, open(args.out + '.json', 'w'), indent=1)
print('TEST', res['test'], flush=True)
