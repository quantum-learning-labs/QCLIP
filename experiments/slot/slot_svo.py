import math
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
ap.add_argument('--kd', default='')   # comma-separated teacher checkpoints (same split): distil their mean log-score (an ensemble) into this model
ap.add_argument('--model', default='vqc', choices=['vqc', 'tn'])   # tn: classical DisCoCLIP-style control (nouns in R^d, verb = CP-rank tensor, cosine score)
ap.add_argument('--d', type=int, default=512); ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--tn_img', default='frozen', choices=['frozen', 'linear'])   # frozen: score against the image feature itself (needs --feat pooled, d = 512)
ap.add_argument('--normtrain', action='store_true')   # train and score on the normalised caption state (removes the caption-norm prior p0)
ap.add_argument('--nq', type=int, default=3)   # qubits per noun wire (image = 2*nq qubits, 4^nq amplitudes)
ap.add_argument('--kdw', type=float, default=1.0)   # weight of the distillation KL (softmax over the batch at temperature tau, both directions)
ap.add_argument('--calloss', type=int, default=0)   # train on calibrated scores: 1 log-domain mean, 2 detached log mean, 3 linear-domain mean (caption's mean over batch images)
ap.add_argument('--calref', default='val', choices=['val', 'same'])   # calibration reference images: val split (default) or the evaluated split (old)
ap.add_argument('--R', type=int, default=1)   # registers trained jointly: score = mean log-overlap over R copies
ap.add_argument('--wtxt', type=float, default=0.5)  # weight of the caption-choice direction (image -> caption) in InfoNCE; 0.5 = symmetric
ap.add_argument('--drop', type=float, default=0.0)   # dropout on the image feature (training only)
ap.add_argument('--wd', type=float, default=0.0)     # weight decay on the image map only (AdamW)
ap.add_argument('--ens', default='')                 # comma-separated checkpoints (same split): no training, evaluate the mean log-score   # post-selected ancilla qubits on the verb: caption norm p0 <= 1 = learned caption prior (M1)
ap.add_argument('--wunif', type=float, default=0.0)   # image spread: + wunif * log(D * tr(rho^2)), rho = mean batch image state (0 iff maximally mixed; Renyi-2 uniformity)
ap.add_argument('--readout', default='ps', choices=['ps', 'discard', 're'])   # ps: post-select the verb ancilla (pure caption state, rank-2 swap operator D); discard: trace it out (mixed caption state rho_c, trace 1, score log sqrt<i|rho_c|i>)
ap.add_argument('--tn_born', action='store_true')   # TN control with a Born-type score log|<t|i>| (quadratic in the image) instead of the cosine
ap.add_argument('--trainscore', default='log', choices=['log', 'abs', 'sq'])   # training logits from the log-overlap S: log (S), abs (e^S = |<t|i>|), sq (e^2S = |<t|i>|^2); evaluation unchanged (same pairwise decisions)
ap.add_argument('--learntau', action='store_true')   # learn the InfoNCE temperature (CLIP-style logit scale, init 1/tau, capped at 1000)
ap.add_argument('--diag', default='')   # checkpoint: no training, write geometry diagnostics (image spectrum, swap-pair fidelity, image dependence) to <out>.json
ap.add_argument('--feat', default='maskclip', choices=['maskclip', 'pooled', 'both'])   # pooled = v1's CLIP image vector (image_embeddings.pt)
ap.add_argument('--img_lr', type=float, default=0.0); ap.add_argument('--feat_lr', type=float, default=0.0)   # optional separate LRs: image map (LN+Linear) / spatial pools (0 = same as --lr)
ap.add_argument('--spatial', type=int, default=0)   # K>0: + K learned attention pools over the 7x7 MaskCLIP patch grid (with position embeddings), concatenated to the image feature
ap.add_argument('--dump', action='store_true')   # store per-item swap95 margins (pos-neg, calibrated, prior, caption words) in the test json
ap.add_argument('--roles', type=float, default=0.0)   # >0: shared subject / object role circuits (3-qubit, --Lrole layers, init scale = this value) on the two noun slots before the verb (TN's A/B factors)
ap.add_argument('--Lrole', type=int, default=4)
ap.add_argument('--ema', type=float, default=0.0)   # >0: exponential moving average of all weights (decay per step, TF-style warm-up); val selection, checkpoint and test use the averaged weights (one model, Polyak averaging)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; CD = torch.complex64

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
if args.spatial:
    _P = torch.load(f'{args.data}/processed/patch_maskclip.pt'); _pr = {int(i): k for k, i in enumerate(_P['ids'].tolist())}
    PT = _P['tokens'][[_pr[int(i)] for i in tok['ids'].tolist()]].to(dev); del _P   # fp16 [N, 49, 512], rows aligned with T
print('image feature', args.feat, tuple(T.shape), 'spatial pools', args.spatial, flush=True)

class Feat(nn.Module):                                          # image feature: T (+ K position-aware attention pools over patches); caption-independent
    def __init__(s):
        super().__init__()
        if args.spatial:
            G, Fd = PT.shape[1:]; s.lnp = nn.LayerNorm(Fd); s.pos = nn.Parameter(torch.randn(G, Fd) * 0.02)
            s.key = nn.Linear(Fd, Fd); s.q = nn.Parameter(torch.randn(args.spatial, Fd) / Fd ** 0.5)
    def dim(s): return T.shape[-1] + (args.spatial * PT.shape[-1] if args.spatial else 0)
    def forward(s, idx):
        x = T[idx].to(dev)
        if not args.spatial: return x
        p = s.lnp(PT[idx.to(dev)].float()) + s.pos                                # [B, G, F]
        a = torch.softmax(torch.einsum('kf,bgf->bkg', s.q, s.key(p)) / p.shape[-1] ** 0.5, -1)
        return torch.cat([x, torch.einsum('bkg,bgf->bkf', a, p).reshape(len(idx), -1)], 1)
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
NQ = args.nq; DIM = 2 ** NQ; NP_ENT = 5 if args.ent == 'crzxx' else 4
def bits(n): s = torch.arange(2 ** n); return torch.stack([(s >> (n - 1 - q)) & 1 for q in range(n)], 1).float()
BITS = {n: bits(n).to(dev) for n in range(1, 2 * NQ + 4)}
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

def circuit_apply(prm, n, psi):                              # = circuit(prm, n) @ psi, gate by gate on states [B, 2^n] (no 2^n x 2^n unitary)
    B, L = prm.shape[:2]; b = BITS[n]; psi = psi.to(CD)
    for l in range(L):
        g = u3(prm[:, l, :, :3])
        for q in range(n): psi = torch.einsum('bij,bajc->baic', g[:, q], psi.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))).reshape(B, -1)
        ph = (prm[:, l, :, 3][:, None, :] * (b[None] * (torch.roll(b, -1, 1)[None] - 0.5))).sum(-1)
        psi = torch.exp(1j * ph.to(CD)) * psi
        if NP_ENT == 5:
            for q in range(n):
                a = prm[:, l, q, 4].to(CD); flip = (1 << (n - 1 - q)) | (1 << (n - 1 - (q + 1) % n))
                perm = torch.arange(2 ** n, device=prm.device) ^ flip
                psi = torch.cos(a / 2)[:, None] * psi - 1j * torch.sin(a / 2)[:, None] * psi[:, perm]
    return psi

class SlotSVO(nn.Module):
    def __init__(s):
        super().__init__()
        s.noun = nn.Parameter(torch.randn(len(nouns), args.L, NQ + args.anc_noun, NP_ENT))
        s.verb = nn.Parameter(torch.randn(len(verbs), args.Lverb, 2 * NQ + args.anc, NP_ENT) * 0.01)
        if args.roles: s.role = nn.Parameter(torch.randn(2, args.Lrole, NQ, NP_ENT) * args.roles)   # [subject, object]
        s.feat = Feat(); s.ln = nn.LayerNorm(s.feat.dim()); s.img = nn.Linear(s.feat.dim(), 2 * DIM * DIM)
    def image(s, idx):
        v = torch.view_as_complex(s.img(F.dropout(s.ln(s.feat(idx)), args.drop, s.training)).reshape(len(idx), -1, 2).contiguous())
        return v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
    def text(s, caps):                                          # --normtrain: unit caption state in training AND evaluation (no norm / p0 prior anywhere)
        t = s.text_raw(caps); return t / t.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12) if args.normtrain else t
    def text_raw(s, caps):
        c = torch.tensor(caps, device=dev); ns = lambda i: circuit(s.noun[i], NQ + args.anc_noun)[:, :, 0].reshape(len(i), DIM, -1)[:, :, 0]
        xy = torch.einsum('ca,cb->cab', s.roled(ns(c[:, 0]), 0), s.roled(ns(c[:, 2]), 1)).reshape(len(caps), -1)
        if args.anc:                                                # xy (x) |0..0>_anc, verb on 6+anc qubits, keep the anc = 0 branch
            xy = F.pad(xy[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(caps), -1)
            return circuit_apply(s.verb[c[:, 1]], 2 * NQ + args.anc, xy).reshape(len(caps), DIM * DIM, -1)[:, :, 0]
        return circuit_apply(s.verb[c[:, 1]], 2 * NQ, xy)
    def roled(s, v, r):                                         # role circuit r (0 subject, 1 object) on a noun state, shared over all words
        return v if not args.roles else v @ circuit(s.role[r:r + 1], NQ)[0].T
    def text_full(s, caps):                                     # verb output with the ancilla kept: [c, DIM*DIM, 2^anc]
        c = torch.tensor(caps, device=dev); ns = lambda i: circuit(s.noun[i], NQ + args.anc_noun)[:, :, 0].reshape(len(i), DIM, -1)[:, :, 0]
        xy = F.pad(torch.einsum('ca,cb->cab', s.roled(ns(c[:, 0]), 0), s.roled(ns(c[:, 2]), 1)).reshape(len(caps), -1)[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(caps), -1)
        return circuit_apply(s.verb[c[:, 1]], 2 * NQ + args.anc, xy).reshape(len(caps), DIM * DIM, -1)
    def score(s, caps, h):
        if args.readout == 'discard': return 0.5 * torch.log(torch.einsum('cxa,ix->cia', s.text_full(caps).conj(), h).abs().pow(2).sum(-1) + 1e-24)
        if args.readout == 're': return torch.einsum('cx,ix->ci', F.normalize(s.text(caps), dim=-1).conj(), h).real   # linear readout: Re<t^|i> (Hadamard test), signed, cosine-like
        return torch.log(torch.einsum('cx,ix->ci', s.text(caps).conj(), h).abs() + 1e-12)
    def pair(s, caps, idx):
        if args.readout == 'discard': return 0.5 * torch.log(torch.einsum('cxa,cx->ca', s.text_full(caps).conj(), s.image(idx)).abs().pow(2).sum(-1) + 1e-24)
        if args.readout == 're': return (F.normalize(s.text(caps), dim=-1).conj() * s.image(idx)).sum(-1).real
        return torch.log((s.text(caps).conj() * s.image(idx)).sum(-1).abs() + 1e-12)
    def lognorm(s, caps):
        if args.readout in ('discard', 're'): return torch.zeros(len(caps), device=dev)   # tr rho_c = 1: no post-selection prior
        return 0.5 * torch.log(s.text(caps).abs().pow(2).sum(-1) + 1e-24)

class TNSVO(nn.Module):                                         # classical control in the same pipeline: s = sum_r (A_r.x)(B_r.y) C_r, cosine with the image
    def __init__(s):
        super().__init__(); d = args.d
        s.noun = nn.Parameter(torch.randn(len(nouns), d) / d ** 0.5)
        s.verb = nn.Parameter(torch.randn(len(verbs), 3, args.rank, d) / d ** 0.5)
        s.feat = Feat()
        if args.tn_img == 'frozen': assert T.shape[-1] == d and not args.spatial, 'frozen image needs d = feature dim'; s.ln = nn.Identity(); s.img = nn.Identity()
        else: s.ln = nn.LayerNorm(s.feat.dim()); s.img = nn.Linear(s.feat.dim(), d)
    def image(s, idx): return F.normalize(s.img(F.dropout(s.ln(s.feat(idx)), args.drop, s.training)), dim=-1)
    def text(s, caps):
        c = torch.tensor(caps, device=dev); x, y, V = s.noun[c[:, 0]], s.noun[c[:, 2]], s.verb[c[:, 1]]
        t = torch.einsum('cr,cr,crd->cd', torch.einsum('crd,cd->cr', V[:, 0], x), torch.einsum('crd,cd->cr', V[:, 1], y), V[:, 2])
        return F.normalize(t, dim=-1)
    def score(s, caps, h): x = s.text(caps) @ h.T; return torch.log(x.abs() + 1e-12) if args.tn_born else x
    def pair(s, caps, idx): x = (s.text(caps) * s.image(idx)).sum(-1); return torch.log(x.abs() + 1e-12) if args.tn_born else x
    def lognorm(s, caps): return torch.zeros(len(caps), device=dev)

class MultiSVO(nn.Module):
    def __init__(s, R): super().__init__(); s.m = nn.ModuleList([SlotSVO() for _ in range(R)])
    def image(s, idx): return idx
    def text(s, caps): return s.m[0].text(caps)
    def pair(s, caps, idx): return torch.stack([m_.pair(caps, idx) for m_ in s.m]).mean(0)
    def score(s, caps, idx): return torch.stack([m_.score(caps, m_.image(idx)) for m_ in s.m]).mean(0)
    def lognorm(s, caps): return torch.stack([m_.lognorm(caps) for m_ in s.m]).mean(0)
model = (TNSVO() if args.model == 'tn' else MultiSVO(args.R) if args.R > 1 else SlotSVO()).to(dev)
teacher = []
if args.kd:
    for p in args.kd.split(','):
        t_ = SlotSVO().to(dev); t_.load_state_dict(torch.load(p)); t_.eval(); [q.requires_grad_(False) for q in t_.parameters()]; teacher.append(t_)
    print('KD teacher', len(teacher), 'members, weight', args.kdw, flush=True)
kl = lambda s_, t_: F.kl_div(F.log_softmax(s_, -1), F.log_softmax(t_, -1), log_target=True, reduction='batchmean')
print('params', sum(p.numel() for p in model.parameters()), f'L {args.L} Lverb {args.Lverb}', flush=True)
_mm = list(model.m) if args.R > 1 else [model]
logit_scale = nn.Parameter(torch.tensor(math.log(1 / args.tau), device=dev), requires_grad=args.learntau)
opt = torch.optim.AdamW([{'params': [p for m_ in _mm for p in (m_.noun, m_.verb) + ((m_.role,) if getattr(args, 'roles', 0) and hasattr(m_, 'role') else ())], 'weight_decay': 0.0},
                         {'params': [p for m_ in _mm for p in list(m_.ln.parameters()) + list(m_.img.parameters())], 'weight_decay': args.wd, 'lr': args.img_lr or args.lr},
                         {'params': [p for m_ in _mm for p in m_.feat.parameters()], 'weight_decay': args.wd, 'lr': args.feat_lr or args.img_lr or args.lr},
                         {'params': [logit_scale], 'weight_decay': 0.0}], lr=args.lr)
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
    if args.anc or args.anc_noun: res['p0_mean'] = torch.cat([(model.text_raw if hasattr(model, 'text_raw') else model.text)(list(d.cap.iloc[k:k + 512])).abs().pow(2).sum(-1) for k in range(0, len(d), 512)]).mean().item()
    for name in (['val_swap_full'] if split == 'val' else ['swap_full', 'swap95']):
        d = swaps[name]; key = name.replace('val_', '')
        u = sets['val' if args.calref == 'val' else split].pi.drop_duplicates(); ref = model.image(torch.tensor(u.sample(min(1024, len(u)), random_state=0).values))
        perm = torch.randperm(len(d), generator=torch.Generator().manual_seed(0))
        pos, neg, sp, sn, mp, mn, lp, ln_ = [], [], [], [], [], [], [], []
        for a in range(0, len(d), 256):
            b = d.iloc[a:a + 256]; cp, cn = list(b.cap), list(b.swp); im = torch.tensor(b.pi.values)
            ims = torch.tensor(d.pi.values[perm[a:a + 256].numpy()])
            pos.append(model.pair(cp, im)); neg.append(model.pair(cn, im)); lp.append(model.lognorm(cp)); ln_.append(model.lognorm(cn)); sp.append(model.pair(cp, ims)); sn.append(model.pair(cn, ims))
            mp.append(model.score(cp, ref).mean(1)); mn.append(model.score(cn, ref).mean(1))
        pos, neg, mp, mn = torch.cat(pos), torch.cat(neg), torch.cat(mp), torch.cat(mn)
        res[key] = acc(pos, neg); res[f'{key}_shuffled'] = acc(torch.cat(sp), torch.cat(sn))
        res[f'{key}_calibrated'] = acc(pos - mp, neg - mn); res[f'{key}_n'] = len(d)
        res[f'{key}_norm'] = acc(pos - torch.cat(lp), neg - torch.cat(ln_)); res[f'{key}_prior_only'] = acc(mp, mn); res['calref'] = args.calref
        if args.dump and key == 'swap95':
            res['swap95_items'] = {'margin': (pos - neg).tolist(), 'margin_norm': (pos - torch.cat(lp) - neg + torch.cat(ln_)).tolist(), 'prior': (mp - mn).tolist(),
                                   'cal': ((pos - mp) - (neg - mn)).tolist(), 'shuf': (torch.cat(sp) - torch.cat(sn)).tolist(),
                                   'svo': [f'{w(r.subj)}|{w(r.verb)}|{w(r.obj)}' for r in d.itertuples()], 'pos_image': [int(x) for x in d.pos_image_id]}
    model.train(); return res

@torch.no_grad()
def diagnose():
    model.eval(); u = sets['val'].pi.drop_duplicates(); ref = model.image(torch.tensor(u.sample(min(1024, len(u)), random_state=0).values))
    h = ref.to(torch.complex128) if ref.is_complex() else ref.double(); S = (h.conj().T @ h / len(h)).cpu(); S = S / S.diagonal().real.sum()
    ev = torch.linalg.eigvalsh(S).clamp_min(0).flip(0); evec = torch.linalg.eigh(S)[1].flip(1)
    out = {'dim': len(ev), 'image_PR': (1 / (ev ** 2).sum()).item(), 'image_eff_rank_vN': torch.exp(-(ev * torch.log(ev + 1e-30)).sum()).item(),
           'image_top_eig': ev[:10].tolist(), 'image_top8_mass': ev[:8].sum().item()}
    k = max(1, round(out['image_PR'])); P = evec[:, :k].to(dev)
    # centred image fluctuations (what the image-dependent term of Prop. 1 sees): kernel K_ij = |<i|j>|^2 (Born) or <i,j> (cosine), double-centred
    Kr = (h.conj() @ h.T).abs() ** 2 if h.is_complex() else (h @ h.T)
    n_ = len(Kr); Hc = torch.eye(n_, dtype=Kr.dtype, device=Kr.device) - 1.0 / n_; Kc = (Hc @ Kr @ Hc).cpu()
    lam = torch.linalg.eigvalsh(Kc).clamp_min(0).flip(0) / n_                  # covariance spectrum of the centred features vec(|i><i|) (or i)
    out.update({'fluct_PR': (lam.sum() ** 2 / (lam ** 2).sum()).item(), 'fluct_top_eig_share': (lam[:5] / lam.sum()).tolist(), 'fluct_total_var': lam.sum().item(),
                'mean_share_of_second_moment': (1 - lam.sum() / Kr.diagonal().mean().cpu()).item()})
    lmax = lam[0].item()
    unit = lambda t: t / (t.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12))
    for name in ['swap_full', 'swap95']:
        d = swaps[name]; F_, R_, M_, SD_, ACC_, V_, MU_, SDF_ = [], [], [], [], [], [], [], []
        for a in range(0, len(d), 256):
            b = d.iloc[a:a + 256]; cp, cn = list(b.cap), list(b.swp)
            tp, tn = unit((model.text_raw if hasattr(model, 'text_raw') else model.text)(cp)), unit((model.text_raw if hasattr(model, 'text_raw') else model.text)(cn))
            tp, tn = (tp.to(torch.complex128), tn.to(torch.complex128)) if tp.is_complex() else (tp.double(), tn.double())
            F_.append((tp.conj() * tn).sum(-1).abs() ** 2)
            Pc = P.to(tp.dtype); pp, pn = tp @ Pc.conj(), tn @ Pc.conj()      # coordinates in the top-k image subspace
            Dn = 2 * (1 - F_[-1]); Din = pp.abs().pow(2).sum(-1) ** 2 + pn.abs().pow(2).sum(-1) ** 2 - 2 * (pp.conj() * pn).sum(-1).abs() ** 2
            R_.append(Din / Dn.clamp_min(1e-12))                             # ||P D P||_F^2 / ||D||_F^2, D = |c><c| - |c'><c'|
            dl = model.score(cp, ref) - model.score(cn, ref) - (model.lognorm(cp) - model.lognorm(cn))[:, None]   # [pairs, images]: normalised score difference
            M_.append(dl.mean(1)); SD_.append(dl.std(1))
            fl = lambda t: ((t.conj() @ h.T).abs() ** 2) if h.is_complex() else (t @ h.T)          # linear-domain score on reference images
            for t_ in (tp, tn): ff = fl(t_); ff = ff if h.is_complex() else ff ** 2 if args.tn_born else ff; MU_.append(ff.mean(1)); SDF_.append(ff.std(1))
            dlin = fl(tp) - fl(tn); V_.append(dlin.var(1) / (Dn * lmax).clamp_min(1e-12) if h.is_complex() else dlin.var(1) / ((2 - 2 * (tp * tn).sum(-1)) * lmax).clamp_min(1e-12))
        Fv, Rv, Mv, SDv = [torch.cat(x).float().cpu() for x in (F_, R_, M_, SD_)]
        Vv = torch.cat(V_).float().cpu()
        q = lambda x: [round(v, 4) for v in torch.quantile(x, torch.tensor([0.1, 0.5, 0.9])).tolist()]
        mu_, sd_ = torch.cat(MU_).float().cpu(), torch.cat(SDF_).float().cpu()          # Prop. 5: per caption (true and swapped), mean and sd of f over images
        cc = torch.corrcoef(torch.stack([mu_, sd_]))[0, 1].item(); lc = torch.corrcoef(torch.stack([mu_.log(), sd_.log()]))[0, 1].item()
        out[name + '_p5'] = {'sd_over_mean_q10_50_90': q(sd_ / mu_.clamp_min(1e-12)), 'corr_mean_sd': cc, 'corr_log_mean_log_sd': lc}
        out[name] = {'fidelity_q10_50_90': q(Fv), 'D_in_image_subspace_q10_50_90': q(Rv), 'k': k,
                     'mean_dscore_median': Mv.median().item(), 'std_over_images_median': SDv.median().item(),
                     'image_dependence_ratio_median': (SDv / Mv.abs().clamp_min(1e-9)).median().item(),
                     'frac_pairs_sign_flips_over_images': ((Mv.abs() < SDv)).float().mean().item(), 'visibility_q10_50_90': q(Vv)}
    return out
if args.diag:
    assert args.readout == 'ps', '--diag assumes pure caption states'
    model.load_state_dict(torch.load(args.diag, map_location=dev)); r = {'diag': args.diag, 'split_id': record['id'], 'geom': diagnose(), 'args': vars(args)}
    json.dump(r, open(args.out + '.json', 'w'), indent=1); print('DIAG', json.dumps(r['geom']), flush=True); raise SystemExit
if args.ens:
    models = []
    for p in args.ens.split(','):
        m_ = (TNSVO() if args.model == 'tn' else SlotSVO()).to(dev); m_.load_state_dict(torch.load(p)); m_.eval(); models.append(m_)
    class Ens(nn.Module):
        def text(s, caps): return models[0].text(caps)
        def image(s, idx): return idx                                  # images are evaluated per member
        def pair(s, caps, idx): return torch.stack([m_.pair(caps, idx) for m_ in models]).mean(0)
        def score(s, caps, idx): return torch.stack([m_.score(caps, m_.image(idx)) for m_ in models]).mean(0)
        def lognorm(s, caps): return torch.stack([m_.lognorm(caps) for m_ in models]).mean(0)
    model = Ens()
    res = {'ens': args.ens.split(','), 'split_id': record['id'], 'val': evaluate('val'), 'test': evaluate('test'), 'args': vars(args)}
    json.dump(res, open(args.out + '.json', 'w'), indent=1); print('TEST', res['test'], flush=True); raise SystemExit
best, best_ep, bad, hist = -1, -1, 0, []
ema, nstep = ({k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema else None), 0
@torch.no_grad()
def ema_update():
    d = min(args.ema, (1 + nstep) / (10 + nstep))
    for k, v in model.state_dict().items():
        if v.is_floating_point() or v.is_complex(): ema[k].mul_(d).add_(v.detach(), alpha=1 - d)
        else: ema[k].copy_(v)
trd = sets['train']
for ep in range(args.epochs):
    t0 = time.time(); trp = trd.sample(frac=1, random_state=args.seed * 1000 + ep); tot = 0
    for a in range(0, len(trp) - args.batch + 1, args.batch):
        b = trp.iloc[a:a + args.batch]
        S = model.score(list(b.cap), model.image(torch.tensor(b.pi.values)))
        S = (S if args.trainscore == 'log' else torch.exp(S) if args.trainscore == 'abs' else torch.exp(2 * S)) * logit_scale.clamp(max=math.log(1000)).exp()
        if args.calloss == 1: S = S - S.mean(1, keepdim=True)   # calibrated loss: remove each caption's mean log-score over the batch images (its image-independent prior)
        elif args.calloss == 2: S = S - S.mean(1, keepdim=True).detach()   # same, prior treated as a constant (no gradient through the mean)
        elif args.calloss == 3: S = S - (0.5 * (torch.logsumexp(2 * S * args.tau, 1, keepdim=True) - math.log(S.shape[1]))) / args.tau   # linear domain: log sqrt(mean_i |<c|i>|^2)
        same = torch.tensor([[ci == cj for cj in b.cap] for ci in b.cap], device=dev) | \
               torch.tensor(b.pi.values[:, None] == b.pi.values[None, :], device=dev)
        msk = same & ~torch.eye(len(b), dtype=torch.bool, device=dev); S = S.masked_fill(msk, -1e4)
        if teacher:
            with torch.no_grad(): St = (torch.stack([t_.score(list(b.cap), t_.image(torch.tensor(b.pi.values))) for t_ in teacher]).mean(0) / args.tau).masked_fill(msk, -1e4)
        lab = torch.arange(len(b), device=dev)
        loss = (1 - args.wtxt) * F.cross_entropy(S, lab) + args.wtxt * F.cross_entropy(S.T, lab)
        if teacher: loss = loss + args.kdw * ((1 - args.wtxt) * kl(S, St) + args.wtxt * kl(S.T, St.T))
        if args.wunif:                                       # spread the image states: penalise the purity of their batch average
            hu = model.image(torch.tensor(np.unique(b.pi.values))); G = (hu.conj() @ hu.T).abs().pow(2) if hu.is_complex() else (hu @ hu.T).pow(2)
            loss = loss + args.wunif * torch.log(hu.shape[1] * G.mean())
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ema is not None: nstep += 1; ema_update()
    if ema is not None: cur = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}; model.load_state_dict(ema)
    v = evaluate('val'); m = (v['std'] + v['swap_full_calibrated' if args.sel == 'cal' else 'swap_full']) / 2
    sched.step(m); hist.append({'epoch': ep, 'loss': tot, **v})
    print(f'ep {ep} loss {tot:.1f} val {v} ({time.time() - t0:.0f}s)', flush=True)
    if m > best + 1e-3: best, best_ep, bad = m, ep, 0; torch.save(model.state_dict(), args.out + '.pt')
    if ema is not None: model.load_state_dict(cur); model.train()
    else:
        bad += 1
        if bad >= args.patience: break
model.load_state_dict(torch.load(args.out + '.pt'))
res = {'best_epoch': best_ep, 'split_id': record['id'], 'val': evaluate('val'), 'test': evaluate('test'), 'args': vars(args), 'history': hist}
json.dump(res, open(args.out + '.json', 'w'), indent=1)
print('TEST', res['test'], flush=True)
