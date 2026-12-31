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
ap.add_argument('--readout', default='ps', choices=['ps', 'discard', 're', 'local', 'localre'])   # ps: post-select the verb ancilla (pure caption state, rank-2 swap operator D); discard: trace it out (mixed caption state rho_c, trace 1, score log sqrt<i|rho_c|i>)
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
# local: score = tr(rho_A H_A(i)) + tr(rho_B H_B(i)), rho_A/B = reduced states of the unit caption state on the subject/object
#        noun wires (nq qubits each), H = learned Hermitian image observables (joint unit Frobenius norm): linear in the image,
#        k-qubit observables (no global-overlap concentration); localre: + Re<t^|i> (global term, own unit image state)
ap.add_argument('--ema', type=float, default=0.0)   # >0: exponential moving average of all weights (decay per step, TF-style warm-up); val selection, checkpoint and test use the averaged weights (one model, Polyak averaging)
# ansatz size per word (all extra layers are identity at angle 0, so smaller ansatze are nested in larger ones)
ap.add_argument('--noun_ansatz', default='hea', choices=['hea', 'msp'])   # msp: exact minimal noun state, 2D-1 angles (Mottonen RY tree + phases), no redundant directions
ap.add_argument('--noun_alloc', default=''); ap.add_argument('--verb_alloc', default='')   # 'beta:Lmin': word w gets ceil(L * (N_w/N_max)^beta) layers (>= Lmin), N_w = train occurrences
ap.add_argument('--verbwire', type=int, default=0)   # >0: verb = its own QV-qubit state (O(1) init) between the noun slots; one verb-independent coupling circuit W
ap.add_argument('--vcoup', type=int, default=0); ap.add_argument('--vcinit', type=float, default=0.1)   # verbwire: + per-verb coupling circuit (layers, init scale) after W
ap.add_argument('--freeze_coup', type=int, default=0)   # 1: W / C_v stay at init (the pre-fix behaviour of H1/H5/H6: they were missing from the optimiser)
ap.add_argument('--vslot', type=float, default=0.0); ap.add_argument('--Lvslot', type=int, default=2)   # H8 (verbwire): per-verb local circuits on the subject / object noun slots (init scale, layers)
ap.add_argument('--wl', type=int, default=2); ap.add_argument('--winit', type=float, default=0.3)   # W layers and init scale (verbwire)
ap.add_argument('--vinit_ent', type=float, default=-1.0)   # >= 0: init scale of the verb's entangling angles (CRZ, XX), --vinit then sets only the U3 angles
ap.add_argument('--vinit', type=float, default=0.01); ap.add_argument('--verb_lr', type=float, default=0.0); ap.add_argument('--noun_lr', type=float, default=0.0)   # verb angle init scale (0.01 = near identity, lazy) / separate verb LR (0 = --lr)
ap.add_argument('--entpow', action='store_true')   # with --evalck: per-verb entangling power (linear entropy of rho_A on Haar / training product inputs), distance from the product input, verb-negative accuracy
ap.add_argument('--evalck', default='')   # checkpoint: no training; test evaluation only -> <out>.json
ap.add_argument('--fisher', default='')   # checkpoint: no training; per-word Jacobian ranks, data Fisher spectra, per-word train/val accuracy -> <out>.json
# inductive-bias study (TN vs isometric TN vs VQC on the same SVO tree, --anc 0): generator family of the word tensors
#   circuit   : qubit circuits (default; unchanged code path and RNG stream)
#   iso       : unit noun vectors in C^DIM + unitary verb operator on C^DIM (x) C^DIM (QR with phase fix, or exp(iH))
#   free      : unconstrained complex noun vectors + complex verb matrix (same bond dims, 2x the iso dof)
#   free_real : unconstrained real noun vectors + real verb matrix (dof-matched to iso)
ap.add_argument('--gen', default='circuit', choices=['circuit', 'iso', 'free', 'free_real'])
ap.add_argument('--iso_param', default='qr', choices=['qr', 'exp'])   # qr: V = Q(A) (CPU, complex128, diag(R) phases removed); exp: V = matrix_exp(i (A + A^H)/2)
ap.add_argument('--tn_init', default='haar', choices=['haar', 'near_id'])   # verb init for --gen != circuit: haar (rich) / identity + --vinit * noise (lazy, as the VQC's --vinit)
ap.add_argument('--dump_items', action='store_true')   # test json: per-item margins on std and swap_full (raw, calibrated, prior, shuffled) for paired / kappa analyses
ap.add_argument('--unitcheck', action='store_true')   # no training: unitarity / norm / realness / vmat-equality / gradient checks (on --evalck if given) -> <out>.json
ap.add_argument('--vmat', type=int, default=0)   # circuit verbs: build each batch's unique verb unitaries once and apply them as 2^2NQ matrices (deep --Lverb); same function as circuit_apply
args = ap.parse_args()
assert args.gen == 'circuit' or not (args.anc or args.anc_noun or args.verbwire or args.roles or args.noun_ansatz == 'msp' or args.R > 1 or args.readout == 'discard'
                                     or args.fisher or args.entpow or args.vinit_ent >= 0 or args.noun_alloc or args.verb_alloc or args.model == 'tn' or args.vmat), \
    '--gen iso/free/free_real: plain SVO tree only (no ancillas, verb register, roles, msp, registers, discard, fisher, entpow, allocations, vmat)'
assert not args.vmat or not (args.anc or args.verbwire or args.fisher or args.entpow or args.R > 1), '--vmat: plain circuit verbs only'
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
NQ = args.nq; DIM = 2 ** NQ; DV = 2 ** args.verbwire; NP_ENT = 5 if args.ent == 'crzxx' else 4
def bits(n): s = torch.arange(2 ** n); return torch.stack([(s >> (n - 1 - q)) & 1 for q in range(n)], 1).float()
BITS = {n: bits(n).to(dev) for n in range(1, 2 * NQ + 4 + args.verbwire)}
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

NN_ = torch.zeros(len(nouns)); NV_ = torch.zeros(len(verbs))       # train occurrences per word (subject + object for nouns)
for c_ in sets['train'].cap: NN_[c_[0]] += 1; NN_[c_[2]] += 1; NV_[c_[1]] += 1
def alloc(spec, N, Lmax):                                       # per-word layer count; words absent from train get Lmin
    if not spec: return torch.full((len(N),), Lmax)
    beta, lmin = float(spec.split(':')[0]), int(spec.split(':')[1])
    return torch.ceil(Lmax * (N / N.max()) ** beta).clamp(lmin, Lmax).long()
def msp_state(p):                                               # p [n, 2D-1]: D-1 tree angles (magnitudes, qubit 0 = MSB) then D phases
    m = torch.ones(len(p), 1, device=p.device); k0 = 0
    for l in range(NQ):
        th = p[:, k0:k0 + 2 ** l]; k0 += 2 ** l; m = torch.stack([m * torch.cos(th / 2), m * torch.sin(th / 2)], -1).reshape(len(p), -1)
    return m.to(CD) * torch.exp(1j * p[:, k0:].to(CD))

def verb_op(A, dt=CD):                                          # verb tensors [k, M, M(, 2)] -> operators [k, M, M] in dt (--gen != circuit)
    if args.gen == 'free_real': return A.to(dt)
    Ac = torch.view_as_complex(A.double().contiguous())
    if args.gen == 'free': return Ac.to(dt)
    if args.iso_param == 'exp': return torch.linalg.matrix_exp(0.5j * (Ac + Ac.conj().transpose(-1, -2))).to(dt)
    Q, R = torch.linalg.qr(Ac.cpu())                             # CPU (CUDA cusolver is broken in these envs); complex128
    d = torch.diagonal(R, dim1=-2, dim2=-1); Q = Q * (d / d.abs().clamp_min(1e-300)).unsqueeze(-2)   # Q diag(ph): unique QR with diag(R) > 0, smooth in A
    return Q.to(A.device).to(dt)

class SlotSVO(nn.Module):
    def __init__(s):
        super().__init__()
        if args.gen != 'circuit':                               # new parameters only in this branch: the circuit RNG stream is untouched
            M = DIM * DIM; cplx = args.gen != 'free_real'
            s.noun = nn.Parameter(torch.randn(len(nouns), DIM, 2) / (2 * DIM) ** 0.5 if cplx else torch.randn(len(nouns), DIM) / DIM ** 0.5)   # E|x|^2 = 1
            if args.gen == 'iso' and args.iso_param == 'exp':   # V = exp(iH): haar = unit-variance A (unitarily invariant, eigenphases wrap ~uniformly); near_id = vinit * A
                G = torch.randn(len(verbs), M, M, 2) * (1.0 if args.tn_init == 'haar' else args.vinit)
            else:                                               # qr / free: haar = Ginibre (QR -> exactly Haar; free: E|Ax|^2 = |x|^2); near_id = I + vinit * noise
                G = torch.randn(len(verbs), M, M, 2) / (2 * M) ** 0.5 if cplx else torch.randn(len(verbs), M, M) / M ** 0.5
                if args.tn_init == 'near_id':
                    G = G * args.vinit * ((2 * M) ** 0.5 if cplx else M ** 0.5)
                    (G[..., 0] if cplx else G).add_(torch.eye(M))
            s.verb = nn.Parameter(G)
            s.register_buffer('vmask', torch.ones(len(verbs), 1, 1, 1), persistent=False)
            s.register_buffer('nmask', torch.ones(len(nouns), 1), persistent=False)
            s.ovr = None; s.feat = Feat(); s.ln = nn.LayerNorm(s.feat.dim())
            s.img = nn.Linear(s.feat.dim(), 2 * DIM * DIM * {'local': 2, 'localre': 3}.get(args.readout, 1))
            return
        s.noun = nn.Parameter(torch.randn(len(nouns), 2 * DIM - 1) if args.noun_ansatz == 'msp' else torch.randn(len(nouns), args.L, NQ + args.anc_noun, NP_ENT))
        s.verb = nn.Parameter(torch.randn(len(verbs), args.Lverb, 2 * NQ + args.anc, NP_ENT) * args.vinit) if not args.verbwire else nn.Parameter(torch.randn(len(verbs), args.Lverb, args.verbwire, NP_ENT))
        if args.verbwire: s.wc = nn.Parameter(torch.randn(1, args.wl, 2 * NQ + args.verbwire, NP_ENT) * args.winit)
        if args.verbwire and args.vslot: s.vs = nn.Parameter(torch.randn(len(verbs), 2, args.Lvslot, NQ, NP_ENT) * args.vslot)   # [verb, subject/object, layer, qubit, gate]
        if args.verbwire and args.vcoup: s.vc = nn.Parameter(torch.randn(len(verbs), args.vcoup, 2 * NQ + args.verbwire, NP_ENT) * args.vcinit)
        if args.vinit_ent >= 0:
            with torch.no_grad(): s.verb[..., 3:] *= args.vinit_ent / args.vinit
        lay = lambda Lw, Lmax: (torch.arange(Lmax)[None] < Lw[:, None]).float()[:, :, None, None]
        s.register_buffer('vmask', lay(alloc(args.verb_alloc, NV_, args.Lverb), args.Lverb), persistent=False)
        s.register_buffer('nmask', lay(alloc(args.noun_alloc, NN_, args.L), args.L) if args.noun_ansatz == 'hea' else torch.ones(len(nouns), 1), persistent=False)
        s.ovr = None                                            # (subject, verb, object) per-caption parameter copies (Fisher analysis)
        if args.roles: s.role = nn.Parameter(torch.randn(2, args.Lrole, NQ, NP_ENT) * args.roles)   # [subject, object]
        s.feat = Feat(); s.ln = nn.LayerNorm(s.feat.dim()); s.img = nn.Linear(s.feat.dim(), 2 * (DIM * DIM * {'local': 2, 'localre': 3}.get(args.readout, 1) + (DV * DV + (DIM * DIM * (DV - 1) if args.readout == 'localre' else 0) if args.verbwire else 0)))
    def image(s, idx):
        v = torch.view_as_complex(s.img(F.dropout(s.ln(s.feat(idx)), args.drop, s.training)).reshape(len(idx), -1, 2).contiguous())
        nrm = lambda x: x / x.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        if args.readout in ('local', 'localre'):                # [i, 2 slots, DIM, DIM] Hermitian, flattened; + global unit state for localre
            M = v[:, :2 * DIM * DIM].reshape(len(idx), 2, DIM, DIM); H = (0.5 * (M + M.conj().transpose(-1, -2))).reshape(len(idx), -1); k = 2 * DIM * DIM
            if args.verbwire:                                   # + Hermitian observable on the verb register, joint unit Frobenius over A, B, V
                Mv = v[:, k:k + DV * DV].reshape(len(idx), DV, DV); H = torch.cat([H, (0.5 * (Mv + Mv.conj().transpose(-1, -2))).reshape(len(idx), -1)], -1); k += DV * DV
            H = nrm(H)
            return H if args.readout == 'local' else torch.cat([H, nrm(v[:, k:])], -1)
        return nrm(v)
    def text(s, caps):                                          # --normtrain: unit caption state in training AND evaluation (no norm / p0 prior anywhere)
        t = s.text_raw(caps); return t / t.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12) if args.normtrain else t
    def nstate(s, P):                                           # noun states from gathered (masked) noun parameters
        if args.gen == 'iso': return F.normalize(torch.view_as_complex(P.contiguous()), dim=-1)
        if args.gen == 'free': return torch.view_as_complex(P.contiguous())
        if args.gen == 'free_real': return P.to(CD)
        return msp_state(P) if args.noun_ansatz == 'msp' else circuit(P, NQ + args.anc_noun)[:, :, 0].reshape(len(P), DIM, -1)[:, :, 0]
    def gather(s, caps):
        c = torch.tensor(caps, device=dev); g = lambda i: s.noun[i] * s.nmask[i] if args.noun_ansatz == 'hea' else s.noun[i]
        return g(c[:, 0]), s.verb[c[:, 1]] * s.vmask[c[:, 1]], g(c[:, 2])
    def vops(s, vid):                                           # per-caption verb operators, built once per unique verb in the batch
        u, inv = torch.unique(vid, return_inverse=True)
        return (verb_op(s.verb[u]) if args.gen != 'circuit' else circuit(s.verb[u] * s.vmask[u], 2 * NQ))[inv]
    def text_raw(s, caps):
        if args.gen != 'circuit' or (args.vmat and s.ovr is None):   # TN tree: t = V_verb (x (x) y), same tree and dims as the circuit path (--anc 0)
            c = torch.tensor(caps, device=dev)
            if args.gen != 'circuit': ns, no = s.nstate(s.noun[c[:, 0]]), s.nstate(s.noun[c[:, 2]])
            else: Ps, _, Po = s.gather(caps); ns, no = s.roled(s.nstate(Ps), 0), s.roled(s.nstate(Po), 1)
            xy = torch.einsum('ca,cb->cab', ns, no).reshape(len(caps), -1)
            return torch.einsum('cij,cj->ci', s.vops(c[:, 1]), xy)
        Ps, Pv, Po = s.ovr if s.ovr is not None else s.gather(caps)
        if args.verbwire:                                       # |s> (x) |v> (x) |o>, then the shared coupling W (verb-independent)
            ns, no = s.roled(s.nstate(Ps), 0), s.roled(s.nstate(Po), 1)
            if args.vslot:                                      # H8: verb-indexed basis change on each noun slot (selectional preference)
                vi = torch.tensor([c[1] for c in caps], device=dev)
                ns = torch.einsum('cij,cj->ci', circuit(s.vs[vi, 0], NQ), ns); no = torch.einsum('cij,cj->ci', circuit(s.vs[vi, 1], NQ), no)
            xyz = torch.einsum('ca,cv,cb->cavb', ns, circuit(Pv, args.verbwire)[:, :, 0], no).reshape(len(caps), -1)
            out = circuit_apply(s.wc.expand(len(caps), *s.wc.shape[1:]), 2 * NQ + args.verbwire, xyz)
            if args.vcoup: out = circuit_apply(s.vc[torch.tensor([c[1] for c in caps], device=dev)], 2 * NQ + args.verbwire, out)   # verb-indexed coupling (small angle)
            return out
        xy = torch.einsum('ca,cb->cab', s.roled(s.nstate(Ps), 0), s.roled(s.nstate(Po), 1)).reshape(len(caps), -1)
        if args.anc:                                                # xy (x) |0..0>_anc, verb on 6+anc qubits, keep the anc = 0 branch
            xy = F.pad(xy[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(caps), -1)
            return circuit_apply(Pv, 2 * NQ + args.anc, xy).reshape(len(caps), DIM * DIM, -1)[:, :, 0]
        return circuit_apply(Pv, 2 * NQ, xy)
    def roled(s, v, r):                                         # role circuit r (0 subject, 1 object) on a noun state, shared over all words
        return v if not args.roles else v @ circuit(s.role[r:r + 1], NQ)[0].T
    def text_full(s, caps):                                     # verb output with the ancilla kept: [c, DIM*DIM, 2^anc]
        Ps, Pv, Po = s.gather(caps)
        xy = F.pad(torch.einsum('ca,cb->cab', s.roled(s.nstate(Ps), 0), s.roled(s.nstate(Po), 1)).reshape(len(caps), -1)[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(caps), -1)
        return circuit_apply(Pv, 2 * NQ + args.anc, xy).reshape(len(caps), DIM * DIM, -1)
    def rho(s, caps):                                           # reduced states of the unit caption state: subject wires A, object wires B
        if args.verbwire:                                       # subject A, verb V, object B
            t = F.normalize(s.text(caps), dim=-1).reshape(len(caps), DIM, DV, DIM)
            return torch.einsum('cavb,cdvb->cad', t, t.conj()), torch.einsum('cavb,cave->cbe', t, t.conj()), t.reshape(len(caps), -1), torch.einsum('cavb,cawb->cvw', t, t.conj())
        t = F.normalize(s.text(caps), dim=-1).reshape(len(caps), DIM, DIM)
        return torch.einsum('cab,cdb->cad', t, t.conj()), torch.einsum('cab,cae->cbe', t, t.conj()), t.reshape(len(caps), -1)
    def local(s, caps, h, diag=False):                          # tr(rho_A H_A) + tr(rho_B H_B) [+ Re<t^|i>]; diag: matched pairs (caption c with image c)
        R_ = s.rho(caps); rA, rB, t = R_[:3]; H = h[:, :2 * DIM * DIM].reshape(len(h), 2, DIM, DIM); e = 'cad,cda->c' if diag else 'cad,ida->ci'
        out = (torch.einsum(e, rA, H[:, 0]) + torch.einsum(e, rB, H[:, 1])).real; k = 2 * DIM * DIM
        if args.verbwire: out = out + torch.einsum(e, R_[3], h[:, k:k + DV * DV].reshape(len(h), DV, DV)).real; k += DV * DV
        if args.readout == 'localre': g = h[:, k:]; out = out + ((t.conj() * g).sum(-1) if diag else torch.einsum('cx,ix->ci', t.conj(), g)).real
        return out
    def score(s, caps, h):
        if args.readout in ('local', 'localre'): return s.local(caps, h)
        if args.readout == 'discard': return 0.5 * torch.log(torch.einsum('cxa,ix->cia', s.text_full(caps).conj(), h).abs().pow(2).sum(-1) + 1e-24)
        if args.readout == 're': return torch.einsum('cx,ix->ci', F.normalize(s.text(caps), dim=-1).conj(), h).real   # linear readout: Re<t^|i> (Hadamard test), signed, cosine-like
        return torch.log(torch.einsum('cx,ix->ci', s.text(caps).conj(), h).abs() + 1e-12)
    def pair(s, caps, idx):
        if args.readout in ('local', 'localre'): return s.local(caps, s.image(idx), diag=True)
        if args.readout == 'discard': return 0.5 * torch.log(torch.einsum('cxa,cx->ca', s.text_full(caps).conj(), s.image(idx)).abs().pow(2).sum(-1) + 1e-24)
        if args.readout == 're': return (F.normalize(s.text(caps), dim=-1).conj() * s.image(idx)).sum(-1).real
        return torch.log((s.text(caps).conj() * s.image(idx)).sum(-1).abs() + 1e-12)
    def lognorm(s, caps):
        if args.readout in ('discard', 're', 'local', 'localre'): return torch.zeros(len(caps), device=dev)   # tr rho_c = 1: no post-selection prior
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
if args.gen != 'circuit':                                       # raw parameters vs manifold dof (unit noun: 2D-2 real; U(M): M^2; free: all entries)
    _M = DIM * DIM; _dn = {'iso': 2 * DIM - 2, 'free': 2 * DIM, 'free_real': DIM}[args.gen]; _dv = {'iso': _M * _M, 'free': 2 * _M * _M, 'free_real': _M * _M}[args.gen]
    print('TN text params raw: nouns', model.noun.numel(), 'verbs', model.verb.numel(), '| dof: nouns', len(nouns) * _dn, 'verbs', len(verbs) * _dv,
          'total', len(nouns) * _dn + len(verbs) * _dv, '| image map', sum(p.numel() for p in list(model.ln.parameters()) + list(model.img.parameters()) + list(model.feat.parameters())),
          f'gen {args.gen} iso_param {args.iso_param} tn_init {args.tn_init}', flush=True)
elif args.model == 'vqc' and args.R == 1:
    _nv = int(model.vmask.sum().item()) * model.verb.shape[2] * NP_ENT
    _nn = int(model.nmask.sum().item()) * model.noun.shape[2] * NP_ENT if args.noun_ansatz == 'hea' else model.noun.numel()
    print('active word params: nouns', _nn, 'verbs', _nv, 'mean noun layers', model.nmask.reshape(len(nouns), -1).sum(1).mean().item(),
          'mean verb layers', model.vmask.reshape(len(verbs), -1).sum(1).mean().item(), flush=True)
_mm = list(model.m) if args.R > 1 else [model]
logit_scale = nn.Parameter(torch.tensor(math.log(1 / args.tau), device=dev), requires_grad=args.learntau)
opt = torch.optim.AdamW([{'params': [p for m_ in _mm for p in (m_.noun,) + ((m_.role,) if getattr(args, 'roles', 0) and hasattr(m_, 'role') else ())], 'weight_decay': 0.0, 'lr': args.noun_lr or args.lr},
                         {'params': [m_.verb for m_ in _mm] + [getattr(m_, k) for m_ in _mm for k in ('wc', 'vc', 'vs') if hasattr(m_, k) and not (args.freeze_coup and k != 'vs')], 'weight_decay': 0.0, 'lr': args.verb_lr or args.lr},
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
    Pc, Nc = torch.cat(P), torch.cat(N)
    for ty in ('subj', 'verb', 'obj'):   # std accuracy by negative type (SVO-Probes: which slot the negative image changes)
        mk = torch.tensor(d[f'{ty}_neg'].values.astype(bool), device=Pc.device); res[f'std_{ty}'] = acc(Pc[mk], Nc[mk]); res[f'std_{ty}_n'] = int(mk.sum())
    if args.dump_items and split == 'test':                    # per-item std margins (paired / kappa analyses across arms)
        res['std_items'] = {'margin': (Pc - Nc).tolist(), 'neg_type': [('subj' if r.subj_neg else 'verb' if r.verb_neg else 'obj' if r.obj_neg else '?') for r in d.itertuples()],
                            'svo': [f'{w(r.subj)}|{w(r.verb)}|{w(r.obj)}' for r in d.itertuples()], 'pos_image': [int(x) for x in d.pos_image_id], 'neg_image': [int(x) for x in d.neg_image_id]}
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
        if args.dump_items and key == 'swap_full':
            res['swap_full_items'] = {'margin': (pos - neg).tolist(), 'cal': ((pos - mp) - (neg - mn)).tolist(), 'prior': (mp - mn).tolist(), 'shuf': (torch.cat(sp) - torch.cat(sn)).tolist(),
                                      'svo': [f'{w(r.subj)}|{w(r.verb)}|{w(r.obj)}' for r in d.itertuples()], 'pos_image': [int(x) for x in d.pos_image_id]}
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
def fisher_analysis():                                          # per-word geometry and data Fisher of a trained checkpoint (no training)
    if args.fisher != 'init': model.load_state_dict(torch.load(args.fisher, map_location=dev))   # 'init': untrained model (rank vs --vinit)
    model.eval()
    eig = lambda G: torch.linalg.eigvalsh(G.double().cpu()).clamp_min(0).flip(-1)      # CPU: CUDA eigh is broken in these envs
    rk = lambda ev, tol: (ev > tol * ev[..., :1].clamp_min(1e-300)).sum(-1).tolist()
    alphas = torch.tensor([1e-2, 1e-1, 1.0, 10.0, 100.0], dtype=torch.float64)
    out = {'ckpt': args.fisher, 'split_id': record['id'], 'n_train': len(sets['train']), 'alphas': alphas.tolist(), 'args': vars(args)}
    hea = args.noun_ansatz == 'hea'; nm = (lambda i: model.nmask[i]) if hea else (lambda i: 1.0)
    tn_ids = torch.nonzero(NN_ > 0)[:, 0]; tv_ids = torch.nonzero(NV_ > 0)[:, 0]; t0 = time.time()
    # (1) noun state Jacobian (data-free): real Jacobian of |psi_w> and its projective part (= QFI rank)
    Praw = model.noun[tn_ids.to(dev)].detach().requires_grad_(); psi = model.nstate(Praw * nm(tn_ids.to(dev))); rows = []
    for k in range(DIM):
        for part in (psi.real, psi.imag): rows.append(torch.autograd.grad(part[:, k].sum(), Praw, retain_graph=True)[0].reshape(len(Praw), -1))
    J = torch.stack(rows, 1); Jc = J[:, 0::2] + 1j * J[:, 1::2]; ps_ = psi.detach()
    Jp = Jc - ps_[:, :, None] * torch.einsum('nd,ndt->nt', ps_.conj(), Jc)[:, None]; Jr = torch.cat([Jp.real, Jp.imag], 1)
    evJ, evQ = eig(J @ J.transpose(1, 2)), eig(Jr @ Jr.transpose(1, 2))
    nouns_out = {'id': tn_ids.tolist(), 'N': NN_[tn_ids].tolist(), 'T': (model.nmask[tn_ids.to(dev)].sum((1, 2, 3)) * (NQ + args.anc_noun) * NP_ENT).tolist() if hea else [model.noun.shape[1]] * len(tn_ids),
                 'state_rank': rk(evJ, 1e-8), 'state_rank_1e-5': rk(evJ, 1e-5), 'qfi_rank': rk(evQ, 1e-8), 'qfi_rank_1e-5': rk(evQ, 1e-5)}
    print('nouns: median state / qfi rank', np.median(nouns_out['state_rank']), np.median(nouns_out['qfi_rank']), 'T', np.median(nouns_out['T']), f'({time.time() - t0:.0f}s)', flush=True)
    # (2) verb Jacobian over its training contexts (forward mode, one tangent per angle): rank of d(unit sentence state)/d(verb angles)
    caps_u = sorted(set(sets['train'].cap)); Tv = model.verb[0].numel(); Gv = torch.zeros(len(verbs), Tv, Tv, device=dev); ch = 1024 if NQ < 5 else 256
    for a in range(0, len(caps_u), ch):
        cc = caps_u[a:a + ch]; c1 = torch.tensor([c_[1] for c_ in cc], device=dev); Ps, _, Po = model.gather(cc); Ps, Po = Ps.detach(), Po.detach()
        Vr, m = model.verb[c1].detach(), model.vmask[c1]
        def f(V):
            model.ovr = (Ps, V * m, Po); return torch.view_as_real(F.normalize(model.text_raw(cc), dim=-1)).reshape(len(cc), -1)
        cols = []
        for p in range(Tv):
            tg = torch.zeros_like(Vr).reshape(len(cc), -1); tg[:, p] = 1
            cols.append(torch.func.jvp(f, (Vr,), (tg.reshape(Vr.shape),))[1].detach())
        cols = torch.stack(cols)                                    # [Tv, ch, M]
        for v in c1.unique():
            Jv = cols[:, c1 == v].reshape(Tv, -1); Gv[v] += Jv @ Jv.T
        del cols
    model.ovr = None; evV = eig(Gv[tv_ids.to(dev)])
    nctx = torch.zeros(len(verbs)); [nctx.__setitem__(c_[1], nctx[c_[1]] + 1) for c_ in caps_u]
    verbs_out = {'id': tv_ids.tolist(), 'N': NV_[tv_ids].tolist(), 'n_contexts': nctx[tv_ids].tolist(), 'T': (model.vmask[tv_ids.to(dev)].sum((1, 2, 3)) * model.verb.shape[2] * NP_ENT).tolist(),
                 'ctx_rank': rk(evV, 1e-8), 'ctx_rank_1e-5': rk(evV, 1e-5), 'angle_norm': (model.verb * model.vmask)[tv_ids.to(dev)].flatten(1).norm(dim=1).tolist()}
    print('verbs: context ranks done', f'({time.time() - t0:.0f}s)', flush=True)
    # (3) data Fisher per word: per-caption gradients of the training loss (one batch pass over train, gradient of each caption's own parameter copies)
    Tn = model.noun[0].numel(); Fn = torch.zeros(len(nouns), Tn, Tn, device=dev); Fv = torch.zeros(len(verbs), Tv, Tv, device=dev); tot, nb = 0.0, 0
    trp = sets['train'].sample(frac=1, random_state=args.seed * 1000)
    for a in range(0, len(trp) - args.batch + 1, args.batch):
        b = trp.iloc[a:a + args.batch]; cc = list(b.cap); c = torch.tensor(cc, device=dev)
        R = [model.noun[c[:, 0]].detach().requires_grad_(), model.verb[c[:, 1]].detach().requires_grad_(), model.noun[c[:, 2]].detach().requires_grad_()]
        model.ovr = (R[0] * nm(c[:, 0]), R[1] * model.vmask[c[:, 1]], R[2] * nm(c[:, 2]))
        S = model.score(cc, model.image(torch.tensor(b.pi.values))) / args.tau
        same = torch.tensor([[ci == cj for cj in cc] for ci in cc], device=dev) | torch.tensor(b.pi.values[:, None] == b.pi.values[None, :], device=dev)
        S = S.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=dev), -1e4); lab = torch.arange(len(b), device=dev)
        loss = (1 - args.wtxt) * F.cross_entropy(S, lab) + args.wtxt * F.cross_entropy(S.T, lab); tot += loss.item(); nb += 1
        g = [x * len(b) for x in torch.autograd.grad(loss, R)]     # per-example gradients (loss is a batch mean)
        for gi, ids, Fm in ((g[0], c[:, 0], Fn), (g[2], c[:, 2], Fn), (g[1], c[:, 1], Fv)):
            gi = gi.reshape(len(b), -1).detach(); Fm.index_add_(0, ids, gi[:, :, None] * gi[:, None, :])
    model.ovr = None; out['train_loss'] = tot / nb
    for name, Fm, ids, d_ in (('nouns', Fn, tn_ids, nouns_out), ('verbs', Fv, tv_ids, verbs_out)):
        ev = eig(Fm[ids.to(dev)])                                   # [n_words, T]
        d_['fisher_top'] = ev[:, :8].tolist(); d_['fisher_trace'] = ev.sum(1).tolist()
        d_['fisher_rank_1e-5'] = rk(ev, 1e-5)
        d_['deff'] = (ev[:, :, None] / (ev[:, :, None] + alphas)).sum(1).tolist()           # effective number of parameters per alpha
        d_['occam'] = (0.5 * torch.log1p(ev[:, :, None] / alphas)).sum(1).tolist()         # Laplace log-evidence penalty (log det of posterior/prior precision)
    print('data Fisher done', f'({time.time() - t0:.0f}s) train loss {out["train_loss"]:.3f}', flush=True)
    # (4) per-word accuracy (std task: pos vs neg image) on train and val
    with torch.no_grad():
        for split in ('train', 'val'):
            d = sets[split]; cor = []
            for a in range(0, len(d), 512):
                b = d.iloc[a:a + 512]; cc = list(b.cap); p_, n_ = model.pair(cc, torch.tensor(b.pi.values)), model.pair(cc, torch.tensor(b.ni.values))
                cor.append((p_ > n_).float() + 0.5 * (p_ == n_).float())
            cor = torch.cat(cor).cpu(); C = torch.tensor(list(d.cap))
            for name, cols_, ids, d_ in (('nouns', (0, 2), tn_ids, nouns_out), ('verbs', (1,), tv_ids, verbs_out)):
                n_ = torch.zeros(len(nouns) if name == 'nouns' else len(verbs)); s_ = torch.zeros_like(n_)
                for j in cols_: n_.index_add_(0, C[:, j], torch.ones(len(C))); s_.index_add_(0, C[:, j], cor)
                d_[f'n_{split}'] = n_[ids].tolist(); d_[f'acc_{split}'] = (s_[ids] / n_[ids].clamp_min(1)).tolist()
    out['nouns'], out['verbs'] = nouns_out, verbs_out; out['seconds'] = time.time() - t0
    json.dump(out, open(args.out + '.json', 'w')); print('FISHER done', f'{out["seconds"]:.0f}s', flush=True)
@torch.no_grad()
def entpow(K=256):
    model.eval(); g = torch.Generator().manual_seed(0); iv = {v: k for k, v in verbs.items()}
    def apply(v, S_, O_):                                       # verb v on product inputs S_ (x) O_ (ancilla post-selected), unit output
        xy = torch.einsum('ca,cb->cab', model.roled(S_, 0), model.roled(O_, 1)).reshape(len(S_), -1)
        Pv = (model.verb[v] * model.vmask[v])[None].expand(len(S_), *model.verb.shape[1:])
        if args.anc:
            xy = F.pad(xy[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(S_), -1)
            out = circuit_apply(Pv, 2 * NQ + args.anc, xy).reshape(len(S_), DIM * DIM, -1)[:, :, 0]
        else: out = circuit_apply(Pv, 2 * NQ, xy)
        return F.normalize(out, dim=-1), F.normalize(torch.einsum('ca,cb->cab', model.roled(S_, 0), model.roled(O_, 1)).reshape(len(S_), -1), dim=-1)
    def lin(t):
        t = t.reshape(len(t), DIM, DIM); rA = torch.einsum('cab,cdb->cad', t, t.conj()); return (1 - torch.einsum('cad,cda->c', rA, rA).real)
    haar = lambda n: F.normalize(torch.randn(n, DIM, dtype=torch.complex64, generator=g), dim=-1).to(dev)
    trc = sets['train'].cap.tolist(); d = sets['test']; d = d[d.verb_neg.astype(bool)]
    P = model.pair(list(d.cap), torch.tensor(d.pi.values)); N = model.pair(list(d.cap), torch.tensor(d.ni.values)); vc = torch.tensor([c[1] for c in d.cap], device=P.device)
    out = []
    for v in range(len(verbs)):
        if v >= model.verb.shape[0]: break
        t, _ = apply(v, haar(K), haar(K)); e_h = lin(t).mean().item()
        ctx = [c for c in trc if c[1] == v][:K]; e_c = dev_c = None
        if ctx:
            Ps, _, Po = model.gather(ctx); t, p = apply(v, model.nstate(Ps), model.nstate(Po))
            e_c = lin(t).mean().item(); dev_c = (1 - (p.conj() * t).sum(-1).abs().pow(2)).mean().item()
        m = vc == v
        out.append({'verb': iv[v], 'n_train': int(NV_[v]), 'e_haar': e_h, 'e_ctx': e_c, 'dev_ctx': dev_c, 'n_test_vneg': int(m.sum()),
                    'acc_test_vneg': acc(P[m], N[m]) if m.any() else None})
    model.train(); return out
def unitcheck():                                                # CPU-cheap checks of the --gen / --vmat code paths
    if args.evalck: model.load_state_dict(torch.load(args.evalck, map_location=dev))
    out = {'gen': args.gen, 'iso_param': args.iso_param, 'tn_init': args.tn_init, 'evalck': args.evalck, 'n_nouns': len(nouns), 'n_verbs': len(verbs),
           'params_total': sum(p.numel() for p in model.parameters()), 'params_noun': model.noun.numel(), 'params_verb': model.verb.numel(),
           'params_image_map': sum(p.numel() for p in list(model.ln.parameters()) + list(model.img.parameters()) + list(model.feat.parameters()))}
    caps = sorted(set(sets['train'].cap)); I = torch.eye(DIM * DIM, dtype=torch.complex128, device=dev)
    dev_u = lambda V: max((V.conj().transpose(-1, -2) @ V - I).abs().max().item(), (V @ V.conj().transpose(-1, -2) - I).abs().max().item())
    with torch.no_grad():
        if args.gen != 'circuit':
            A = model.verb.detach()
            if args.gen == 'iso':
                ip = args.iso_param
                for prm in ('qr', 'exp'):                       # both parametrisations on the same tensors (unitary for any A)
                    args.iso_param = prm; out[f'unitarity_err_c128_{prm}'] = dev_u(verb_op(A, torch.complex128))
                    out[f'unitarity_err_c64_{prm}'] = dev_u(verb_op(A).to(torch.complex128))
                args.iso_param = ip
                if ip == 'qr':                                  # QR identity: Q R' = A with R' upper triangular, diag(R') > 0
                    Ac = torch.view_as_complex(A.double().contiguous()); Q = verb_op(A, torch.complex128); Rp = Q.conj().transpose(-1, -2) @ Ac
                    out['qr_lower_offdiag_max'] = torch.tril(Rp, -1).abs().max().item(); dg = torch.diagonal(Rp, dim1=-2, dim2=-1)
                    out['qr_diag_min_real'] = dg.real.min().item(); out['qr_diag_max_abs_imag'] = dg.imag.abs().max().item()
                ns = model.nstate(model.noun); out['noun_norm_err'] = (ns.abs().pow(2).sum(-1) - 1).abs().max().item()
            t = torch.cat([model.text_raw(caps[a:a + 512]) for a in range(0, len(caps), 512)])
            nr = t.abs().pow(2).sum(-1).sqrt(); out['caption_norm_min_max'] = [nr.min().item(), nr.max().item()]
            out['caption_max_abs_imag'] = t.imag.abs().max().item(); out['verb_op_dtype'] = str(verb_op(A[:1]).dtype)
        elif args.vmat:
            v0 = args.vmat; args.vmat = 0; t0 = torch.cat([model.text_raw(caps[a:a + 512]) for a in range(0, len(caps), 512)])
            args.vmat = v0; t1 = torch.cat([model.text_raw(caps[a:a + 512]) for a in range(0, len(caps), 512)])
            out['vmat_vs_circuit_apply_max_abs_diff'] = (t0 - t1).abs().max().item()
    model.train(); b = sets['train'].iloc[:256]                 # one backward pass of the score: gradients reach the word tensors (QR on CPU included)
    model.score(list(b.cap), model.image(torch.tensor(b.pi.values))).sum().backward()
    out['grad_noun_norm'] = model.noun.grad.norm().item(); out['grad_verb_norm'] = model.verb.grad.norm().item()
    out['grad_finite'] = bool(torch.isfinite(model.noun.grad).all() and torch.isfinite(model.verb.grad).all())
    json.dump(out, open(args.out + '.json', 'w'), indent=1); print('UNITCHECK', json.dumps(out), flush=True)
if args.unitcheck: unitcheck(); raise SystemExit
if args.fisher: fisher_analysis(); raise SystemExit
if args.evalck:
    model.load_state_dict(torch.load(args.evalck, map_location=dev)); r = {'evalck': args.evalck, 'split_id': record['id'], 'test': evaluate('test'), 'args': vars(args)}
    if args.entpow: r['entpow'] = entpow()
    json.dump(r, open(args.out + '.json', 'w'), indent=1); print('TEST', r['test'], flush=True); raise SystemExit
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
@torch.no_grad()
def tn_stats():                                                 # --gen != circuit: scale of the raw tensors (Adam's effective LR depends on it for scale-invariant QR / unit nouns)
    A = model.verb.detach().cpu().double(); A = A if args.gen == 'free_real' else torch.view_as_complex(A.contiguous())
    q = lambda x: [x.min().item(), x.median().item(), x.max().item()]
    cn = A.abs().pow(2).sum(-2).sqrt().flatten(); nn_ = model.noun.detach().cpu().double().reshape(len(nouns), -1).norm(dim=-1)
    st = {'verb_colnorm_min_med_max': q(cn), 'verb_fro_mean': A.flatten(1).norm(dim=-1).mean().item(), 'noun_norm_min_med_max': q(nn_)}
    if args.gen == 'iso' and args.iso_param == 'qr': st['qr_absdiagR_min_med_max'] = q(torch.diagonal(torch.linalg.qr(A)[1], dim1=-2, dim2=-1).abs().flatten())
    return st
tn0 = tn_stats() if args.gen != 'circuit' else None
if tn0: print('TNSTATS init', json.dumps(tn0), flush=True)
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
    sched.step(m); hist.append({'epoch': ep, 'loss': tot, **v, **({'tn': tn_stats()} if tn0 else {})})
    print(f'ep {ep} loss {tot:.1f} val {v} ({time.time() - t0:.0f}s)', flush=True)
    if m > best + 1e-3: best, best_ep, bad = m, ep, 0; torch.save(model.state_dict(), args.out + '.pt')
    if ema is not None: model.load_state_dict(cur); model.train()
    else:
        bad += 1
        if bad >= args.patience: break
model.load_state_dict(torch.load(args.out + '.pt'))
res = {'best_epoch': best_ep, 'split_id': record['id'], 'val': evaluate('val'), 'test': evaluate('test'), 'args': vars(args), 'history': hist, **({'tn_init_stats': tn0} if tn0 else {})}
json.dump(res, open(args.out + '.json', 'w'), indent=1)
print('TEST', res['test'], flush=True)
