import math
# Two-slot VQC (qclip): the grid model's two-slot readout with every text component a parametrised qubit circuit.
# Text (DisCoCirc-style noun wires, no post-selection): noun = 3-qubit state U_n|000>, adjective = 3-qubit unitary on its noun wire,
#   relation = 6-qubit unitary on the subject (x) object wires. Layers of U3 rotations + a controlled-RZ ring (identity at angle 0).
# Image: MaskCLIP patch-mean feature -> LayerNorm -> trainable Linear -> 64 complex amplitudes, amplitude-encoded on two 3-qubit
#   slots |h>. att: s = log |<U_a1 n1 (x) U_a2 n2 | h_sym>|, h_sym = normalised (h + SWAP h); rel: s = log |<R (x (x) y) | h>|.
#   All states unit norm, so no caption-norm bias. Loss, data, selection and evaluation as grid_model_v3.py.
import argparse, re, json, time, torch, yaml, pandas as pd, numpy as np
import torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from modules.data_pipeline.splits import assign

ap = argparse.ArgumentParser()
ap.add_argument('--tokens', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--split_seed', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--L', type=int, default=3); ap.add_argument('--Lrel', type=int, default=3); ap.add_argument('--feat', default='mean', choices=['mean', 'both'])   # both: + the crop's pooled CLIP vector (crop_embeddings.pt)
ap.add_argument('--ent', default='crz', choices=['crz', 'crzxx'])   # crzxx: + an XX-rotation ring per layer (non-diagonal, identity at 0)
ap.add_argument('--param', default='circuit', choices=['circuit', 'free'])   # free: noun = free unit vector, adj/rel = exp(iA) full unitaries
ap.add_argument('--image', default='general', choices=['general', 'product', 'product2'])   # product: image = t (x) t; product2: t1 (x) t2 (ordered), t in C^8 (grid D1 mean-token form)
ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--patience', type=int, default=10)
ap.add_argument('--tau', type=float, default=0.25)
ap.add_argument('--anc', type=int, default=0)   # post-selected ancilla qubits on adjective and relation circuits (learned caption norm p0, M1); circuit param only
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--kd', default='')   # comma-separated teacher checkpoints (same split): distil their mean log-score (an ensemble) into this model
ap.add_argument('--nq', type=int, default=3)   # qubits per noun wire (image = 2*nq qubits, 4^nq amplitudes)
ap.add_argument('--kdw', type=float, default=1.0)   # weight of the distillation KL (softmax over the batch at temperature tau, both directions)
ap.add_argument('--calloss', type=int, default=0)   # train on calibrated scores: 1 log-domain mean, 2 detached log mean, 3 linear-domain mean (caption's mean over batch images)
ap.add_argument('--calref', default='val', choices=['val', 'same'])   # calibration reference images: val split (default) or the evaluated split (old)
ap.add_argument('--R', type=int, default=1)   # registers trained jointly: score = mean log-overlap over R copies (product-state readout)
ap.add_argument('--ens', default='')   # comma-separated checkpoints (same split): no training, evaluate the mean log-score (product of registers)
ap.add_argument('--select', default='calibrated', choices=['raw', 'calibrated'])   # v2: select on val calibrated accuracy
ap.add_argument('--model', default='vqc', choices=['vqc', 'tn'])   # tn: classical control (CP tensors, cosine with a learned d-dim image map)
ap.add_argument('--readout', default='ps', choices=['ps', 're', 'local'])   # ps: log|<t|i>| (post-selected Born overlap); re: Re<t^|i> (linear, unit caption); local: reduced-state observables (as slot_svo.py)
ap.add_argument('--vinit', type=float, default=0.01)   # adjective / relation angle init scale (0.01 = near identity = lazy; ~1 leaves the lazy regime)
ap.add_argument('--d', type=int, default=512); ap.add_argument('--rank', type=int, default=128); ap.add_argument('--tn_born', action='store_true')   # tn_born: score log|cos|
ap.add_argument('--relwire', type=int, default=0)   # >0: relation = its own QV-qubit state (O(1) init) between the noun slots, then a shared coupling W; local readout + relation-slot observable
ap.add_argument('--rcoup', type=int, default=0); ap.add_argument('--rcinit', type=float, default=0.3)   # relwire: + per-relation coupling circuit (layers, init scale) after W
ap.add_argument('--wl', type=int, default=2); ap.add_argument('--winit', type=float, default=0.3)   # relwire: W layers, init scale
args = ap.parse_args()
assert not args.relwire or (args.readout == 'local' and args.param == 'circuit'), 'relwire needs --readout local --param circuit'
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; CD = torch.complex64

# ---------------- data (same parsing / split / vocabulary rules as patch_probe.py)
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
_true = set(p for s_, p in zip(d.subset, d.true_caption_p) if s_ == 'rel'); d['attested'] = [s_ == 'rel' and fp in _true for s_, fp in zip(d.subset, d.false_caption_p)]   # rel items whose false caption is a real caption elsewhere: blind baselines are at chance here (.48)
tok = torch.load(args.tokens); id2row = {int(i): k for k, i in enumerate(tok['ids'].tolist())}
T = tok['tokens']; NP_, G2, _ = T.shape; W = int(round(G2 ** 0.5)); assert W * W == G2
T = T.float().mean(1)   # per-image mean patch feature [N, F]
if args.feat == 'both':
    emb = torch.load(f'{args.data}/processed/crop_embeddings.pt')
    T = torch.cat([T, torch.stack([emb[int(i)].float() if int(i) in emb else torch.zeros(T.shape[1]) for i in tok['ids'].tolist()])], 1)
print('image feature', args.feat, tuple(T.shape), 'missing pooled', sum(int(i) not in emb for i in tok['ids'].tolist()) if args.feat == 'both' else 0, flush=True)
d['tok'] = d.image_id.map(lambda i: id2row.get(int(i), -1)); d = d[d.tok >= 0].reset_index(drop=True)
if args.smoke:
    d = pd.concat([d[d.split == s].sample(n, random_state=0) for s, n in [('train', 2048), ('val', 512), ('test', 512)]]).reset_index(drop=True)
nouns, adjs, rels = {}, {}, {}
def enc(p):
    if p[0] == 'att': return ('att', [(adjs.setdefault(a, len(adjs)), nouns.setdefault(n, len(nouns))) for a, n in p[1]])
    x, r, y = p[1]; return ('rel', (nouns.setdefault(x, len(nouns)), rels.setdefault(r, len(rels)), nouns.setdefault(y, len(nouns))))
for p_ in d[d.split == 'train'].true_caption_p: enc(p_)
nv = (len(nouns), len(adjs), len(rels))
for col in ['true_caption_p', 'false_caption_p']:
    d[col[:-2] + '_e'] = d[col].map(enc)
print('rows', d.split.value_counts().to_dict(), 'train vocab nouns/adjs/rels', nv, 'all', (len(nouns), len(adjs), len(rels)), flush=True)
tr, val, test = d[d.split == 'train'], d[d.split == 'val'], d[d.split == 'test']

# ---------------- model: qubit circuits
NQ = args.nq; DIM = 2 ** NQ; NP_ENT = 5 if args.ent == 'crzxx' else 4; DV = 2 ** args.relwire
def bits(n): s = torch.arange(2 ** n); return torch.stack([(s >> (n - 1 - q)) & 1 for q in range(n)], 1).float()
BITS = {n: bits(n).to(dev) for n in range(1, 2 * NQ + 4 + args.relwire)}
def u3(t):                                                   # t [..., 3] -> [..., 2, 2]
    th, ph, la = t[..., 0], t[..., 1], t[..., 2]
    c, s_ = torch.cos(th / 2).to(CD), torch.sin(th / 2).to(CD)
    e = lambda x: torch.exp(1j * x.to(CD))
    return torch.stack([torch.stack([c, -e(la) * s_], -1), torch.stack([e(ph) * s_, e(ph + la) * c], -1)], -2)
def circuit(prm, n):                                         # prm [B, L, n, 4] -> unitary [B, 2^n, 2^n]
    B, L = prm.shape[:2]; b = BITS[n]; U = None
    for l in range(L):
        g = u3(prm[:, l, :, :3]); K = g[:, 0]
        for q in range(1, n): K = torch.einsum('bij,bkl->bikjl', K, g[:, q]).reshape(B, 2 ** (q + 1), 2 ** (q + 1))
        ph = (prm[:, l, :, 3][:, None, :] * (b[None] * (torch.roll(b, -1, 1)[None] - 0.5))).sum(-1)   # CRZ ring q -> q+1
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

class SlotVQC(nn.Module):
    def __init__(s):
        super().__init__()
        if args.param == 'circuit':
            s.noun = nn.Parameter(torch.randn(len(nouns), args.L, NQ, NP_ENT))
            s.adj = nn.Parameter(torch.randn(len(adjs), args.L, NQ + args.anc, NP_ENT) * args.vinit)
            s.rel = nn.Parameter(torch.randn(len(rels), args.Lrel, 2 * NQ + args.anc, NP_ENT) * args.vinit) if not args.relwire else nn.Parameter(torch.randn(len(rels), args.Lrel, args.relwire, NP_ENT))
            if args.relwire: s.wc = nn.Parameter(torch.randn(1, args.wl, 2 * NQ + args.relwire, NP_ENT) * args.winit)
            if args.relwire and args.rcoup: s.rc = nn.Parameter(torch.randn(len(rels), args.rcoup, 2 * NQ + args.relwire, NP_ENT) * args.rcinit)
        else:
            s.noun = nn.Parameter(torch.randn(len(nouns), DIM, 2) / 2 ** 0.5)
            s.adj = nn.Parameter(torch.randn(len(adjs), DIM, DIM, 2) * 0.01)
            s.rel = nn.Parameter(torch.randn(len(rels), DIM * DIM, DIM * DIM, 2) * 0.01)
        s.ln = nn.LayerNorm(T.shape[-1]); s.img = nn.Linear(T.shape[-1], 2 * ({'product': DIM, 'product2': 2 * DIM}.get(args.image, DIM * DIM) * (2 if args.readout == 'local' else 1) + DV * DV * (args.relwire > 0)))
    def unitary(s, prm, n):
        if args.param == 'circuit': return circuit(prm, n)
        A = torch.view_as_complex(prm.contiguous()); A = (A + A.conj().transpose(-1, -2)) / 2
        return torch.matrix_exp(1j * A)
    def apply(s, prm, n, v):                                    # unitary on n wires (+ anc post-selected ancillas starting and ending in |0>)
        if args.param == 'circuit':
            if args.anc: v = F.pad(v[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(v), -1)
            return circuit_apply(prm, n + args.anc, v).reshape(len(v), 2 ** n, -1)[:, :, 0]
        if not args.anc: return torch.einsum('cab,cb->ca', s.unitary(prm, n), v)
        v = F.pad(v[:, :, None], (0, 2 ** args.anc - 1)).reshape(len(v), -1)
        return torch.einsum('cab,cb->ca', s.unitary(prm, n + args.anc), v).reshape(len(v), 2 ** n, -1)[:, :, 0]
    def nstate(s, ids):
        if args.param == 'circuit': return circuit(s.noun[ids], NQ)[:, :, 0]
        v = torch.view_as_complex(s.noun[ids].contiguous()); return v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
    def image_H(s, idx):
        v = torch.view_as_complex(s.img(s.ln(T[idx].to(dev))).reshape(len(idx), -1, 2).contiguous())
        if args.readout == 'local':                                 # [i, 2, DIM, DIM] Hermitian observables (subject / object wires), joint unit Frobenius
            M = v[:, :2 * DIM * DIM].reshape(len(idx), 2, DIM, DIM); Hm = (0.5 * (M + M.conj().transpose(-1, -2))).reshape(len(idx), -1)
            if args.relwire:                                        # + relation-register observable H_V, joint unit Frobenius over A, B, V
                Mv = v[:, 2 * DIM * DIM:].reshape(len(idx), DV, DV); Hm = torch.cat([Hm, (0.5 * (Mv + Mv.conj().transpose(-1, -2))).reshape(len(idx), -1)], -1)
            return Hm / Hm.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        if args.image == 'product': v = torch.einsum('ia,ib->iab', v, v).reshape(len(idx), -1)
        if args.image == 'product2': v = torch.einsum('ia,ib->iab', v[:, :DIM], v[:, DIM:]).reshape(len(idx), -1)
        return v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)          # [B, 64] unit
    def score(s, caps, h):
        out = torch.zeros(len(caps), h.shape[0], device=h.device)
        ai = [k for k, c in enumerate(caps) if c[0] == 'att']; ri = [k for k, c in enumerate(caps) if c[0] == 'rel']
        if ai:
            if args.readout != 'local':
                H = h.reshape(-1, DIM, DIM); Hs = H + H.transpose(-1, -2)
                Hs = Hs / Hs.abs().pow(2).sum((-1, -2), keepdim=True).sqrt().clamp_min(1e-12)
            def NP(j):
                a = torch.tensor([caps[k][1][j][0] for k in ai], device=dev); n = torch.tensor([caps[k][1][j][1] for k in ai], device=dev)
                return s.apply(s.adj[a], NQ, s.nstate(n))
            if args.readout == 'local':                             # order-free pair: tr((rho_1 + rho_2)(H_A + H_B))/2, rho_j = unit NP_j state
                P0, P1 = F.normalize(NP(0), dim=-1), F.normalize(NP(1), dim=-1); Hl = h[:, :2 * DIM * DIM].reshape(-1, 2, DIM, DIM).sum(1)
                rho = torch.einsum('ca,cb->cab', P0, P0.conj()) + torch.einsum('ca,cb->cab', P1, P1.conj())
                out[ai] = 0.5 * torch.einsum('cab,iba->ci', rho, Hl).real
            else:
                N0, N1 = NP(0), NP(1)
                if args.readout == 're': N0, N1 = F.normalize(N0, dim=-1), F.normalize(N1, dim=-1)
                amp = torch.einsum('ca,cb,iab->ci', N0.conj(), N1.conj(), Hs)
                out[ai] = amp.real if args.readout == 're' else torch.log(amp.abs() + 1e-12)
        if ri:
            x = torch.tensor([caps[k][1][0] for k in ri], device=dev); r = torch.tensor([caps[k][1][1] for k in ri], device=dev)
            y = torch.tensor([caps[k][1][2] for k in ri], device=dev)
            if args.relwire:                                        # |x> (x) |r> (x) |y>, shared W, then per-relation C_r (if --rcoup)
                n_ = 2 * NQ + args.relwire
                t = torch.einsum('ca,cv,cb->cavb', s.nstate(x), circuit(s.rel[r], args.relwire)[:, :, 0], s.nstate(y)).reshape(len(ri), -1)
                t = circuit_apply(s.wc.expand(len(ri), *s.wc.shape[1:]), n_, t)
                if args.rcoup: t = circuit_apply(s.rc[r], n_, t)
                tt = F.normalize(t, dim=-1).reshape(len(ri), DIM, DV, DIM); Hl = h[:, :2 * DIM * DIM].reshape(-1, 2, DIM, DIM); Hv = h[:, 2 * DIM * DIM:].reshape(-1, DV, DV)
                rA = torch.einsum('cavb,cdvb->cad', tt, tt.conj()); rB = torch.einsum('cavb,cave->cbe', tt, tt.conj()); rV = torch.einsum('cavb,cawb->cvw', tt, tt.conj())
                out[ri] = (torch.einsum('cad,ida->ci', rA, Hl[:, 0]) + torch.einsum('cad,ida->ci', rB, Hl[:, 1]) + torch.einsum('cvw,iwv->ci', rV, Hv)).real
                return out
            xy = torch.einsum('ca,cb->cab', s.nstate(x), s.nstate(y)).reshape(len(ri), -1)
            t = s.apply(s.rel[r], 2 * NQ, xy)
            if args.readout == 'local':                             # tr(rho_A H_A) + tr(rho_B H_B), reduced states of the unit caption
                tt = F.normalize(t, dim=-1).reshape(len(ri), DIM, DIM); Hl = h.reshape(-1, 2, DIM, DIM)
                rA = torch.einsum('cab,cdb->cad', tt, tt.conj()); rB = torch.einsum('cab,cae->cbe', tt, tt.conj())
                out[ri] = (torch.einsum('cad,ida->ci', rA, Hl[:, 0]) + torch.einsum('cad,ida->ci', rB, Hl[:, 1])).real
            elif args.readout == 're': out[ri] = torch.einsum('cx,ix->ci', F.normalize(t, dim=-1).conj(), h).real
            else: out[ri] = torch.log(torch.einsum('cx,ix->ci', t.conj(), h).abs() + 1e-12)
        return out

class TNARO(nn.Module):   # rel: t = sum_r (A_r.x)(B_r.y) C_r ; att: np = n + sum_r (P_r.n) Q_r per adjective, t = sum_r (S_r.np1)(S_r.np2) U_r (shared, symmetric) ; score = cos(t, image)
    def __init__(s):
        super().__init__(); d, R = args.d, args.rank
        s.noun = nn.Parameter(torch.randn(len(nouns), d) / d ** 0.5)
        s.rel = nn.Parameter(torch.randn(len(rels), 3, R, d) / d ** 0.5)
        s.adj = nn.Parameter(torch.randn(len(adjs), 2, R, d) * 0.01)
        s.andS = nn.Parameter(torch.randn(R, d) / d ** 0.5); s.andU = nn.Parameter(torch.randn(R, d) / d ** 0.5)
        s.ln = nn.LayerNorm(T.shape[-1]); s.img = nn.Linear(T.shape[-1], d)
    def image_H(s, idx): return F.normalize(s.img(s.ln(T[idx].to(dev))), dim=-1)
    def text(s, caps):
        out = torch.zeros(len(caps), args.d, device=dev)
        ai = [k for k, c in enumerate(caps) if c[0] == 'att']; ri = [k for k, c in enumerate(caps) if c[0] == 'rel']
        if ai:
            def NP(j):
                a = torch.tensor([caps[k][1][j][0] for k in ai], device=dev); n = s.noun[torch.tensor([caps[k][1][j][1] for k in ai], device=dev)]
                A = s.adj[a]; return n + torch.einsum('cr,crd->cd', torch.einsum('crd,cd->cr', A[:, 0], n), A[:, 1])
            out[ai] = torch.einsum('cr,rd->cd', (NP(0) @ s.andS.T) * (NP(1) @ s.andS.T), s.andU)
        if ri:
            c = torch.tensor([caps[k][1] for k in ri], device=dev); V = s.rel[c[:, 1]]; x, y = s.noun[c[:, 0]], s.noun[c[:, 2]]
            out[ri] = torch.einsum('cr,cr,crd->cd', torch.einsum('crd,cd->cr', V[:, 0], x), torch.einsum('crd,cd->cr', V[:, 1], y), V[:, 2])
        return F.normalize(out, dim=-1)
    def score(s, caps, h): x = s.text(caps) @ h.T; return torch.log(x.abs() + 1e-12) if args.tn_born else x

class Multi(nn.Module):                                         # R registers, one loss on the product readout
    def __init__(s, R): super().__init__(); s.m = nn.ModuleList([SlotVQC() for _ in range(R)])
    def image_H(s, idx): return idx
    def score(s, caps, idx): return torch.stack([m_.score(caps, m_.image_H(idx)) for m_ in s.m]).mean(0)
model = (TNARO() if args.model == 'tn' else Multi(args.R) if args.R > 1 else SlotVQC()).to(dev)
teacher = []
if args.kd:
    for p in args.kd.split(','):
        t_ = SlotVQC().to(dev); t_.load_state_dict(torch.load(p)); t_.eval(); [q.requires_grad_(False) for q in t_.parameters()]; teacher.append(t_)
    print('KD teacher', len(teacher), 'members, weight', args.kdw, flush=True)
kl = lambda s_, t_: F.kl_div(F.log_softmax(s_, -1), F.log_softmax(t_, -1), log_target=True, reduction='batchmean')
print('params', sum(p.numel() for p in model.parameters()), f'param {args.param} image {args.image} L {args.L} Lrel {args.Lrel} qubits text {2*NQ} image {2*NQ}', flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)
def feats(rows): return model.image_H(torch.tensor(rows.tok.values))

@torch.no_grad()
def evaluate(rows, controls=False):
    model.eval(); res = {}
    for sub in ['att', 'rel']:
        r = rows[rows.subset == sub].reset_index(drop=True)
        if len(r) == 0: continue
        pos, neg, shp, shn = [], [], [], []
        perm = torch.randperm(len(r), generator=torch.Generator().manual_seed(0))
        for a in range(0, len(r), 512):
            b = r.iloc[a:a + 512]; H = feats(b); Hs = feats(r.iloc[perm[a:a + 512].numpy()])
            cp, cn = list(b.true_caption_e), list(b.false_caption_e)
            pos.append(model.score(cp, H).diagonal()); neg.append(model.score(cn, H).diagonal())
            if controls: shp.append(model.score(cp, Hs).diagonal()); shn.append(model.score(cn, Hs).diagonal())
        pos, neg = torch.cat(pos), torch.cat(neg)
        acc = lambda p_, n_: ((p_ > n_).float() + 0.5 * (p_ == n_).float()).mean().item()
        res[f'{sub}_acc'] = acc(pos, neg)
        if sub == 'rel': am = torch.tensor(r.attested.values, dtype=torch.bool, device=pos.device); res['rel_attested_acc'] = acc(pos[am], neg[am]); res['rel_attested_n'] = int(am.sum())
        if controls:
            res[f'{sub}_shuffled'] = acc(torch.cat(shp), torch.cat(shn)); res[f'{sub}_gap'] = res[f'{sub}_acc'] - res[f'{sub}_shuffled']
            rr = val[val.subset == sub].reset_index(drop=True) if args.calref == 'val' else r
            ref = feats(rr.sample(min(1024, len(rr)), random_state=0)); res['calref'] = args.calref
            mp = torch.cat([model.score(list(r.true_caption_e.iloc[a:a + 256]), ref).mean(1) for a in range(0, len(r), 256)])
            mn = torch.cat([model.score(list(r.false_caption_e.iloc[a:a + 256]), ref).mean(1) for a in range(0, len(r), 256)])
            res[f'{sub}_calibrated'] = acc(pos - mp, neg - mn); res[f'{sub}_prior_only'] = acc(mp, mn)
            if sub == 'rel': res['rel_attested_calibrated'] = acc((pos - mp)[am], (neg - mn)[am]); res['rel_attested_prior_only'] = acc(mp[am], mn[am]); res['rel_attested_shuffled'] = acc(torch.cat(shp)[am], torch.cat(shn)[am])
    model.train(); return res

if args.ens:
    members = []
    for p in args.ens.split(','):
        m_ = SlotVQC().to(dev); m_.load_state_dict(torch.load(p)); m_.eval(); members.append(m_)
    class Ens(nn.Module):
        def image_H(s, idx): return idx
        def score(s, caps, idx): return torch.stack([m_.score(caps, m_.image_H(idx)) for m_ in members]).mean(0)
    model = Ens()
    res = {'ens': args.ens.split(','), 'val': evaluate(val, True), 'test': evaluate(test, True), 'args': vars(args)}
    json.dump(res, open(args.out + '.json', 'w'), indent=1); print('TEST', res['test'], flush=True); raise SystemExit
best, best_ep, bad, hist = -1, -1, 0, []
for ep in range(args.epochs):
    t0 = time.time(); trp = tr.sample(frac=1, random_state=args.seed * 1000 + ep); tot = 0
    for a in range(0, len(trp) - args.batch + 1, args.batch):
        b = trp.iloc[a:a + args.batch]; H = feats(b)
        S = model.score(list(b.true_caption_e), H) / args.tau
        if args.calloss == 1: S = S - S.mean(1, keepdim=True)   # calibrated loss: remove each caption's mean log-score over the batch images (its image-independent prior)
        elif args.calloss == 2: S = S - S.mean(1, keepdim=True).detach()   # same, prior treated as a constant (no gradient through the mean)
        elif args.calloss == 3: S = S - (0.5 * (torch.logsumexp(2 * S * args.tau, 1, keepdim=True) - math.log(S.shape[1]))) / args.tau   # linear domain: log sqrt(mean_i |<c|i>|^2)
        same = torch.tensor([[ci == cj for cj in b.true_caption] for ci in b.true_caption], device=dev)
        msk = same & ~torch.eye(len(b), dtype=torch.bool, device=dev); S = S.masked_fill(msk, -1e4)
        if teacher:
            with torch.no_grad(): St = (torch.stack([t_.score(list(b.true_caption_e), t_.image_H(torch.tensor(b.tok.values))) for t_ in teacher]).mean(0) / args.tau).masked_fill(msk, -1e4)
        lab = torch.arange(len(b), device=dev)
        loss = (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2
        if teacher: loss = loss + args.kdw * (kl(S, St) + kl(S.T, St.T)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    v = evaluate(val, controls=args.select == 'calibrated')
    key = 'calibrated' if args.select == 'calibrated' else 'acc'
    m = (v.get(f'att_{key}', 0) + v.get(f'rel_{key}', 0)) / 2
    sched.step(m); hist.append({'epoch': ep, 'loss': tot, **v})
    print(f'ep {ep} loss {tot:.1f} val {v} ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)', flush=True)
    if m > best + 1e-3: best, best_ep, bad = m, ep, 0; torch.save(model.state_dict(), args.out + '.pt')
    else:
        bad += 1
        if bad >= args.patience: break
model.load_state_dict(torch.load(args.out + '.pt'))
res = {'best_epoch': best_ep, 'val': evaluate(val, True), 'test': evaluate(test, True), 'args': vars(args), 'history': hist}
json.dump(res, open(args.out + '.json', 'w'), indent=1)
print('TEST', res['test'], flush=True)
