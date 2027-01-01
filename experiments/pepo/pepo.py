"""PEPO Stage A, spec v3 (wf3/pepo_stageA_spec_v3.md; v2 + wf2/verify_specv2.md fixes).  Image = g x g lattice of site tensors A_p[i,o,l,r,u,dn] (shared generators,
geometric mixing), text = yanked tree (arm family T, primary) or Joint's fact MLP (family P, secondary); exact contraction by the row scheme.

  pepo.py run <comb.pt> <cells.pt> <out> <arm:seed>...     training, same Task/loss/optimiser/selection as comb2.py cell Um
  pepo.py mi0 <cells.pt> [n]                                 neighbour MI at init on n real photos (step P0)
  pepo.py bench                                              forward/backward time and memory of two_point (GPU)
Arms: T2 T1 T2G T2F T2F1 T2N T2PS T2X T2c T2S T1g T2D T1D  |  P2 P1 P2G P2F P2N P2X P2c P2S P1g  |  JC JCn JCC JCCn JCCtn JCt JCtn (Joint on cells)
      wf6 (M4b): T2N2 = T2 + object-vs-piece negative (theory_negatives P3), T2NR = T2 + same-photo noun-replacement negative (its control). Exact arm names only;
      both need N2_PIECES=<n2pieces.pt> (n2pieces.py) and add N2_LAMBDA (1) * softplus(S_neg - S_pos), summed over the photos with a piece entry / batch size,
      on the VG-fact task only (caption facts have no object node).  Every other arm is unchanged (bit-identical to bf7cfe04).
      wf8 (collapse fix, addendum 31 Dec ~23:00): suffix D = decoupled per-cell readout field (T2D; T1D = T1 + the field).  Each cell m gets its own
      positive weight w_m(i,o) = d^2 softmax(psi(z_m)) on the physical index of its INSERTION only (O^a -> w_m(a) O^a; the trace T, hence Z, every
      environment and phi's copy / cut mixture are untouched).  psi is a separate MLP (260-128-d^2, last layer 0: w = 1 exactly at init), built after
      every other module, so T2D's init equals T2's.  Lattice diagnostics (mi_*) stay on the bond network; *_w = with the field.  Every other arm is unchanged.
      wf8b: T2DO (the plan's "T2DS"; T2DS itself would parse as T2D + permuted lattice and is refused) = T2D + a same-object two-insertion term with
      constructed regrouping negatives.  Needs DO_PAIRS=<dopairs.pt> (dopairs.py): per VG-task photo with an entry (first DO_NPAIR (32) in batch order,
      triple + alternative drawn with rng2), the two facts ta, tc sharing a subject instance X are grafted into ONE network (gf_raster, 4 insertions on
      distinct sites, subject weights exp(f1 - base/2) restricted to the assigned instance's cells, objects free: L_exact's contraction) and scored
      (X, X) against the regroupings (X, Y) and (Y, X); term = DO_LAMBDA * mean InfoNCE over the 3.  DO_LAMBDA = auto (default): at step 0, in eval mode,
      on 4 batches of a separate rng, lambda = mean |grad main loss| / mean |grad pair term| over all parameters, clipped to [.1, 10]; stored in the checkpoint.
      T2DO has exactly T2D's parameters and init and uses rng2 only, so its main batches equal T2D's.  With DO_PAIRS set, every D = 2 arm logs the
      held pair contrast (K and prodK) at each eval (no_grad, own rng).  Every other arm is unchanged.
Env: STEPS (9000) DEV QCHUNK (64) CKPT_ROWS (1) GRP (edges.pt) GRP_LAMBDA (.5) COMB_SRC (dir with joint.py, weak.py) MIX (G) TF32 (0)
     XC_DEV (device holding cells.pt X; default DEV: N x 64 x 256 fp16 = 3.5 GB at 108k rows; 'cpu' keeps it in host RAM)
     GATHER (select = index_select, default, accepted 31 Dec; index = v3a advanced indexing, bit-deterministic, +11% time)  BS (256)
     Resume (wf4): CKPT_EVERY (500 steps) MAX_SEC (0 = no limit; >0: checkpoint and stop after this many seconds) STOP_EXIT (0).  STOP_AT (wf8; 0 = off): stop after that step.
     run() checkpoints {out}/{arm}_s{seed}.ckpt.pt atomically every CKPT_EVERY steps and on SIGTERM / SIGUSR1 / SIGXCPU / SIGINT, and resumes from it on start.
"""
import os, sys, ast, math, json, time, random, signal, itertools, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
dev = os.environ.get('DEV', 'cuda' if torch.cuda.is_available() else 'cpu')
COMB_SRC = os.environ.get('COMB_SRC', '/SAN/intelsys/discoviz/tlimback_qclip/comb')
torch.backends.cuda.matmul.allow_tf32 = os.environ.get('TF32', '0') == '1'; torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32
GATHER = os.environ.get('GATHER', 'select'); assert GATHER in ('select', 'index'), GATHER

def take(f, name):
    """copy one top-level definition from joint.py / weak.py (as comb2.py does), without running their module headers"""
    s = open(os.path.join(COMB_SRC, f)).read(); n = [x for x in ast.parse(s).body if getattr(x, 'name', '') == name]; exec(ast.get_source_segment(s, n[0]), globals())

def mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, o))

# ------------------------------------------------------------------ lattice bookkeeping
def cell_boxes(g):
    """[P, 4] boxes (x0, y0, x1, y1) in image fractions; site p = g r + c, r = row (y), c = column (x)"""
    r, c = torch.meshgrid(torch.arange(g), torch.arange(g), indexing='ij'); r, c = r.flatten().to(torch.get_default_dtype()), c.flatten().to(torch.get_default_dtype())
    return torch.stack([c / g, r / g, (c + 1) / g, (r + 1) / g], -1)

def cell_z(x, g):
    """x [B, P, 256] cell features -> z [B, P, 260] = feature, centre, size (Joint's z)"""
    b = cell_boxes(g).to(x.device); B = x.shape[0]
    x = x.to(torch.get_default_dtype()) if x.dtype == torch.float16 else x; b = b.to(x.dtype)
    return torch.cat([x, ((b[:, :2] + b[:, 2:]) / 2).expand(B, -1, -1), (b[:, 2:] - b[:, :2]).expand(B, -1, -1)], -1)

_PO = {}
def pair_order(g):
    """(pi, pj), pi < pj, in the order two_point returns the K blocks: per row r, cross-row pairs (p1 major) then same-row pairs (c2 major)"""
    if g not in _PO:
        pi, pj = [], []
        for r in range(g):
            for p1 in range(g * r):
                for c2 in range(g): pi.append(p1); pj.append(g * r + c2)
            for c2 in range(g):
                for c1 in range(c2): pi.append(g * r + c1); pj.append(g * r + c2)
        _PO[g] = (torch.tensor(pi), torch.tensor(pj))
    return _PO[g]

def pair_pos(g):
    pi, pj = pair_order(g); return {(a, b): k for k, (a, b) in enumerate(zip(pi.tolist(), pj.tolist()))}

def edges(g):
    """neighbour pairs in edges.pt order: horizontal (p, p+1) then vertical (p, p+g); -> positions in pair_order"""
    E = [(p, p + 1) for p in range(g * g) if p % g < g - 1] + [(p, p + g) for p in range(g * g - g)]; pos = pair_pos(g)
    return E, torch.tensor([pos[e] for e in E])

def pair_geom(b):
    """Joint.pair, verbatim (relative geometry of all pairs [Q, M, M, 12])"""
    c, w = (b[..., :2] + b[..., 2:]) / 2, (b[..., 2:] - b[..., :2]).clamp(min=1e-3); A, B = b[:, :, None], b[:, None]; both = (torch.minimum(A[..., 2:], B[..., 2:]) - torch.maximum(A[..., :2], B[..., :2])).clamp(min=0).prod(-1); ar = w.prod(-1); aa, bb = ar[:, :, None].expand_as(both), ar[:, None].expand_as(both); d = c[:, None] - c[:, :, None]
    return torch.cat([d, d / w[:, :, None], d / w[:, None], (w.log()[:, None] - w.log()[:, :, None]), torch.stack([both / aa, both / bb, both / (aa + bb - both).clamp(min=1e-6), (d ** 2).sum(-1).sqrt()], -1)], -1).clamp(-5, 5)

# ------------------------------------------------------------------ folding of boundary legs
def _fold_mats(g, Dh, Dv, chi, device, dtype):
    """per-site matrices for the l, r, u, dn legs: identity inside; on an outer leg sum all values into index 0.
    Horizontal outer legs of a row fold only the h part of the composite (h, chi) leg (the filter bond passes to the next row);
    the first site's l and the last site's r fold completely (filter MPS boundaries = ones)."""
    P = g * g; Ih, Iv = torch.eye(Dh, device=device, dtype=dtype), torch.eye(Dv, device=device, dtype=dtype)
    full = lambda n: torch.zeros(n, n, device=device, dtype=dtype).index_fill_(0, torch.tensor([0], device=device), 1.)
    part = torch.kron(full(Dh // chi), torch.eye(chi, device=device, dtype=dtype))
    ml = torch.stack([(full(Dh) if p == 0 else part) if p % g == 0 else Ih for p in range(P)])
    mr = torch.stack([(full(Dh) if p == P - 1 else part) if p % g == g - 1 else Ih for p in range(P)])
    mu = torch.stack([full(Dv) if p < g else Iv for p in range(P)]); md = torch.stack([full(Dv) if p >= P - g else Iv for p in range(P)])
    return ml, mr, mu, md

def fold(T, O, g, chi):
    """T [B,P,l,r,u,dn], O [B,P,n,l,r,u,dn] -> folded copies (outer legs carry their sum at index 0)"""
    ml, mr, mu, md = _fold_mats(g, T.shape[2], T.shape[4], chi, T.device, T.dtype)
    T = torch.einsum('bplrud,pLl,pRr,pUu,pXd->bpLRUX', T, ml, mr, mu, md)
    O = torch.einsum('bpalrud,pLl,pRr,pUu,pXd->bpaLRUX', O, ml, mr, mu, md)
    return T, O

# ------------------------------------------------------------------ exact two-point function, row scheme
def half(ts, Dv):
    """site tensors [..., l, r, u, dn] (equal leading dims) along a row -> [..., l, r, U, Dn], column 0 most significant"""
    m = ts[0]
    for t in ts[1:]:
        lead, l, U, V, r = m.shape[:-4], m.shape[-4], m.shape[-2], m.shape[-1], t.shape[-3]
        m = torch.einsum('...lkUV,...krud->...lrUuVd', m, t).reshape(*lead, l, r, U * Dv, V * Dv)
    return m

def _abs(x, t, c, g, Dv, Dh, back):
    """in-row frontier [B, S, Dv^g * Dh] (vertical legs, column 0 most significant, then h) through the site at column c.
    forward: frontier before c -> after c; back: environment over the frontier after c -> over the frontier before c.
    x or t may have S = 1; it is expanded explicitly (v1 reshape bug fixed: output is [B, max S, F])."""
    B, S, St = x.shape[0], x.shape[1], t.shape[1]; Sx = max(S, St)
    xv = x.reshape(B, S, Dv ** c, Dv, Dv ** (g - 1 - c), Dh)
    if S < Sx: xv = xv.expand(B, Sx, *xv.shape[2:])
    if St < Sx: t = t.expand(B, Sx, *t.shape[2:])
    y = torch.einsum('bspdqr,bslrud->bspuql' if back else 'bspuql,bslrud->bspdqr', xv, t)
    return y.reshape(B, Sx, -1)

def same_row(T, O, r, tp, bt, g, chi):
    """pairs inside row r: [B, g(g-1)/2, n, n] (c2 major, c1 minor); tp = top[r], bt = bot[r+1] over (chi, U)"""
    B, Dh, Dv, n = T.shape[0], T.shape[2], T.shape[4], O.shape[2]; NV = Dv ** g
    pad = lambda v: torch.cat([v.reshape(B, chi, NV).transpose(1, 2), v.new_zeros(B, NV, Dh - chi)], -1).reshape(B, 1, NV * Dh)
    env = [None] * (g + 1); env[g] = pad(bt); Emid = [None] * g
    for c in reversed(range(g)):
        p = g * r + c; full = _abs(env[c + 1], T[:, p, None], c, g, Dv, Dh, True); mu = full.sum(-1, keepdim=True).detach()
        env[c] = full / mu; Emid[c] = _abs(env[c + 1], O[:, p], c, g, Dv, Dh, True) / mu
    P, Wst, out = pad(tp), None, []
    for c in range(g):
        p = g * r + c
        if c > 0:
            zc = (P * env[c]).sum(-1)                                                        # [B, 1]
            out.append((torch.einsum('bxf,byf->bxy', Wst, Emid[c]) / zc[:, :, None]).reshape(B, c, n, n))
        new = _abs(P, O[:, p], c, g, Dv, Dh, False)
        Wst = new if Wst is None else torch.cat([_abs(Wst, T[:, p, None], c, g, Dv, Dh, False), new], 1)
        P = _abs(P, T[:, p, None], c, g, Dv, Dh, False); nu = P.sum(-1, keepdim=True).detach(); P = P / nu; Wst = Wst / nu
    return torch.cat(out, 1)

def two_point(T, O, g, chi=1, ckpt=None):
    """T [B,P,l,r,u,dn], O [B,P,n,l,r,u,dn], folded; l, r = composite (h, chi) of dim Dh = D chi.
    -> Kh [B, NP, n, n] (K[p1,a,p2,b] = Z(O^a at p1, O^b at p2) / Z, pairs in pair_order), K1 [B, P, n] (one-point), logZ [B]"""
    B, P, Dh, Dv, n = T.shape[0], T.shape[1], T.shape[2], T.shape[4], O.shape[2]; gl = g // 2; gr = g - gl; NB = chi * Dv ** g
    ckpt = (os.environ.get('CKPT_ROWS', '1') == '1') if ckpt is None else ckpt
    Te = lambda p: T[:, p, None].expand(B, n, *T.shape[2:])
    parts = []
    for r in range(g):
        cl, cr = [g * r + c for c in range(gl)], [g * r + c for c in range(gl, g)]
        ML = half([T[:, p] for p in cl], Dv)[:, :chi]                                          # [B, chi, Dh, UL, DL]
        MR = half([T[:, p] for p in cr], Dv)[:, :, :chi]                                       # [B, Dh, chi, UR, DR]
        MLi = torch.stack([half([O[:, p] if j == c else Te(p) for j, p in enumerate(cl)], Dv) for c in range(gl)], 1)[:, :, :, :chi]
        MRi = torch.stack([half([O[:, p] if j == c else Te(p) for j, p in enumerate(cr)], Dv) for c in range(gr)], 1)[:, :, :, :, :chi]
        Trow = torch.einsum('bxhLd,bhyRe->bxLRyde', ML, MR).reshape(B, NB, NB)
        parts.append((ML, MR, MLi, MRi, Trow))
    e0 = T.new_zeros(B, NB); e0[:, 0] = 1.
    top, bot, s = [e0] + [None] * g, [None] * g + [e0], [None] * g
    for r in range(g):
        t = torch.einsum('bU,bUV->bV', top[r], parts[r][4]); s[r] = t.sum(-1, keepdim=True).detach(); top[r + 1] = t / s[r]
    for r in reversed(range(g)):
        v = torch.einsum('bUV,bV->bU', parts[r][4], bot[r + 1]); bot[r] = v / v.sum(-1, keepdim=True).detach()
    logZ = sum(x[:, 0].log() for x in s) + (top[g] * bot[g]).sum(-1).log()
    W0s, Erows, K1 = [], [], []
    for r in range(g):
        ML, MR, MLi, MRi, _ = parts[r]; tp, bt = top[r].reshape(B, chi, Dv ** gl, Dv ** gr), bot[r + 1].reshape(B, chi, Dv ** gl, Dv ** gr)
        WL = torch.einsum('bcaxhLd,bxLhye->bcayde', MLi, torch.einsum('bxLR,bhyRe->bxLhye', tp, MR))
        WR = torch.einsum('bcahyRe,bRhd->bcayde', MRi, torch.einsum('bxLR,bxhLd->bRhd', tp, ML))
        W0 = torch.cat([WL, WR], 1).reshape(B, g * n, NB) / s[r][:, :, None]
        EL = torch.einsum('bcaxhLd,bhRd->bcaxLR', MLi, torch.einsum('bhyRe,byde->bhRd', MR, bt))
        ER = torch.einsum('bcahyRe,bxhLye->bcaxLR', MRi, torch.einsum('bxhLd,byde->bxhLye', ML, bt))
        W0s.append(W0); Erows.append(torch.cat([EL, ER], 1).reshape(B, g * n, NB))
        K1.append((torch.einsum('bxV,bV->bx', W0, bot[r + 1]) / (top[r + 1] * bot[r + 1]).sum(-1, keepdim=True)).reshape(B, g, n))
    blocks, Sst = [], None
    for r in range(g):
        if r > 0:
            zr = (top[r + 1] * bot[r + 1]).sum(-1) * s[r][:, 0]                                # = top[r] Trow[r] bot[r+1]
            num = torch.einsum('bxU,byU->bxy', Sst, Erows[r])                                  # [B, n g r, n g]
            blocks.append((num / zr[:, None, None]).reshape(B, g * r, n, g, n).transpose(2, 3).reshape(B, g * r * g, n, n))
        args = (T, O, r, top[r], bot[r + 1], g, chi)
        blocks.append(checkpoint(same_row, *args, use_reentrant=False) if ckpt and torch.is_grad_enabled() else same_row(*args))
        Sst = W0s[r] if Sst is None else torch.cat([torch.einsum('bxU,bUV->bxV', Sst, parts[r][4]) / s[r][:, :, None], W0s[r]], 1)
    return torch.cat(blocks, 1), torch.cat(K1, 1), logZ

def product_K(K1, g):
    """product projection: K1 (x) K1 on every pair (the D = 1 network whose sites are the one-point marginals)"""
    pi, pj = pair_order(g); return K1[:, pi.to(K1.device), :, None] * K1[:, pj.to(K1.device), None, :]

def dense_K(Kh, g):
    """[B, NP, n, n] -> [B, P, P, n, n]: Kd[m, m', a, b] = K(O^a at m, O^b at m'), zero diagonal"""
    B, NP, n = Kh.shape[0], Kh.shape[1], Kh.shape[2]; P = g * g; pi, pj = [x.to(Kh.device) for x in pair_order(g)]
    Kd = Kh.new_zeros(B, P, P, n, n); Kd[:, pi, pj] = Kh; Kd[:, pj, pi] = Kh.transpose(-1, -2); return Kd

def insertion_mi(Kb):
    """MI (nats, float64) of the normalised n x n blocks [..., n, n]"""
    P = Kb.double(); P = P / P.sum((-1, -2), keepdim=True); Pa, Pb = P.sum(-1, keepdim=True), P.sum(-2, keepdim=True)
    return (P * (P.clamp_min(1e-300).log() - Pa.clamp_min(1e-300).log() - Pb.clamp_min(1e-300).log())).sum((-1, -2))

# ------------------------------------------------------------------ generating-function raster contraction (tests, exact two-fact readout)
def gf_raster(T, O, g, facts):
    """sum over DISTINCT sites of all insertions of nf = len(facts) facts (1 or 2), divided by Z.  facts: list of dicts with
    al, be [B, d], R [B, d, d], ws, wo [B, P] (subject / object weights).  Channels per fact: 0 = none, 1..d = subject placed (out-leg o open),
    d+1..2d = object placed (out-leg open), 2d+1 = both placed and closed by R.  Returns [B] = coefficient of all eps / Z."""
    B, P, Dh, Dv = T.shape[0], T.shape[1], T.shape[2], T.shape[4]; d = facts[0]['al'].shape[1]; C = 2 * d + 2; nf = len(facts); Fd = Dv ** g * Dh
    Od = O.reshape(B, P, d, d, *O.shape[3:])                                                     # [B,P,i,o,l,r,u,dn]
    trans = []
    for f in facts:
        X = torch.einsum('bi,bpio...->bpo...', f['al'], Od); Y = torch.einsum('bi,bpio...->bpo...', f['be'], Od)
        XR = torch.einsum('bpo...,bok->bpk...', X, f['R']); YR = torch.einsum('bpk...,bok->bpo...', Y, f['R'])
        I = T.new_zeros(B, P, C, C, *T.shape[2:])
        I[:, :, 0, 1:d + 1] = f['ws'][:, :, None, None, None, None, None] * X                  # none -> subject (open o)
        I[:, :, 0, d + 1:2 * d + 1] = f['wo'][:, :, None, None, None, None, None] * Y          # none -> object (open o')
        I[:, :, 1:d + 1, 2 * d + 1] = f['wo'][:, :, None, None, None, None, None] * YR         # subject open o -> closed: sum_o' R[o,o'] Y[o']
        I[:, :, d + 1:2 * d + 1, 2 * d + 1] = f['ws'][:, :, None, None, None, None, None] * XR # object open o' -> closed: sum_o X[o] R[o,o']
        trans.append(I)
    st = T.new_zeros(B, *([C] * nf), Fd); st[(slice(None),) + (0,) * nf + (0,)] = 1.; logs = T.new_zeros(B)
    for p in range(P):
        c = p % g; x = st.reshape(B, C ** nf, Dv ** c, Dv, Dv ** (g - 1 - c), Dh)
        new = torch.einsum('bspuql,blrud->bspdqr', x, T[:, p]).reshape(st.shape)
        if nf == 1:
            new = new + torch.einsum('bjpuql,bjJlrud->bJpdqr', x, trans[0][:, p]).reshape(st.shape)
        else:
            x2 = x.reshape(B, C, C, *x.shape[2:])
            new = new + torch.einsum('bjkpuql,bjJlrud->bJkpdqr', x2, trans[0][:, p]).reshape(st.shape)
            new = new + torch.einsum('bjkpuql,bkKlrud->bjKpdqr', x2, trans[1][:, p]).reshape(st.shape)
        z = new[(slice(None),) + (0,) * nf].sum(-1).detach().clamp_min(1e-300); logs = logs + z.log(); st = new / z.view(B, *([1] * (nf + 1)))
    return st[(slice(None),) + (C - 1,) * nf + (0,)] / st[(slice(None),) + (0,) * nf + (0,)]

def _gf_row(st, Tr, t0, t1, g):
    """wf8b: gf_raster's site loop over one lattice row (Tr [B, g, ...], t0 / t1 the facts' transfer tensors of the row's sites; t1 None for one fact)"""
    B, Dh, Dv, nf = st.shape[0], Tr.shape[2], Tr.shape[4], st.dim() - 2; C = t0.shape[2]
    for c in range(g):
        x = st.reshape(B, C ** nf, Dv ** c, Dv, Dv ** (g - 1 - c), Dh)
        new = torch.einsum('bspuql,blrud->bspdqr', x, Tr[:, c]).reshape(st.shape)
        if nf == 1:
            new = new + torch.einsum('bjpuql,bjJlrud->bJpdqr', x, t0[:, c]).reshape(st.shape)
        else:
            x2 = x.reshape(B, C, C, *x.shape[2:])
            new = new + torch.einsum('bjkpuql,bjJlrud->bJkpdqr', x2, t0[:, c]).reshape(st.shape)
            new = new + torch.einsum('bjkpuql,bkKlrud->bjKpdqr', x2, t1[:, c]).reshape(st.shape)
        z = new[(slice(None),) + (0,) * nf].sum(-1).detach().clamp_min(1e-300); st = new / z.view(B, *([1] * (nf + 1)))
    return st

def gf_raster2(T, O, g, facts, ckpt=None):
    """wf8b: gf_raster with the same per-site operations in the same order (equal forward), organised by rows, each row under activation checkpointing
    when gradients are on (memory: only the g row-boundary states are kept for backward).  ckpt None = on iff grad is enabled."""
    B, P, Dh, Dv = T.shape[0], T.shape[1], T.shape[2], T.shape[4]; d = facts[0]['al'].shape[1]; C = 2 * d + 2; nf = len(facts); Fd = Dv ** g * Dh
    Od = O.reshape(B, P, d, d, *O.shape[3:]); trans = []
    for f in facts:                                                                             # transfer tensors exactly as gf_raster
        X = torch.einsum('bi,bpio...->bpo...', f['al'], Od); Y = torch.einsum('bi,bpio...->bpo...', f['be'], Od)
        XR = torch.einsum('bpo...,bok->bpk...', X, f['R']); YR = torch.einsum('bpk...,bok->bpo...', Y, f['R'])
        I = T.new_zeros(B, P, C, C, *T.shape[2:])
        I[:, :, 0, 1:d + 1] = f['ws'][:, :, None, None, None, None, None] * X
        I[:, :, 0, d + 1:2 * d + 1] = f['wo'][:, :, None, None, None, None, None] * Y
        I[:, :, 1:d + 1, 2 * d + 1] = f['wo'][:, :, None, None, None, None, None] * YR
        I[:, :, d + 1:2 * d + 1, 2 * d + 1] = f['ws'][:, :, None, None, None, None, None] * XR
        trans.append(I)
    st = T.new_zeros(B, *([C] * nf), Fd); st[(slice(None),) + (0,) * nf + (0,)] = 1.
    ck = torch.is_grad_enabled() if ckpt is None else (ckpt and torch.is_grad_enabled())
    for r in range(g):
        sl = slice(g * r, g * (r + 1)); args = (st, T[:, sl], trans[0][:, sl], trans[1][:, sl] if nf == 2 else None, g)
        st = checkpoint(_gf_row, *args, use_reentrant=False) if ck else _gf_row(*args)
    return st[(slice(None),) + (C - 1,) * nf + (0,)] / st[(slice(None),) + (0,) * nf + (0,)]

def pair_logits(M, T, O, h, g, qa, qc, mX, mY, ckpt=None):
    """wf8b same-object term: log L of two facts (qa, qc [E, 6] rows of tr) grafted into one network (4 insertions on distinct sites, L_exact's weights:
    subject exp(f1 - base/2), object exp(f2)), with the two SUBJECT weights restricted (masked to 0, not renormalised) to the assigned instances' cells.
    T, O [E, P, ...] folded sites (field on O), h [E, P, 256], g [E, P]; mX, mY [E, P] bool.  -> [E, 3] = assignments (X, X) true, (X, Y), (Y, X)."""
    E = qa.shape[0]; q = torch.cat([qa, qc]); q1, q2, al, be, R, _ = M.text(q[:, :2], q[:, 2:]); hh, gg = torch.cat([h, h]), torch.cat([g, g])
    f1, f2 = torch.einsum('bmd,bd->bm', hh, q1) + gg, torch.einsum('bmd,bd->bm', hh, q2) + gg
    base = torch.einsum('bmd,bd->bm', hh, M.E(q[:, 0])) + gg; ws, wo = f1 - base / 2, f2
    facts, const = [], 0.
    for k, mk in ((0, torch.cat([mX, mX, mY])), (1, torch.cat([mX, mY, mX]))):
        sl = slice(k * E, (k + 1) * E); w_s = ws[sl].repeat(3, 1).masked_fill(~mk, -float('inf')); w_o = wo[sl].repeat(3, 1)
        ms, mo = w_s.detach().amax(-1, keepdim=True), w_o.detach().amax(-1, keepdim=True); const = const + ms[:, 0] + mo[:, 0]
        facts.append(dict(al=al[sl].repeat(3, 1), be=be[sl].repeat(3, 1), R=R[sl].repeat(3, 1, 1), ws=(w_s - ms).exp(), wo=(w_o - mo).exp()))
    rep = lambda x: x.repeat(3, *([1] * (x.dim() - 1)))
    L = gf_raster2(rep(T), rep(O), M.gs, facts, ckpt).clamp_min(1e-30).log() + const
    return L.view(3, E).T

# ------------------------------------------------------------------ generators and the model
def init_generators(KG, d, D, eps=.05, noise=.1, gen=None):
    """k < KG/2: copy (bond label l = r = u = dn read by the physical diagonal, one map i mod D for all copy generators: distinct maps cancel
    under mixing, measured); k >= KG/2: cut (all bond values equal).  log space, + N(0, noise^2)."""
    i, o, l, r, u, dn = torch.meshgrid(*[torch.arange(x) for x in (d, d, D, D, D, D)], indexing='ij')
    dt = torch.get_default_dtype(); cp = ((l == r) & (r == u) & (u == dn) & (i == o) & (i % D == l)).to(dt); ct = (i == o).to(dt)
    G = torch.stack([torch.log((cp if k < KG // 2 else ct) + eps) for k in range(KG)])
    return G + noise * torch.randn(G.shape, generator=gen)

CLAMP = 6.
def unclamp(G0):
    """raw Omega whose soft clamp CLAMP tanh(Omega / CLAMP) equals the intended log-space generators G0 (v3 fix: v2 clamped the init,
    log .05 -> log .063, which halved the init MI)"""
    return CLAMP * torch.atanh((G0 / CLAMP).clamp(-1 + 1e-6, 1 - 1e-6))

def parse_arm(arm):
    if arm.startswith('JC'): r = arm[2:]; return dict(kind='J', jarm='C' if 'C' in r else 'J', tree='t' in r, nodiag='n' in r)
    fam, D, r = arm[0], int(arm[1]), arm[2:]; assert fam in 'PT' and D in (1, 2), arm
    if r in ('N2', 'NR'):                                                                      # wf6: M4b arms, exact names T2N2 / T2NR only
        assert fam == 'T' and D == 2, f'{arm}: the N2 / NR negatives exist only as T2N2 / T2NR'
        return dict(kind='L', fam=fam, D=D, grp=False, filt=False, chi=1, neg=r, cnorm=False, perm=False, geo=False)
    assert not any(x in r for x in ('N2', 'NR', 'N1')), f'{arm}: N2 / NR exist only as the exact arms T2N2 / T2NR (no combinations); the N1 arm is spelled T2N'
    if r == 'DO':                                                                              # wf8b: T2DO = T2D + same-object pair term, exact name only
        assert fam == 'T' and D == 2, f'{arm}: the same-object pair term exists only as T2DO'
        o = parse_arm(f'{fam}{D}D'); o['pairs'] = True; return o
    assert 'O' not in r, f'{arm}: the same-object pair term exists only as the exact arm T2DO (no combinations)'
    ps = 'PS' in r; r = r.replace('PS', '')                                                   # wf5: predicate-swap negative (M4a control), not "P"+"S" (perm)
    fld = 'D' in r; r = r.replace('D', '')                                                    # wf8: decoupled per-cell readout field
    assert not (fld and 'S' in r), f'{arm}: field + permuted lattice is not an arm; the plan\'s same-object arm "T2DS" is spelled T2DO'
    assert set(r) <= set('GFNXcSg1'), f'{arm}: unknown suffix {r!r}'
    o = dict(kind='L', fam=fam, D=D, grp='G' in r, filt='F' in r, chi=1 if 'F1' in r or 'F' not in r else 2, neg='PS' if ps else 'N' if 'N' in r else 'X' if 'X' in r else '',
             cnorm='c' in r, perm='S' in r, geo='g' in r)
    assert sum(map(bool, (ps, 'N' in r, 'X' in r))) <= 1, arm
    assert not (o['geo'] and D != 1) and not (o['neg'] and D != 2) and not (o['cnorm'] and D != 2), arm
    if fld:                                                                                    # key only on field arms: old arms' dicts stay identical
        assert not o['filt'], f'{arm}: the field is not defined for the filter arms (F)'; o['field'] = True
    return o

class PEPO(nn.Module):
    def __init__(s, nn_, nt, arm, g=8, d=4, KG=64, mix=None, eps=.05, bias=3., gen_seed=0):
        super().__init__(); o = parse_arm(arm); assert o['kind'] == 'L'; s.arm, s.o, s.gs, s.d, s.D, s.KG = arm, o, g, d, o['D'], KG
        s.mix = mix or os.environ.get('MIX', 'G'); s.chi, s.filt = o['chi'], o['filt']; s.prodK = False; s.force_C1 = False
        s.h, s.g = mlp(260, 512, 256), nn.Linear(260, 1); s.E = nn.Embedding(nn_, 256); nn.init.normal_(s.E.weight, std=.1)   # Joint C names
        s.Pc = nn.Embedding(nt, 128); nn.init.normal_(s.Pc.weight, std=.1)
        if o['fam'] == 'P':                                                                    # secondary: Joint's fact MLP
            s.Ec = nn.Embedding(nn_, 128); nn.init.normal_(s.Ec.weight, std=.1); s.q = mlp(384, 512, 512); nn.init.zeros_(s.q[-1].weight); nn.init.zeros_(s.q[-1].bias)
            s.rho = mlp(384, 256, 2 * d + d * d); nn.init.zeros_(s.rho[-1].weight); nn.init.zeros_(s.rho[-1].bias)
        else:                                                                                  # primary: yanked tree (noun leaves, predicate box)
            s.Wa, s.Wb = nn.Embedding(nn_, d), nn.Embedding(nn_, d); nn.init.zeros_(s.Wa.weight); nn.init.zeros_(s.Wb.weight)
            s.Wr = nn.Linear(128, d * d); nn.init.zeros_(s.Wr.weight); nn.init.zeros_(s.Wr.bias)
        s.phi = mlp(260, 256, KG)
        with torch.no_grad(): s.phi[-1].bias.zero_(); s.phi[-1].bias[:KG // 2] = bias
        s.Om = nn.Parameter(unclamp(init_generators(KG, d, s.D, eps, .1, torch.Generator().manual_seed(gen_seed))))
        if o['grp']: s.theta, s.logtau = nn.Parameter(torch.zeros(())), nn.Parameter(torch.tensor(math.log(.02)))
        if s.filt: s.vin_raw = nn.Parameter(torch.zeros(d)); s.Fo_raw = nn.Parameter(torch.zeros(g * g, s.chi, s.chi, d))
        if o['geo']: s.pg = mlp(12, 128, 64); s.rg = mlp(384 if o['fam'] == 'P' else 128, 256, 64); nn.init.zeros_(s.rg[-1].weight); nn.init.zeros_(s.rg[-1].bias)
        if o['perm']: s.register_buffer('perm', torch.randperm(g * g, generator=torch.Generator().manual_seed(12345)))
        if o.get('field'):                                                                     # wf8: LAST, so every other module draws the same init as the arm without D
            s.psi = mlp(260, 128, d * d); nn.init.zeros_(s.psi[-1].weight); nn.init.zeros_(s.psi[-1].bias)
    # ---- image side
    def prep_z(s, z): return z[:, s.perm] if s.o['perm'] else z
    def site_A(s, z):
        w = s.phi(z).softmax(-1); Om = CLAMP * torch.tanh(s.Om / CLAMP); d, D = s.d, s.D   # soft clamp (v1: hard clamp froze entries); init is pre-image (unclamp)
        if s.mix == 'G': A = torch.exp(w @ Om.flatten(1))                                       # geometric mixing (chosen, spec v2 sec. 3)
        elif s.mix == 'Wu': W = Om.exp(); A = w @ (W / W.sum(tuple(range(1, W.dim())), keepdim=True)).flatten(1)
        else: A = w @ Om.exp().flatten(1)
        A = A.view(*z.shape[:2], d, d, D, D, D, D)
        return A / A.sum((2, 3, 4, 5, 6, 7), keepdim=True).detach(), w
    def sites(s, z):
        """-> folded T [B,P,Dh,Dh,D,D], O [B,P,d*d,Dh,Dh,D,D]"""
        A, w = s.site_A(z); B, P = A.shape[:2]; d, D, chi = s.d, s.D, s.chi
        if not s.filt: T = A.diagonal(dim1=2, dim2=3).sum(-1); O = A.flatten(2, 3)
        else:
            vin = d * s.vin_raw.softmax(-1); Fo = s.Fo_raw.exp()                                # v1 bug fixed: positive, Z_F > 0
            T = torch.einsum('i,bpiohkud,pxyo->bphxkyud', vin, A, Fo).reshape(B, P, D * chi, D * chi, D, D)
            O = torch.einsum('bpahkud,xy->bpahxkyud', A.flatten(2, 3), torch.eye(chi, device=A.device, dtype=A.dtype)).reshape(B, P, d * d, D * chi, D * chi, D, D)
        T, O = fold(T, O, s.gs, chi); return T, O, A, w
    def field(s, z):
        """wf8: per-cell readout weights w [B, P, d*d] = d^2 softmax(psi(z)) (mean 1 over the physical values; exactly 1 at init).  A scalar per cell
        is left out on purpose: the pointer term g(z) already carries it."""
        return (s.d * s.d) * s.psi(z).softmax(-1)
    def sites_w(s, z):
        """folded T, O with the readout field on the insertions (O^a at p -> w_p(a) O^a, T unchanged); = sites(z)[:2] for arms without the field"""
        T, O = s.sites(z)[:2]
        if s.o.get('field'): O = O * s.field(z)[:, :, :, None, None, None, None]
        return T, O
    def k1(s, z):
        """D = 1, arm T: one-point marginals k(p, (i,o)) = A_p[i,o] / tr A_p  [B,P,d,d]"""
        A, _ = s.site_A(z); A = A.reshape(*A.shape[:4]); return A / A.diagonal(dim1=2, dim2=3).sum(-1)[..., None, None]
    def lattice(s, z):
        """photo state: K blocks (or the D=1 closed form), z already prepared"""
        if s.D == 1 and not s.filt:
            k = s.k1(z)
            if not s.o.get('field'): return dict(k=k, K1=k.flatten(2))
            wf = s.field(z); k = k * wf.view_as(k); return dict(k=k, K1=k.flatten(2), wf=wf)   # wf8, D = 1: T1 with x(p) = (w_p * k_p)
        T, O, A, w = s.sites(z); Kh, K1, logZ = two_point(T, O, s.gs, s.chi)
        if s.prodK: Kh = product_K(K1, s.gs)
        if not s.o.get('field'): return dict(Kh=Kh, K1=K1, logZ=logZ, A=A, w=w)
        # wf8: the field enters only the insertions, so by multilinearity K(m,a;n,b) -> w_m(a) w_n(b) K(m,a;n,b) and K1(m,a) -> w_m(a) K1(m,a) exactly
        # (= two_point(*sites_w(z)), checked against brute force in test_wf8).  Kh_bond / K1_bond: the bond network alone (MI diagnostics, smoke pass rule).
        wf = s.field(z); pi, pj = [x.to(wf.device) for x in pair_order(s.gs)]
        Kw = Kh * wf.index_select(1, pi)[:, :, :, None] * wf.index_select(1, pj)[:, :, None, :]
        out = dict(Kh=Kw, K1=K1 * wf, Kh_bond=Kh, K1_bond=K1, logZ=logZ, A=A, w=w, wf=wf)
        if s.o.get('pairs'): out.update(T=T, Ow=O * wf[:, :, :, None, None, None, None])   # wf8b: the same folded sites for the pair term (= sites_w(z), no 2nd dropout draw)
        return out
    # ---- text side
    def text(s, n, p):
        """n [Q,2], p [Q,4] -> pointer vectors q1, q2 [Q,256]; alpha, beta [Q,d]; R [Q,d,d]; r1 (geometry) or None"""
        d = s.d; m = (p > 0).float()[..., None]; pr = (s.Pc(p.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1)
        if s.o['fam'] == 'T':
            al, be = d * s.Wa(n[:, 0]).softmax(-1), d * s.Wb(n[:, 1]).softmax(-1); R = (d * d * s.Wr(pr).softmax(-1)).view(-1, d, d)
            q1, q2, gi = s.E(n[:, 0]), s.E(n[:, 1]), pr
        else:
            t = torch.cat([s.Ec(n[:, 0]), pr, s.Ec(n[:, 1])], -1); e1, e2 = s.q(t).chunk(2, -1); y = s.rho(t)
            al, be, R = d * y[:, :d].softmax(-1), d * y[:, d:2 * d].softmax(-1), (d * d * y[:, 2 * d:].softmax(-1)).view(-1, d, d)
            q1, q2, gi = s.E(n[:, 0]) + e1, s.E(n[:, 1]) + e2, t
        return q1, q2, al, be, R, (s.rg(gi) if s.o['geo'] else None)
    def unary(s, z, q1, q2):
        h, g = s.h(z), s.g(z)[..., 0]; return [torch.einsum('bmd,qd->qbm', h, q) + g[None] for q in (q1, q2)], h, g
    def geo_G(s, r1, device):
        """Joint geometry term (log space) on the fixed cells [Q, P, P]; the diagonal is masked by the callers (v3: no exp, v2 overflowed at G > 88)"""
        b = cell_boxes(s.gs).to(device=device, dtype=r1.dtype); return torch.einsum('mnk,qk->qmn', s.pg(pair_geom(b[None]))[0], r1)
    # ---- score
    def score(s, z, n, p, aux=False):
        """S [Q, B] = log 1/(P(P-1)) sum_{p1 != p2} e^{f1(p1) + f2(p2)} C(p1, p2), C = u . K (subject at p1, object at p2).
        Off-diagonal sums are formed without cancellation: log-space pair weights shifted by the off-diagonal maximum (D = 2),
        exclusive log-cumsum (D = 1 closed form, C = 1)."""
        z = s.prep_z(z); q1, q2, al, be, R, r1 = s.text(n, p); (f1, f2), h, g = s.unary(z, q1, q2); P = s.gs ** 2; cb = None
        lat = None if s.force_C1 else s.lattice(z)
        if s.force_C1: lt = torch.logsumexp(f1 + excl_lse(f2, -1), -1)                              # P0: C = 1, diagonal excluded
        elif 'k' in lat: lt = score_D1(lat['k'], f1, f2, al, be, R, s.geo_G(r1, z.device) if s.o['geo'] else None)
        else:
            tot, sh, cb = pair_sum(lat['Kh'], f1, f2, make_u(al, be, R), s.gs, s.o['cnorm'] or aux)
            if s.o['cnorm']: tot = tot / cb
            lt = tot.clamp_min(1e-30).log() + sh
        S = lt - math.log(P * (P - 1))
        if not aux: return S
        return S, dict(lat=lat, h=h, g=g, f1=f1, f2=f2, al=al, be=be, R=R, cbar=cb, clamp=(tot < 1e-30).float().mean() if cb is not None else torch.zeros(()))
    def own_score(s, ax, n, p, omask=None):
        """score of one alternative fact per photo on its OWN photo (negatives N1 / X): n [B,2], p [B,4] -> [B].
        omask [B,P] bool (wf6, N2): the object's attachment is restricted to the True sites; the others are masked (weight 0), NOT renormalised,
        so the score keeps the positive's normaliser log P(P-1) (theory P3, assumption A-N: kappa = 1).  None = the unchanged path."""
        q1, q2, al, be, R, _ = s.text(n, p); h, g = ax['h'], ax['g']; P = s.gs ** 2
        f1, f2 = torch.einsum('bmd,bd->bm', h, q1) + g, torch.einsum('bmd,bd->bm', h, q2) + g
        if omask is not None: assert omask.shape == f2.shape and bool(omask.any(-1).all()), 'N2: empty object mask'; f2 = f2.masked_fill(~omask, -1e4)   # exp(-1e4 - M) = 0 exactly
        u = make_u(al, be, R); Kf = ax['lat']['Kh'].flatten(2); pi, pj = [x.to(Kf.device) for x in pair_order(s.gs)]; M = offdiag_max(f1, f2)
        Hs, Ho = (Kf * u.flatten(1)[:, None]).sum(-1), (Kf * u.transpose(1, 2).flatten(1)[:, None]).sum(-1)
        sel = lambda f, ix: f.index_select(1, ix) if GATHER == 'select' else f[:, ix]          # GATHER=index: v3a advanced indexing (bit-deterministic)
        tot = ((sel(f1, pi) + sel(f2, pj) - M[:, None]).exp() * Hs).sum(-1) + ((sel(f1, pj) + sel(f2, pi) - M[:, None]).exp() * Ho).sum(-1)
        if s.o['cnorm']: tot = tot / ((Hs.sum(-1) + Ho.sum(-1)) / (P * (P - 1)))
        return tot.clamp_min(1e-30).log() + M - math.log(P * (P - 1))
    def grouping_loss(s, Kh, y, w):
        """BCE of (MI - theta) / tau against soft same-segment targets on neighbour pairs (edges.pt order)"""
        _, pos = edges(s.gs); mi = insertion_mi(Kh[:, pos.to(Kh.device)]).float(); logit = (mi - s.theta) / s.logtau.exp()   # callers pass the bond K
        return (w * F.binary_cross_entropy_with_logits(logit, y, reduction='none')).sum() / w.sum().clamp_min(1)

def make_u(al, be, R):
    """u[q, (i1,o1), (i2,o2)] = alpha_i1 beta_i2 R_o1o2  [Q, d*d, d*d]"""
    Q, d = al.shape; return torch.einsum('qi,qj,qop->qiojp', al, be, R).reshape(Q, d * d, d * d)

def offdiag_max(f1, f2):
    """max_{m != n} f1(m) + f2(n) over the last dim (detached), from the top two of each"""
    v1, i1 = f1.detach().topk(2, -1); v2, i2 = f2.detach().topk(2, -1)
    return torch.where(i1[..., 0] == i2[..., 0], torch.maximum(v1[..., 0] + v2[..., 1], v1[..., 1] + v2[..., 0]), v1[..., 0] + v2[..., 0])

def excl_lse(a, dim=-1):
    """log sum_{n != m} exp(a_n) for every m along dim, without cancellation (exclusive prefix and suffix logcumsumexp)"""
    P = a.shape[dim]; ninf = torch.full_like(a.narrow(dim, 0, 1), -float('inf'))
    pre = torch.cat([ninf, a.logcumsumexp(dim).narrow(dim, 0, P - 1)], dim)
    suf = torch.cat([a.flip(dim).logcumsumexp(dim).narrow(dim, 0, P - 1).flip(dim), ninf], dim)
    return torch.logaddexp(pre, suf)

def pair_sum(Kh, f1, f2, u, g, want_cbar=False, qchunk=None):
    """sum_{p1 != p2} e^{f1(p1) + f2(p2) - M} u.K(p1,p2) over ordered pairs, M = off-diagonal max of f1 + f2 (so the largest pair weight is 1),
    without a dense [B,P,P,Q] kernel.  Kh [B,NP,n,n], f [Q,B,P] (log weights), u [Q,n,n].
    -> tot [Q,B], M [Q,B], Cbar [Q,B] (mean over ordered pairs of C: the attachment-free channel) or None"""
    qc = qchunk or int(os.environ.get('QCHUNK', 64)); B, NP = Kh.shape[:2]; Kf = Kh.reshape(B, NP, -1); pi, pj = [x.to(Kh.device) for x in pair_order(g)]
    M = offdiag_max(f1, f2); tot, cb = [], []
    for q0 in range(0, u.shape[0], qc):
        uu = u[q0:q0 + qc]; Hs = (Kf @ uu.flatten(1).T).permute(2, 0, 1); Ho = (Kf @ uu.transpose(1, 2).flatten(1).T).permute(2, 0, 1)   # [q,B,NP]
        a, b, m = f1[q0:q0 + qc], f2[q0:q0 + qc], M[q0:q0 + qc, :, None]
        if GATHER == 'select': a_i, a_j, b_i, b_j = a.index_select(-1, pi), a.index_select(-1, pj), b.index_select(-1, pi), b.index_select(-1, pj)   # index_select: atomic backward (v3: IndexBackward was 13% of a T2 step)
        else: a_i, a_j, b_i, b_j = a[..., pi], a[..., pj], b[..., pi], b[..., pj]                 # GATHER=index: v3a (bit-deterministic, +11% time)
        tot.append(((a_i + b_j - m).exp() * Hs).sum(-1) + ((a_j + b_i - m).exp() * Ho).sum(-1))
        if want_cbar: cb.append((Hs.sum(-1) + Ho.sum(-1)) / (2 * NP))
    return torch.cat(tot), M, (torch.cat(cb) if want_cbar else None)

def score_D1(k, f1, f2, al, be, R, Gg=None, qchunk=None):
    """closed form at D = 1 (arm T), log of sum_{p1 != p2} e^{f1 + f2} C, C(p1,p2) = x(p1)^T R y(p2) [* exp(geometry)].  k [B,P,d,d], f [Q,B,P].
    Geometry arms (Gg [Q,P,P], log space): logsumexp over ordered pairs of f1 + f2 + log C + G with the diagonal masked, as Joint
    (v3; v2 shifted f only and left exp(G) unshifted: 22-888 nats wrong at large G, inf in fp32 at G > 88).  Chunked over facts (QCHUNK)."""
    x = torch.einsum('qi,bmio->qbmo', al, k); y = torch.einsum('qi,bmio->qbmo', be, k); xr = torch.einsum('qbmo,qop->qbmp', x, R)
    if Gg is not None:
        qc = qchunk or int(os.environ.get('QCHUNK', 64)); P = k.shape[1]; eye = torch.eye(P, dtype=torch.bool, device=k.device); out = []
        for q0 in range(0, f1.shape[0], qc):
            sl = slice(q0, q0 + qc); lC = torch.einsum('qbmo,qbno->qbmn', xr[sl], y[sl]).log()     # C > 0 (k, R > 0)
            S = (f1[sl, :, :, None] + f2[sl, :, None, :] + lC + Gg[sl, None]).masked_fill(eye, -float('inf'))
            out.append(torch.logsumexp(S.flatten(2), -1))
        return torch.cat(out)
    LY = excl_lse(f2[..., None] + y.log(), 2)                                                   # log sum_{n != m} e^{f2(n)} y_o(n)
    return torch.logsumexp((f1[..., None] + xr.log() + LY).flatten(2), -1)

# ------------------------------------------------------------------ Joint on cells (controls JC, JCn, JCC, JCCn, JCt, JCtn)
class JCells(nn.Module):
    def __init__(s, nn_, nt, arm, g=8):
        super().__init__(); o = parse_arm(arm); s.o, s.arm, s.gs = o, arm, g
        if 'Joint' not in globals(): take('joint.py', 'Joint')
        s.M = Joint(nn_, nt, o['jarm']); s.register_buffer('geo', pair_geom(cell_boxes(g)[None])[0])
    def score(s, z, n, p, aux=False):
        M, o, P = s.M, s.o, s.gs ** 2; h, g = M.h(z), M.g(z)[..., 0]; m = (p > 0).float()[..., None]; pr = (M.Pc(p.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1)
        if o['tree']: t = torch.cat([torch.zeros_like(pr), pr, torch.zeros_like(pr)], -1); q1, q2 = M.E(n[:, 0]), M.E(n[:, 1])   # pointers noun-only, pair term from the predicate
        else: t = torch.cat([M.Ec(n[:, 0]), pr, M.Ec(n[:, 1])], -1); e1, e2 = M.q(t).chunk(2, -1); q1, q2 = M.E(n[:, 0]) + e1, M.E(n[:, 1]) + e2
        f1, f2 = [torch.einsum('bmd,qd->qbm', h, q) + g[None] for q in (q1, q2)]
        if o['jarm'] == 'J':
            r1, r2 = M.r(t).chunk(2, -1); S = torch.einsum('mnk,qk->qmn', M.pg(s.geo), r1)[:, None] + torch.einsum('bmk,qk,bnk->qbmn', M.a(z), r2, M.b(z))
            S = S + f1[..., None] + f2[:, :, None]
            if o['nodiag']: S = S.masked_fill(torch.eye(P, dtype=torch.bool, device=z.device), -1e4)
            out = torch.logsumexp(S.flatten(2), -1)
        elif o['nodiag']:
            out = torch.logsumexp(f1 + excl_lse(f2, -1), -1)
        else: out = torch.logsumexp(f1, -1) + torch.logsumexp(f2, -1)
        out = out - (math.log(P * (P - 1)) if o['nodiag'] else 2 * math.log(P))
        return (out, dict(h=h, g=g, f1=f1, f2=f2)) if aux else out

def build(arm, nn_, nt, g=8, **kw): return JCells(nn_, nt, arm, g) if arm.startswith('JC') else PEPO(nn_, nt, arm, g, **kw)

# ------------------------------------------------------------------ harness side (regrouping readouts)
@torch.no_grad()
def photo_state(M, z):
    """z [I, P, 260] (true cell order) -> state for fact_sites / readouts"""
    if isinstance(M, JCells): return dict(z=z, h=M.M.h(z), g=M.M.g(z)[..., 0])
    z = M.prep_z(z); lat = M.lattice(z); st = dict(z=z, h=M.h(z), g=M.g(z)[..., 0], lat=lat, K1=lat['K1'])
    if 'Kh' in lat: st['Kd'] = dense_K(lat['Kh'], M.gs)
    else: k = lat['K1']; Kd = k[:, :, None, :, None] * k[:, None, :, None, :]; st['Kd'] = Kd * (1 - torch.eye(M.gs ** 2, device=z.device))[None, :, :, None, None]
    return st

@torch.no_grad()
def fact_sites(M, st, n, p):
    """per item, F facts: n [I,F,2], p [I,F,4] -> S [I,F,P] (subject at m, object summed over n != m, log), base [I,F,P] (noun-only), v [I,F,n] (subject in-vector).
    Arm c (T2c / P2c): the C / Cbar normalisation of the training score is NOT applied here (nor in L_exact).  It is a per-(fact, photo) constant
    log Cbar, so S_f(m) differs from the trained score by that constant for every m; it cancels in D, D_G and D_X (each fact appears with weight
    +1 and -1 in D's six terms, and once per L term), but absolute S values of arm c are not comparable with score()."""
    I, Fn = n.shape[:2]; q1, q2, al, be, R, r1 = M.text(n.flatten(0, 1), p.flatten(0, 1)); h, g = st['h'], st['g']
    own = lambda q: torch.einsum('imd,ifd->ifm', h, q.view(I, Fn, -1)) + g[:, None]
    f1, f2 = own(q1), own(q2); u = make_u(al, be, R).view(I, Fn, M.d ** 2, M.d ** 2)
    C = torch.einsum('imnab,ifab->ifmn', st['Kd'], u)
    eye = torch.eye(C.shape[-1], dtype=torch.bool, device=C.device); lC = C.clamp_min(1e-300).log()
    if M.o.get('geo'): lC = lC + M.geo_G(r1, h.device).view(I, Fn, *C.shape[2:])                 # log space (v3)
    lC = lC.masked_fill(eye, -float('inf'))
    S = f1 + torch.logsumexp(lC + f2[:, :, None, :], -1)
    base = torch.einsum('imd,ifd->ifm', h, M.E(n[..., 0])) + g[:, None]
    v = (al[:, :, None] * torch.ones(M.d, device=al.device)).reshape(I, Fn, -1)                # subject in-vector, out-leg summed
    return S, base, v

@torch.no_grad()
def fact_sites_joint(Mj, st, n, p):
    """Joint-on-cells side of the same readouts: S [I,F,P] (object summed, diagonal excluded for the n arms), base [I,F,P]"""
    I, Fn = n.shape[:2]; P = st['z'].shape[1]; out = []
    for k in range(Fn):
        _, ax = Mj.score(st['z'], n[:, k], p[:, k], aux=True)                                  # f1, f2 [Q=I, B=I, P]; take each item's own photo
        f1, f2 = ax['f1'].diagonal(0, 0, 1).T, ax['f2'].diagonal(0, 0, 1).T                   # [I, P]
        o, M = Mj.o, Mj.M
        if o['jarm'] == 'J':
            m = (p[:, k] > 0).float()[..., None]; pr = (M.Pc(p[:, k].clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1)
            t = torch.cat([torch.zeros_like(pr), pr, torch.zeros_like(pr)], -1) if o['tree'] else torch.cat([M.Ec(n[:, k, 0]), pr, M.Ec(n[:, k, 1])], -1)
            r1, r2 = M.r(t).chunk(2, -1); Sp = torch.einsum('mnk,ik->imn', M.pg(Mj.geo), r1) + torch.einsum('imk,ik,ink->imn', M.a(st['z']), r2, M.b(st['z']))
        else: Sp = f1.new_zeros(I, P, P)
        Sp = Sp + f2[:, None, :]
        if o['nodiag']: Sp = Sp.masked_fill(torch.eye(P, dtype=torch.bool, device=Sp.device), -1e4)
        out.append(f1 + torch.logsumexp(Sp, -1))
    base = torch.einsum('imd,ifd->ifm', st['h'], Mj.M.E(n[..., 0])) + st['g'][:, None]
    return torch.stack(out, 1), base

def L_default(S, base, a, c):
    """harness default: both facts' subjects on one site m"""
    return torch.logsumexp(S[:, a] + S[:, c] - base[:, a], -1)

@torch.no_grad()
def log_gamma_pepo(st, v, a, c):
    """lattice-native two-point ratio of the two subjects' insertions: Gamma(m,m') = <x_a(m) x_c(m')> / (<x_a(m)> <x_c(m')>), Gamma(m,m) = 1"""
    G2 = torch.einsum('imnab,ia,ib->imn', st['Kd'], v[:, a], v[:, c]); e1, e2 = torch.einsum('ima,ia->im', st['K1'], v[:, a]), torch.einsum('ima,ia->im', st['K1'], v[:, c])
    lg = G2.clamp_min(1e-300).log() - e1.log()[:, :, None] - e2.log()[:, None, :]; P = lg.shape[-1]
    return lg.masked_fill(torch.eye(P, dtype=torch.bool, device=lg.device), 0.)

@torch.no_grad()
def log_gamma_feat(h):
    """matched Joint control: cosine similarity of Joint's own site features h(z), centred by the photo's off-diagonal mean; diagonal 0"""
    hn = F.normalize(h, dim=-1); cs = hn @ hn.transpose(1, 2); P = cs.shape[-1]; off = ~torch.eye(P, dtype=torch.bool, device=h.device)
    cs = cs - (cs * off).sum((1, 2), keepdim=True) / off.sum(); return cs.masked_fill(~off, 0.)

def L_G(S, base, a, c, lg, beta=1.):
    """lattice-native grouping readout: logsumexp_{m,m'} [S_a(m) - base(m)/2 + S_c(m') - base(m')/2 + beta log Gamma(m,m')]"""
    x = S[:, a] - base[:, a] / 2; y = S[:, c] - base[:, c] / 2
    return torch.logsumexp((x[:, :, None] + y[:, None, :] + beta * lg).flatten(1), -1)

def D_stat(L):
    """L: dict (a, c) -> [I] float64; harness D"""
    return L[0, 1] + L[2, 3] - .5 * (L[0, 2] + L[1, 3] + L[0, 3] + L[1, 2])

@torch.no_grad()
def L_exact(M, z, n, p, a, c, prod=False):
    """exact two-fact contraction: both facts grafted into one network (4 insertions on distinct sites), subject weights exp(f1 - base/2).
    z [I,P,260] true order; n [I,F,2]; p [I,F,4].  prod: same with the product-projected network.  -> [I] log (common constants dropped)
    Arm c: no C / Cbar normalisation (per-fact constant, cancels in D_X; see fact_sites).  Geometry arms: not a lattice contraction, not defined."""
    assert not M.o.get('geo'), 'L_exact: the geometry term couples sites outside the network; use fact_sites + L / L_G for T1g / P1g'
    I, Fn = n.shape[:2]; z = M.prep_z(z); q1, q2, al, be, R, _ = M.text(n.flatten(0, 1), p.flatten(0, 1)); (h, g) = (M.h(z), M.g(z)[..., 0])
    own = lambda q: torch.einsum('imd,ifd->ifm', h, q.view(I, Fn, -1)) + g[:, None]
    f1, f2 = own(q1), own(q2); base = torch.einsum('imd,ifd->ifm', h, M.E(n[..., 0])) + g[:, None]; ws, wo = f1 - base / 2, f2
    al, be, R = al.view(I, Fn, -1), be.view(I, Fn, -1), R.view(I, Fn, M.d, M.d); facts, const = [], 0.
    for k in (a, c):
        ms, mo = ws[:, k].amax(-1, keepdim=True), wo[:, k].amax(-1, keepdim=True); const = const + ms[:, 0] + mo[:, 0]
        facts.append(dict(al=al[:, k], be=be[:, k], R=R[:, k], ws=(ws[:, k] - ms).exp(), wo=(wo[:, k] - mo).exp()))
    if prod or (M.D == 1 and not M.filt):
        K1 = M.lattice(z)['K1'] if not prod or M.D == 1 else two_point(*M.sites_w(z), M.gs, M.chi)[1]
        P = K1.shape[1]; T = K1.new_ones(I, P, 1, 1, 1, 1); O = K1.reshape(I, P, -1, 1, 1, 1, 1)
    else: T, O = M.sites_w(z)                                                                 # wf8: field on the insertions (= sites(z)[:2] without D)
    return gf_raster(T, O, M.gs, facts).clamp_min(1e-300).log() + const

# ------------------------------------------------------------------ training (comb2.py cell Um, unchanged rng stream)
SL = dict(cap=slice(0, 12), lab=slice(12, 36), mix=slice(0, 36))
class Task:
    def __init__(s, f, tr, sl, V, cidx, ntr, dev_rows=None):
        N = len(f); s.f, s.tr, s.sets = f, tr, [set(q) for q in f]; ok = ((V[:, SL[sl]].sum(1) >= 2) & (cidx >= 0)).tolist(); s.cidx = cidx
        s.tri, s.hel = [i for i in range(ntr) if f[i] and ok[i]], [i for i in range(ntr, N) if f[i] and ok[i]]; s.tid = None
        s.dev = torch.zeros(N, dtype=torch.bool) if dev_rows is None else torch.as_tensor(dev_rows, dtype=torch.bool).cpu(); assert len(s.dev) == N
        s.n_all = (len(s.tri), len(s.hel)); s.tri, s.hel = [i for i in s.tri if not s.dev[i]], [i for i in s.hel if not s.dev[i]]   # F1 (wf5): dev/test photos leave every loss
        s.n_drop = (s.n_all[0] - len(s.tri), s.n_all[1] - len(s.hel))
        s.pieces = None                                                                         # wf6: (row, tid) -> [piece pairs [2, P] bool]; set by set_pieces
        s.prow, s.do_lambda, s.do_win = None, None, [0., 0., 0]                                  # wf8b: row -> triple ids (set_pairs); lambda of the current job; window sums
    # ---- wf8b: same-object pair term (T2DO) and its held diagnostic
    def set_pairs(s, PT, P):
        """PT = dopairs.pt; keeps the triples of rows in this task's photo sets (train + held, dev rows already out of both)"""
        assert PT['nmask'].shape[-1] == P, f'pair table is for {PT["nmask"].shape[-1]} cells, lattice has {P}'
        assert int(PT['nrow']) == len(s.dev), 'pair table row count != comb rows'
        assert not s.dev[PT['trow'].long()].any() and not s.dev[PT['nrow_of'].long()].any(), 'F1: pair entries on dev rows'
        use = set(s.tri) | set(s.hel); s.prow = {}
        s.pt = {k: PT[k].tolist() for k in ('ta', 'tc', 'tx', 'ty0', 'ty1', 'ty', 'tykind')}; s.nmask = PT['nmask'].bool()
        for k, r_ in enumerate(PT['trow'].tolist()):
            if r_ in use:
                assert s.pt['ta'][k] in s.sets[r_] and s.pt['tc'][k] in s.sets[r_], f'pair triple {k} has a fact not on its row {r_}'
                s.prow.setdefault(r_, []).append(k)
        s.do_cov = sum(i in s.prow for i in s.tri) / max(1, len(s.tri)); s.do_cov_held = sum(i in s.prow for i in s.hel) / max(1, len(s.hel))
        return s.do_cov
    def pair_draw(s, ix, rng2, cap):
        """for the photos of ix (batch order) with a triple, up to cap of them: (batch position, ta, tc, X node id, Y node id, kind), drawn with rng2"""
        out = []
        for j, i in enumerate(ix):
            if len(out) >= cap: break
            ks = s.prow.get(i)
            if not ks: continue
            k = ks[rng2.randrange(len(ks))]; y = rng2.randrange(s.pt['ty0'][k], s.pt['ty1'][k])
            out.append((j, s.pt['ta'][k], s.pt['tc'][k], s.pt['tx'][k], s.pt['ty'][y], s.pt['tykind'][y]))
        return out
    def pair_batch(s, M, T, O, h, g, dr):
        """logits [E, 3] of the drawn triples; T, O, h, g indexed by batch position"""
        js = torch.tensor([x[0] for x in dr], device=T.device); tr = lambda c: s.tr[torch.tensor([x[c] for x in dr])].to(T.device)
        nm = lambda c: s.nmask[torch.tensor([x[c] for x in dr])].to(T.device)
        return pair_logits(M, T.index_select(0, js), O.index_select(0, js), h.index_select(0, js), g.index_select(0, js), tr(1), tr(2), nm(3), nm(4))
    def pair_term(s, M, ax, ix, rng2):
        """mean over the drawn photos of the 3-way InfoNCE (target = the true grouping (X, X)); 0 if none"""
        dr = s.pair_draw(ix, rng2, int(os.environ.get('DO_NPAIR', 32)))
        if not dr: return ax['h'].new_zeros(()), 0
        lat = ax['lat']; Lg = s.pair_batch(M, lat['T'], lat['Ow'], ax['h'], ax['g'], dr)
        l = F.cross_entropy(Lg, torch.zeros(len(dr), dtype=torch.long, device=Lg.device))
        s.do_win[0] += l.item(); s.do_win[1] += (Lg[:, 0] > Lg[:, 1:].amax(-1)).float().mean().item(); s.do_win[2] += 1
        return l, len(dr)
    @torch.no_grad()
    def pair_eval(s, M, XC, n=64):
        """held diagnostic (eval mode, own rng): the first n held photos with a triple; K and the product projection prodK"""
        rows = [i for i in s.hel if i in s.prow][:n]
        if not rows: return None
        dr = s.pair_draw(rows, random.Random(0), n); z = M.prep_z(cell_z(XC[s.cidx[torch.tensor(rows)].to(XC.device)].to(dev), M.gs))
        T, O = M.sites_w(z); h, g = M.h(z), M.g(z)[..., 0]; K1 = two_point(T, O, M.gs, M.chi)[1]; Pn = K1.shape[1]
        out = dict(n=len(dr), n_same=sum(x[5] for x in dr)); same = torch.tensor([x[5] == 1 for x in dr], device=z.device)
        for tag, (Tq, Oq) in (('', (T, O)), ('_prodK', (K1.new_ones(len(rows), Pn, 1, 1, 1, 1), K1.reshape(len(rows), Pn, -1, 1, 1, 1, 1)))):
            Lg = s.pair_batch(M, Tq, Oq, h, g, dr).double(); mg = Lg[:, 0] - Lg[:, 1:].mean(-1)
            out['loss' + tag] = F.cross_entropy(Lg, torch.zeros(len(dr), dtype=torch.long, device=Lg.device)).item()
            out['acc' + tag] = (Lg[:, 0] > Lg[:, 1:].amax(-1)).double().mean().item(); out['margin' + tag] = mg.mean().item()
            if same.any(): out['margin_same' + tag] = mg[same].mean().item()
        return out
    # ---- wf6: M4b negatives (T2N2, T2NR)
    def set_pieces(s, PT, P):
        """PT = n2pieces.pt (row, tid, piece [M, 2, 64]); keeps entries of rows in this task's photo sets whose tid is a fact of the row"""
        assert PT['piece'].shape[-1] == P, f'piece table is for {PT["piece"].shape[-1]} cells, lattice has {P}'
        assert not s.dev[PT['row'].long()].any(), 'F1: piece entries on dev rows'
        use, s.pieces = set(s.tri) | set(s.hel), {}
        for r_, t_, pc in zip(PT['row'].tolist(), PT['tid'].tolist(), PT['piece']):
            if r_ in use:
                assert t_ in s.sets[r_], f'piece entry ({r_}, {t_}) is not a fact of its row'
                s.pieces.setdefault((r_, t_), []).append(pc)
        cov = sum(sum((i, f) in s.pieces for f in s.f[i]) / len(s.f[i]) for i in s.tri) / max(1, len(s.tri))
        s.n2_cov = cov; return cov
    def _noun_freq(s):
        if not hasattr(s, '_nf'):
            c = {}
            for i in s.tri:
                for f in s.f[i]:
                    for n_ in s.tr[f][:2].tolist(): c[n_] = c.get(n_, 0) + 1
            s._nf = c; s._nf_sorted = sorted(c, key=lambda n_: (math.log(c[n_]), n_))
        return s._nf
    def nr_noun(s, i, n1, n2, rng2):
        """T2NR: replacement for the object noun n2 of a fact on photo i: among the photo's OTHER nouns (both slots of its facts, not n1 / n2) the one
        closest to n2 in log training frequency (ties: rng2); if the photo has none, one of the 10 corpus nouns closest in log frequency (rng2)"""
        c = s._noun_freq(); lf = lambda n_: math.log(c.get(n_, 0) + 1); tgt = lf(n2)
        cand = sorted({n_ for f in s.f[i] for n_ in s.tr[f][:2].tolist()} - {n1, n2})
        if cand:
            dmin = min(abs(lf(x) - tgt) for x in cand); return rng2.choice([x for x in cand if abs(lf(x) - tgt) == dmin])
        pool = sorted((x for x in s._nf_sorted if x not in (n1, n2)), key=lambda x: (abs(lf(x) - tgt), x))[:10]
        return rng2.choice(pool)
    def n2_term(s, M, ax, Spos, t, q, ix, rng2):
        """lambda * sum_j softplus(S_neg,j - S_pos,j) / B over the photos j whose sampled fact t_j has a piece entry (the binary N2 term of P3, same count for NR).
        N2: S_neg = the same fact with the object attachment restricted to one strict piece of its panoptic segment (instance and piece drawn with rng2).
        NR: S_neg = the fact with the object noun replaced (nr_noun), whole photo; skipped if that is a true fact of the photo."""
        if s.pieces is None: return Spos.new_zeros(())                                          # caption task: no object node, no term
        B, P, lam = len(ix), M.gs ** 2, float(os.environ.get('N2_LAMBDA', 1.)); has = [False] * B; om = torch.ones(B, P, dtype=torch.bool); alt = q.clone()
        for j, (i, f) in enumerate(zip(ix, t)):
            ent = s.pieces.get((i, f))
            if ent is None: continue
            if M.o['neg'] == 'N2': e = ent[rng2.randrange(len(ent))]; om[j] = e[rng2.randrange(2)]; has[j] = True
            else:
                n1, n2 = q[j, 0].item(), q[j, 1].item(); alt[j, 1] = s.nr_noun(i, n1, n2, rng2)
                has[j] = s.lookup(tuple(alt[j].tolist())) not in s.sets[i]
        hm = torch.tensor(has, device=Spos.device)
        if not hm.any(): return Spos.new_zeros(())
        Sn = M.own_score(ax, q[:, :2], q[:, 2:], om.to(Spos.device)) if M.o['neg'] == 'N2' else M.own_score(ax, alt[:, :2], alt[:, 2:])
        s.n2_last = dict(n=int(hm.sum()), gap=(Sn - Spos)[hm].mean().item())                    # monitoring only
        return lam * (F.softplus(Sn - Spos) * hm).sum() / B
    def lookup(s, key):
        if s.tid is None: s.tid = {tuple(r): k for k, r in enumerate(s.tr.tolist())}
        return s.tid.get(key, -1)
    def loss(s, M, ix, rng, XC, rng2=None, grp=None, train=True, parts=False):
        """parts (wf8b, lambda calibration): -> (main loss, unweighted pair term or None) instead of the weighted sum"""
        assert not s.dev[torch.as_tensor(ix)].any(), 'F1: a dev/test photo reached a loss'
        t = [rng.choice(s.f[i]) for i in ix]; q = s.tr[torch.tensor(t)].to(dev); z = cell_z(XC[s.cidx[torch.tensor(ix)].to(XC.device)].to(dev, non_blocking=True), M.gs)
        need = train and isinstance(M, PEPO) and (M.o['neg'] or M.o['grp'] or bool(M.o.get('pairs')))
        S, ax = M.score(z, q[:, :2], q[:, 2:], aux=True) if need else (M.score(z, q[:, :2], q[:, 2:]), None)
        same = torch.tensor([[a in s.sets[j] for j in ix] for a in t], device=dev); eye = torch.eye(len(ix), dtype=torch.bool, device=dev)
        S = S.masked_fill(same & ~eye, -1e4); y = torch.arange(len(ix), device=dev); ST = S.T
        if need and M.o['neg'] in ('N2', 'NR'):                                                 # wf6 (M4b): binary term, own photo; positives' S unchanged
            l = (F.cross_entropy(S, y) + F.cross_entropy(ST, y)) / 2 + s.n2_term(M, ax, S.diagonal(), t, q, ix, rng2)
            return l
        if need and M.o['neg']:
            if M.o['neg'] == 'N': alt = torch.cat([q[:, 1:2], q[:, 0:1], q[:, 2:]], 1)              # N1: roles exchanged
            elif M.o['neg'] == 'PS':                                                             # PS (wf5): (n1, rho', n2), rho' from a random training fact (rng2), != rho
                pr = []
                for r_ in q[:, 2:].tolist():
                    for _ in range(20):
                        c_ = s.tr[rng2.choice(s.f[rng2.choice(s.tri)])][2:].tolist()
                        if c_ != r_: break
                    pr.append(c_)
                alt = torch.cat([q[:, :2], torch.tensor(pr, dtype=q.dtype, device=dev)], 1)
            else: alt = s.tr[torch.tensor([rng2.choice(s.f[rng2.choice(s.tri)]) for _ in ix])].to(dev)   # X: random facts (separate rng)
            bad = torch.tensor([s.lookup(tuple(r)) in s.sets[j] for r, j in zip(alt.tolist(), ix)], device=dev)
            ST = torch.cat([ST, M.own_score(ax, alt[:, :2], alt[:, 2:]).masked_fill(bad, -1e4)[:, None]], 1)
        l = (F.cross_entropy(S, y) + F.cross_entropy(ST, y)) / 2
        if need and M.o['grp'] and grp is not None:
            yy, ww = grp; ri = torch.tensor(ix, device=dev); l = l + float(os.environ.get('GRP_LAMBDA', .5)) * M.grouping_loss(ax['lat'].get('Kh_bond', ax['lat']['Kh']), yy[ri].float(), ww[ri].float())   # edges.pt is indexed by comb row
        if need and M.o.get('pairs'):                                                           # wf8b (T2DO): same-object pair term, VG-fact task only (rows with a triple)
            pl = s.pair_term(M, ax, ix, rng2)[0] if s.prow is not None else None
            if parts: return l, pl
            if pl is not None: l = l + s.do_lambda * pl
        elif parts: return l, None
        return l

@torch.no_grad()
def diagnostics(M, z, n, p):
    """lattice health on a few photos: MI vs distance, copy share, off-diagonal mass, score-variance split, attachment-free split"""
    if not isinstance(M, PEPO): return {}
    S, ax = M.score(z, n, p, aux=True); lat, g = ax['lat'], M.gs; out = dict(clamp=ax['clamp'].item())
    W = lat.get('w');
    if W is not None: out['copy_share'] = W[..., :M.KG // 2].sum(-1).mean().item()
    A = lat.get('A')
    if A is not None: Af = A.reshape(*A.shape[:4], -1).sum(-1); out['offdiag'] = ((Af.sum((-1, -2)) - Af.diagonal(dim1=2, dim2=3).sum(-1)) / Af.sum((-1, -2))).mean().item()
    if 'Kh' in lat:
        mi = insertion_mi(lat.get('Kh_bond', lat['Kh'])); pi, pj = pair_order(g); dist = ((pi // g - pj // g).abs() + (pi % g - pj % g).abs())   # wf8: bond network
        out['mi_dist'] = {int(k): mi[:, dist == k].mean().item() for k in sorted(set(dist.tolist()))}
        _, pos = edges(g); nb = mi[:, pos].flatten(); out['mi_nbr_median'] = nb.median().item(); out['mi_nbr_q10'] = nb.quantile(.1).item()
        if 'Kh_bond' in lat:                                                                    # wf8: MI as the score sees it (field on both insertions)
            nbw = insertion_mi(lat['Kh'][:, pos]).flatten(); out['mi_nbr_median_w'] = nbw.median().item(); out['mi_nbr_q10_w'] = nbw.quantile(.1).item()
        u = make_u(ax['al'], ax['be'], ax['R']); Kf = lat['Kh'].flatten(2); Bq = min(len(u), z.shape[0])
        both = lambda Km, b: torch.cat([Km @ u[b].flatten(), Km @ u[b].T.flatten()])           # all ORDERED pairs: subject at pi then at pj (v3)
        C = torch.stack([both(Kf[b], b) for b in range(Bq)]); Cp = torch.stack([both(product_K(lat['K1'][b:b + 1], g)[0].flatten(1), b) for b in range(Bq)])
        f = torch.stack([torch.cat([ax['f1'][b, b][pi] + ax['f2'][b, b][pj], ax['f1'][b, b][pj] + ax['f2'][b, b][pi]]) for b in range(Bq)])
        out['var_logC'], out['var_logC_minus_prod'], out['var_f'] = C.log().var(1).mean().item(), (C.log() - Cp.log()).var(1).mean().item(), f.var(1).mean().item()
        cb = (C.mean(1)).log(); out['S_glob_mean'] = (cb + torch.logsumexp(f, 1) - math.log(f.shape[1])).mean().item()
        out['S_own_mean'] = S.diagonal()[:Bq].mean().item()
    if 'al' in ax:                                                                              # issue 4: Gamma reads the bond label only when alpha is not flat
        a = ax['al'] / ax['al'].sum(-1, keepdim=True); out['alpha_entropy'] = (-(a * a.clamp_min(1e-30).log()).sum(-1)).mean().item() / math.log(M.d)
    if W is not None: out['w_entropy'] = (-(W * W.clamp_min(1e-30).log()).sum(-1)).mean().item()
    if 'wf' in lat:                                                                             # wf8: field sharpness (1 = flat) and per-cell spread of the copy share
        pf = lat['wf'] / lat['wf'].sum(-1, keepdim=True); out['field_entropy'] = (-(pf * pf.clamp_min(1e-30).log()).sum(-1)).mean().item() / math.log(pf.shape[-1])
        out['field_logw_sd'] = lat['wf'].log().std(-1).mean().item()
        if W is not None: out['copy_share_cell_sd'] = W[..., :M.KG // 2].sum(-1).std(-1).mean().item()
    with torch.no_grad():                                                                       # copy generators' effective on/off log-contrast (flag 2)
        Om = CLAMP * torch.tanh(M.Om[:M.KG // 2] / CLAMP); cp = init_generators(2, M.d, M.D, 0., 0.)[0].to(Om.device) > -1
        out['copy_contrast'] = (Om[:, cp].mean() - Om[:, ~cp].mean()).item()
    return out

# ------------------------------------------------------------------ resume support (wf4)
CKPT_EVERY = int(os.environ.get('CKPT_EVERY', 500))      # steps between periodic checkpoints (also written on a stop request)
MAX_SEC = float(os.environ.get('MAX_SEC', 0))            # >0: save and stop once this process has run this long (cluster h_rt jobs)
STOP_EXIT = int(os.environ.get('STOP_EXIT', 0))          # exit code after a clean, resumable stop
STOP_AT = int(os.environ.get('STOP_AT', 0))              # wf8: >0: checkpoint and stop once step STOP_AT is done (smokes on the real STEPS schedule); 0 = off
T_START, _STOP = time.time(), []
def _on_signal(signum, frame):
    """SIGTERM (pool shutdown / Windows switch), SIGUSR1 / SIGXCPU (SGE s_rt), SIGINT: finish the current step, checkpoint, exit cleanly"""
    _STOP.append(signal.Signals(signum).name); print(f'[resume] got {_STOP[-1]}: checkpoint after the current step, then exit', flush=True)
def install_signals():
    for s_ in ('SIGTERM', 'SIGUSR1', 'SIGUSR2', 'SIGXCPU', 'SIGINT'):
        if hasattr(signal, s_): signal.signal(getattr(signal, s_), _on_signal)

def rng_state():
    st = dict(torch=torch.get_rng_state(), py_global=random.getstate())
    try: import numpy as np; st['numpy'] = np.random.get_state()
    except ImportError: pass
    if torch.cuda.is_available() and torch.cuda.is_initialized(): st['cuda'] = torch.cuda.get_rng_state_all()
    return st
def set_rng_state(st):
    torch.set_rng_state(st['torch']); random.setstate(st['py_global'])
    if 'numpy' in st:
        import numpy as np; np.random.set_state(st['numpy'])
    if 'cuda' in st and torch.cuda.is_available():
        if len(st['cuda']) == torch.cuda.device_count(): torch.cuda.set_rng_state_all(st['cuda'])
        else: torch.cuda.set_rng_state(st['cuda'][0]); print('[resume] warning: GPU count changed; cuda rng state restored on the current device only', flush=True)
    elif torch.cuda.is_available() and dev != 'cpu': print('[resume] warning: checkpoint has no cuda rng state (saved on CPU?): dropout stream differs from an uninterrupted run', flush=True)

def atomic_save(obj, fn):
    torch.save(obj, fn + '.tmp'); os.replace(fn + '.tmp', fn)

def code_md5():
    import hashlib
    try: return hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    except OSError: return None

RUN_ENV = ('STEPS', 'BS', 'GRP', 'GRP_LAMBDA', 'MIX', 'TF32', 'QCHUNK', 'GATHER', 'CKPT_ROWS', 'XC_DEV', 'COMB_SRC', 'KEEP', 'N2_PIECES', 'N2_LAMBDA', 'DO_PAIRS', 'DO_LAMBDA', 'DO_NPAIR')

def read_log(fn):
    """records of a run's .log.jsonl after resumes: the last record per step wins (steps after the last checkpoint are replayed identically), resume markers dropped"""
    out = {}
    for line in open(fn):
        try: r = json.loads(line)
        except ValueError: continue                                                             # a partial line from a killed process
        if 'step' in r: out[r['step']] = r
    return [out[k] for k in sorted(out)]
def read_steps(fn):
    """per-step losses [(step, loss_cap, loss_mix)] from .steps.tsv, last value per step wins"""
    out = {}
    for line in open(fn):
        f = line.split()
        if len(f) == 3 and not line.startswith('#'):
            try: out[int(f[0])] = (float(f[1]), float(f[2]))
            except ValueError: continue
    return [(k,) + out[k] for k in sorted(out)]

def run(comb, cells, O, jobs, STEPS=int(os.environ.get('STEPS', 9000)), BS=int(os.environ.get('BS', 256))):
    """train each arm:seed job in turn.  Resumable: {O}/{a}_s{sd}.ckpt.pt holds model, AdamW, OneCycle, all rng states (torch, cuda, python incl. the two
    sampler streams, numpy), the step, best-so-far and hist; written atomically every CKPT_EVERY steps and on SIGTERM/SIGUSR1/SIGXCPU/SIGINT or MAX_SEC.
    A job whose final {a}_s{sd}.pt exists is skipped; one with a checkpoint continues from it.  Logs are appended (never truncated): read them with read_log / read_steps."""
    os.makedirs(O, exist_ok=True); install_signals(); todo = [j for j in jobs if not os.path.exists('{}/{}_s{}.pt'.format(O, *j.split(':')))]
    for j in jobs:
        if j not in todo: print('have', '{}/{}_s{}.pt'.format(O, *j.split(':')), flush=True)
    if not todo: print('RUN DONE (nothing to do)', flush=True); return
    d = torch.load(comb, mmap=True, weights_only=False); c = torch.load(cells, mmap=True, weights_only=False)
    V, N, ntr = d['V'], len(d['V']), d['ntr']; XC = c['X'].to(os.environ.get('XC_DEV', dev)); g = int(round(XC.shape[1] ** .5)); assert g * g == XC.shape[1]
    cidx = torch.full((N,), -1, dtype=torch.long)
    if len(XC) == N:                                                                           # wf5: cells8.pt is in comb.pt row order; its 'rows' are REACT ids, not comb rows
        cidx = torch.arange(N)
        if 'rows' in c and 'rows' in d: assert torch.equal(torch.as_tensor(c['rows']), torch.as_tensor(d['rows'])), 'cells rows != comb rows'
    else: assert 'rows' in c and int(torch.as_tensor(c['rows']).max()) < N; cidx[torch.as_tensor(c['rows'])] = torch.arange(len(c['rows']))   # old subset format (rows = comb rows)
    KEEP = os.environ.get('KEEP'); assert KEEP, 'F1 (wf5): set KEEP=<comb/cells8_keep.pt> (KEEP=none only for synthetic tests)'
    if KEEP == 'none': devm = None; print('[F1] KEEP=none: no dev rows dropped (synthetic test only)', flush=True)
    else:
        kp = torch.load(KEEP, weights_only=False); devm = kp['dev'].bool(); assert len(devm) == N, (len(devm), N)
        if 'rows' in c: assert torch.equal(torch.as_tensor(kp['rows']), torch.as_tensor(c['rows'])), 'keep mask row order != cells rows'
    T = [Task(d['fc'], d['tc'], 'cap', V, cidx, ntr, devm), Task(d['fv'], d['tv'], 'mix', V, cidx, ntr, devm)]; EV = STEPS // 12
    print('[F1] dev rows', 0 if devm is None else int(devm.sum()), '| dropped from train/held per task', [t.n_drop for t in T], 'of', [t.n_all for t in T], flush=True)
    print('Um photo sets', [len(t.tri) for t in T], 'held', [len(t.hel) for t in T], 'grid', g, 'ckpt every', CKPT_EVERY, 'max_sec', MAX_SEC, flush=True)
    grp = None
    if os.environ.get('GRP'):
        e = torch.load(os.environ['GRP'], weights_only=False); assert len(e['y']) == N; grp = (e['y'].to(dev), e['w'].to(dev))
        if devm is not None: assert not (e['w'][devm].float() > 0).any(), 'F1: grouping targets on dev rows'
    if any(not j.startswith('JC') and parse_arm(j.split(':')[0])['neg'] in ('N2', 'NR') for j in todo):           # wf6: M4b arms need the piece table
        PF = os.environ.get('N2_PIECES'); assert PF, 'T2N2 / T2NR need N2_PIECES=<n2pieces.pt> (n2pieces.py)'
        cov = T[1].set_pieces(torch.load(PF, weights_only=False), g * g)
        print(f'[N2] piece table {PF}: {len(T[1].pieces)} (row, fact) keys on the VG-fact task; share of sampled VG facts with a piece {cov:.3f}; lambda {float(os.environ.get("N2_LAMBDA", 1.))}', flush=True)
    is_do = lambda j: not j.startswith('JC') and bool(parse_arm(j.split(':')[0]).get('pairs'))
    if any(is_do(j) for j in todo): assert os.environ.get('DO_PAIRS'), 'T2DO needs DO_PAIRS=<dopairs.pt> (dopairs.py)'
    if os.environ.get('DO_PAIRS'):                                                              # wf8b: T2DO's pair term; held pair diagnostic for every D = 2 arm
        cov = T[1].set_pairs(torch.load(os.environ['DO_PAIRS'], weights_only=False), g * g)
        print(f'[DO] pair table {os.environ["DO_PAIRS"]}: {len(T[1].prow)} rows with a triple on the VG-fact task; share of train photos {cov:.3f}, held {T[1].do_cov_held:.3f}; '
              f'npair {int(os.environ.get("DO_NPAIR", 32))}, lambda {os.environ.get("DO_LAMBDA", "auto")}', flush=True)
    nstep_proc, test_sig = 0, os.environ.get('PEPO_TEST_SIGNAL_AFTER')                         # test hook: 'n:SIG' sends SIG to itself after n steps of this process
    for a, sd in (j.split(':') for j in todo):
        fn, ck = f'{O}/{a}_s{sd}.pt', f'{O}/{a}_s{sd}.ckpt.pt'
        torch.manual_seed(int(sd)); rng, rng2 = random.Random(int(sd)), random.Random(int(sd) + 1000); M = build(a, d['nn'], d['nt'], g).to(dev)
        if isinstance(M, PEPO) and M.o['grp']: assert grp is not None, 'arm with G needs GRP=edges.pt'
        npar = sum(x.numel() for x in M.parameters()); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
        best, hist, tot, last, k0, t0, env = (1e9, 0, None), [], 0., float('nan'), 0, time.time(), {q_: os.environ.get(q_) for q_ in RUN_ENV}
        logf, stf = open(f'{O}/{a}_s{sd}.log.jsonl', 'a'), open(f'{O}/{a}_s{sd}.steps.tsv', 'a', buffering=1)
        if os.path.exists(ck):
            C = torch.load(ck, map_location='cpu', weights_only=False)
            assert (C['arm'], C['seed'], C['STEPS'], C['BS']) == (a, int(sd), STEPS, BS), f'checkpoint {ck} is for {(C["arm"], C["seed"], C["STEPS"], C["BS"])}'
            for q_ in RUN_ENV:
                if C['env'].get(q_) != env[q_]: print(f'[resume] warning: {q_} was {C["env"].get(q_)!r}, now {env[q_]!r}', flush=True)
            if C.get('md5') != code_md5(): print(f'[resume] warning: code md5 {code_md5()} differs from the checkpoint\'s {C.get("md5")}', flush=True)
            M.load_state_dict(C['model']); opt.load_state_dict(C['opt']); sch.load_state_dict(C['sch'])
            rng.setstate(C['rng']); rng2.setstate(C['rng2']); set_rng_state(C['rng_state'])
            k0, best, hist, tot, last, t0 = C['step'], C['best'], C['hist'], C['tot'], C['last'], time.time() - C['sec']
            logf.write(json.dumps(dict(resume=k0, at=time.strftime('%Y-%m-%dT%H:%M:%S'), md5=code_md5())) + '\n'); logf.flush(); stf.write(f'# resume {k0}\n')
            print(f'[resume] {a}:{sd} from step {k0} (best {best[0]:.4f} at {best[1]})', flush=True)
        else: print(a, sd, 'parameters', npar, flush=True)
        T[1].do_lambda, T[1].do_win = None, [0., 0., 0]
        if isinstance(M, PEPO) and M.o.get('pairs'):                                            # wf8b: lambda fixed once per run (resume: from the checkpoint)
            if os.path.exists(ck): T[1].do_lambda = C['do_lambda']
            else: T[1].do_lambda = do_calibrate(M, T, XC, grp, int(sd), BS)
            print(f'[DO] {a}:{sd} lambda {T[1].do_lambda:.6g}', flush=True)
        print(f'JOB START {a}:{sd} at {time.strftime("%Y-%m-%dT%H:%M:%S%z")} step {k0} host {os.uname()[1]} md5 {code_md5()}', flush=True)
        if STOP_AT > 0 and k0 >= STOP_AT:                                                       # wf8: a relaunch of a finished smoke does nothing
            print(f'RUN STOPPED {a}:{sd} already at step {k0} >= STOP_AT {STOP_AT}', flush=True); logf.close(); stf.close(); sys.exit(STOP_EXIT)
        def save_ckpt(step):
            logf.flush(); atomic_save(dict(arm=a, seed=int(sd), STEPS=STEPS, BS=BS, step=step, model=M.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                                       rng=rng.getstate(), rng2=rng2.getstate(), rng_state=rng_state(), best=best, hist=hist, tot=tot, last=last,
                                       sec=time.time() - t0, env=env, md5=code_md5(), params=npar, **({} if T[1].do_lambda is None else dict(do_lambda=T[1].do_lambda))), ck)
        for k in range(k0, STEPS):
            M.train(); opt.zero_grad(); ls = []
            for t in T: l = t.loss(M, rng.sample(t.tri, BS), rng, XC, rng2, grp); l.backward(); ls.append(l.item()); tot += ls[-1] / 2
            nn.utils.clip_grad_norm_(M.parameters(), 5.); opt.step(); sch.step(); stf.write(f'{k + 1}\t{ls[0]!r}\t{ls[1]!r}\n'); nstep_proc += 1
            if k % EV == EV - 1:
                M.eval(); r2 = random.Random(0)
                with torch.no_grad():
                    h = [sum(t.loss(M, ix, r2, XC, train=False).item() for ix in (t.hel[:BS], t.hel[-BS:]) for _ in range(4)) / 8 for t in T]
                    rec = dict(step=k + 1, train=tot / EV, held=h, sec=time.time() - t0)
                    if isinstance(M, PEPO) and (M.D == 2 or M.filt):
                        M.prodK = True; r3 = random.Random(0); rec['held_prodK'] = [sum(t.loss(M, ix, r3, XC, train=False).item() for ix in (t.hel[:BS], t.hel[-BS:]) for _ in range(4)) / 8 for t in T]; M.prodK = False
                    t0_ = T[0]; ix = t0_.hel[:16]; q = t0_.tr[torch.tensor([t0_.f[i][0] for i in ix])].to(dev); rec.update(diagnostics(M, cell_z(XC[cidx[torch.tensor(ix)].to(XC.device)].to(dev), g), q[:, :2], q[:, 2:]))
                if isinstance(M, PEPO) and M.o['neg'] in ('N2', 'NR') and getattr(T[1], 'n2_last', None): rec['n2_last_batch'] = T[1].n2_last   # wf6: negatives used, mean S_neg - S_pos
                if T[1].prow is not None and isinstance(M, PEPO) and M.D == 2 and not M.filt and not M.o['geo']:   # wf8b: held pair contrast (K vs prodK), own rng
                    rec['pair_held'] = T[1].pair_eval(M, XC)
                    if T[1].do_lambda is not None:
                        w_ = T[1].do_win; rec['do_lambda'] = T[1].do_lambda; rec['pair_train'] = dict(loss=w_[0] / max(1, w_[2]), acc=w_[1] / max(1, w_[2]), steps=w_[2]); T[1].do_win = [0., 0., 0]
                logf.write(json.dumps(rec) + '\n'); logf.flush(); hist.append([round(x, 3) for x in h])
                if sum(h) < best[0]: best = (sum(h), k + 1, {q_: x.detach().cpu().clone() for q_, x in M.state_dict().items()})
                if k == EV - 1: print(f'{a}:{sd} {EV} steps {time.time() - t0:.0f}s loss {tot / EV:.3f} held {h}', flush=True)
                last, tot = tot / EV, 0.
            if test_sig and nstep_proc == int(test_sig.split(':')[0]): os.kill(os.getpid(), getattr(signal, 'SIG' + test_sig.split(':')[1]))
            stop = _STOP or (MAX_SEC > 0 and time.time() - T_START > MAX_SEC) or (STOP_AT > 0 and k + 1 >= STOP_AT)
            if (k + 1) % CKPT_EVERY == 0 or stop or k + 1 == STEPS: save_ckpt(k + 1)
            if stop:
                why = _STOP[0] if _STOP else f'STOP_AT {STOP_AT}' if STOP_AT > 0 and k + 1 >= STOP_AT else f'MAX_SEC {MAX_SEC:.0f}'; logf.close(); stf.close()
                print(f'RUN STOPPED {a}:{sd} at step {k + 1}/{STEPS} ({why}); checkpoint {ck}; relaunch the same command to resume', flush=True); sys.exit(STOP_EXIT)
        print(f'PEPO {a}:{sd} train {last:.3f} held {hist[::3]} last {hist[-1] if hist else None} best step {best[1]} {time.time() - t0:.0f}s', flush=True)
        atomic_save(dict(held=best[0], epoch=best[1], model=best[2], arm=a, params=npar), fn)
        atomic_save(dict(held=sum(hist[-1]) if hist else None, epoch=STEPS, model=M.state_dict(), arm=a, params=npar), f'{O}/{a}_s{sd}_last.pt')
        logf.close(); stf.close()
    print('RUN DONE', flush=True)

def do_calibrate(M, T, XC, grp, sd, BS, nb=4, lo=.1, hi=10.):
    """wf8b lambda rule (fixed before any run): eval mode (no dropout, no torch rng draws), nb batches of a separate rng Random(seed + 3000) (rng / rng2 untouched);
    lambda = mean ||grad(main loss of both tasks)|| / mean ||grad(pair term)|| over all parameters, clipped to [lo, hi].  DO_LAMBDA = <number> overrides."""
    v = os.environ.get('DO_LAMBDA', 'auto')
    if v != 'auto': return float(v)
    was = M.training; M.eval(); r = random.Random(sd + 3000); ps = [x for x in M.parameters() if x.requires_grad]; gm, gp = [], []
    nrm = lambda gs: math.sqrt(sum(float(x.double().pow(2).sum()) for x in gs if x is not None))
    for _ in range(nb):                                                                         # one task graph at a time (as training): peak memory = a training step's
        gs, gpk = None, None
        for t in T:
            a_, b_ = t.loss(M, r.sample(t.tri, BS), r, XC, r, grp, parts=True)
            if b_ is not None and b_.requires_grad: gpk = torch.autograd.grad(b_, ps, retain_graph=True, allow_unused=True)
            ga = torch.autograd.grad(a_, ps, allow_unused=True); del a_, b_
            gs = list(ga) if gs is None else [x if y is None else y if x is None else x + y for x, y in zip(gs, ga)]
        assert gpk is not None, 'lambda rule: no photo with a triple in a calibration batch'
        gm.append(nrm(gs)); gp.append(nrm(gpk))
    M.train(was); T[1].do_win = [0., 0., 0]; lam = sum(gm) / max(sum(gp), 1e-30)
    print(f'[DO] lambda rule: |grad main| {[round(x, 5) for x in gm]} |grad pair| {[round(x, 5) for x in gp]} -> ratio {lam:.5g}, clipped to [{lo}, {hi}]', flush=True)
    return min(hi, max(lo, lam))

@torch.no_grad()
def mi0(cells, n=256):
    """step P0: neighbour MI at init on n real photos, for T2 and P2 with the chosen init"""
    c = torch.load(cells, mmap=True, weights_only=False); XC = c['X'][:n].to(dev); g = int(round(XC.shape[1] ** .5)); torch.manual_seed(0)
    for arm in ('T2', 'P2'):
        M = PEPO(3001, 2001, arm, g).to(dev).eval(); mis = []
        for j in range(0, n, 32): Kh = M.lattice(cell_z(XC[j:j + 32], g))['Kh']; mis.append(insertion_mi(Kh[:, edges(g)[1].to(dev)]))
        mi = torch.cat(mis).flatten(); print(f'MI0 {arm}: neighbour MI median {mi.median():.4f} q10 {mi.quantile(.1):.4f} q90 {mi.quantile(.9):.4f} (P0 pass: median >= .01)', flush=True)

def bench():
    g = 8; M = PEPO(3001, 2001, 'T2', g).to(dev)
    for B in (64, 128, 256):
        z = torch.randn(B, g * g, 260, device=dev); torch.cuda.reset_peak_memory_stats(); ts = []
        for it in range(8):
            torch.cuda.synchronize(); t0 = time.time(); T, O, _, _ = M.sites(z); Kh, K1, _ = two_point(T, O, g); Kh.sum().backward(); torch.cuda.synchronize(); ts.append(time.time() - t0)
        print(f'BENCH B {B}: fwd+bwd {sorted(ts)[len(ts) // 2] * 1e3:.0f} ms, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB', flush=True)

if __name__ == '__main__':
    cmd, A = sys.argv[1], sys.argv[2:]
    if cmd == 'run': run(A[0], A[1], A[2], A[3:])
    elif cmd == 'mi0': mi0(A[0], int(A[1]) if len(A) > 1 else 256)
    elif cmd == 'bench': bench()
    else: raise SystemExit(__doc__)
