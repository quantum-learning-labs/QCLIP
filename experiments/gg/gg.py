"""Grounded structured generation (GG), exact classical simulation of the circuit design (reports/2026-12-21_grafted_generation_risks.md,
plan reports/2026-12-21_grounded_generation_plan.md).

Image = sites (null, global, up to NOBJ REACT detections); site register state phi_j = normalise(W [CLIP crop | box geometry]) in R^d.
Caption = nouns (+ modifiers) and frames (subject noun, predicate tokens, object noun) from experiments/gg/structure.py.
  p(c | i) = sum over noun -> site assignments  prod_k pi(j_k) p(n_k | j_k) prod_m p(m | j_k)
             prod_frames  prod_t p(t | j_s, j_o)  *  rho(s -> subj | pred, j_s, j_o)
Word heads are Born vocabulary measurements, p(w | j) proportional to p0(w) e^{b_w} (lam + (1 - lam) d <phi_j|E_w|phi_j>), E_w = |e_w><e_w|;
the null site emits the fixed unigram prior p0 (risk B: no side channel). The frame-token head is symmetric in (j_s, j_o), so direction
lives only in the role layer rho = sigmoid(eta(j_s) - eta(j_o)), eta = local quadratic (trace) potential of the predicate (shared + per-token
rank-r terms; Prop A2/A3). The sum over assignments is exact (sum-product on the caption's noun forest).
Arms: gg | blind (sites = the nouns' own word embeddings: text-only prior) | verb (no role layer; direction inside the token softmax, A1) |
      bil (antisymmetric bilinear role term instead of potentials, A3) | ctx (nouns also conditioned on the frame's predicate tokens, B1).
  PYTHONPATH=. python experiments/gg/gg.py --arm gg --seed 0 --out out/gg/runs/gg_s0"""
import argparse, glob, json, math, os, pickle, random, sys, time, collections
import torch, torch.nn as nn, torch.nn.functional as F

V2 = '2' if os.environ.get('GG_STRUCT') == '2' else ''      # parses v2: "on the LEFT side of" keeps left / right in the predicate
D = 'data/'; ST = f'out/gg/struct{V2}.pkl'
K, MM, FF, TT, NOBJ = 6, 3, 5, 4, 12          # nouns, modifiers per noun, frames, tokens per predicate, detections per image
NEG = -1e4


# ----------------------------------------------------------------------------------------------------------------------------- data
class Vocab:
    def __init__(self, counter, size):
        self.words = ['<unk>'] + [w for w, _ in counter.most_common(size)]
        self.idx = {w: i for i, w in enumerate(self.words)}
        tot = sum(counter.values()); kept = sum(counter[w] for w in self.words[1:])
        p = [max(tot - kept, 1)] + [counter[w] for w in self.words[1:]]
        self.logp0 = torch.tensor(p, dtype=torch.float).div(sum(p)).log()
    def __call__(self, w): return self.idx.get(w, 0)
    def __len__(self): return len(self.words)


def plan(nk, frames):
    """Leaf elimination order on the noun forest: [(child, parent, frame, child_is_subj)]."""
    adj = collections.defaultdict(list)
    for f, (a, _, c) in enumerate(frames): adj[a].append((c, f, True)); adj[c].append((a, f, False))
    alive, steps, used = set(range(nk)), [], set()
    while True:
        leaves = [k for k in sorted(alive) if len([e for e in adj[k] if e[1] not in used]) == 1]
        if not leaves: break
        k = leaves[0]; (p, f, subj) = [e for e in adj[k] if e[1] not in used][0]
        steps.append((k, p, f, subj)); used.add(f); alive.discard(k)
    return steps


def encode(s, V):
    """struct dict -> fixed-size int tensors (padding: noun slot K, frame slot FF, token/mod index -1)."""
    nouns = s['nouns'][:K]; nk = len(nouns)
    fr = [(a, p, c) for a, p, c in s['frames'] if a < nk and c < nk][:FF]
    n = torch.full((K + 1,), -1, dtype=torch.long); n[:nk] = torch.tensor([V['n'](w) for w in nouns], dtype=torch.long)
    m = torch.full((K + 1, MM), -1, dtype=torch.long)
    for k, ms in enumerate(s['mods'][:nk]):
        for i, w in enumerate(ms[:MM]): m[k, i] = V['m'](w)
    f = torch.full((FF + 1, 2), K, dtype=torch.long); t = torch.full((FF + 1, TT), -1, dtype=torch.long)
    for i, (a, p, c) in enumerate(fr):
        f[i] = torch.tensor([a, c])
        for j, w in enumerate(p.split()[:TT]): t[i, j] = V['t'](w)
    pl = torch.tensor([[K, K, FF, 1]] * FF, dtype=torch.long)
    for i, st in enumerate(plan(nk, fr)): pl[i] = torch.tensor([st[0], st[1], st[2], int(st[3])])
    return n, m, f, t, pl


def encode_all(lst, V):
    cols = list(zip(*[encode(s, V) for s in lst]))
    return [torch.stack(c) for c in cols]


def sites(graph_file, crops_file):
    """All images of a REACT graph file -> obj feats [I, NOBJ, 512] fp16, geom [I, NOBJ, 6], mask [I, NOBJ], glob [I, 512]."""
    G = torch.load(graph_file, map_location='cpu', weights_only=False); C = torch.load(crops_file, map_location='cpu', weights_only=False)
    st, sc, bx = G['obj_start'], G['obj_score'], G['obj_box']
    I = len(st) - 1
    feat = torch.zeros(I, NOBJ, 512, dtype=torch.float16); geom = torch.zeros(I, NOBJ, 6); mask = torch.zeros(I, NOBJ, dtype=torch.bool); boxes = torch.zeros(I, NOBJ, 4)
    for r in range(I):
        a, b = int(st[r]), int(st[r + 1])
        if b == a: continue
        box = bx[a:b]; W = box[:, 2].max().clamp(min=1); H = box[:, 3].max().clamp(min=1)
        o = torch.argsort(sc[a:b], descending=True)[:NOBJ]; n = len(o); bb = box[o]
        w = (bb[:, 2] - bb[:, 0]).clamp(min=1) / W; h = (bb[:, 3] - bb[:, 1]).clamp(min=1) / H
        geom[r, :n] = torch.stack([(bb[:, 0] + bb[:, 2]) / 2 / W, (bb[:, 1] + bb[:, 3]) / 2 / H, w, h, (w * h).log(), sc[a:b][o]], 1)
        feat[r, :n] = C[a:b][o].to(torch.float16); mask[r, :n] = True; boxes[r, :n] = bb
    return dict(feat=feat, geom=geom, mask=mask, glob=G['glob'].to(torch.float16), key=G['key'], box=boxes)


def windows(scales=(.7, .4, .22), shapes=(.4, 1., 2.5), stride=.5):
    """detector-free sites: sliding windows (x0, y0, x1, y1) in image fractions, half-overlapping, 3 sizes x 3 shapes = 291"""
    o = set()
    for s in scales:
        for a in shapes:
            w, h = min(s * math.sqrt(a), 1.), min(s / math.sqrt(a), 1.); nx, ny = (max(1, math.ceil((1 - z) / (z * stride) - 1e-9) + 1) for z in (w, h))
            o |= {(x, y, x + w, y + h) for x in (i * (1 - w) / max(nx - 1, 1) for i in range(nx)) for y in (i * (1 - h) / max(ny - 1, 1) for i in range(ny))}
    return torch.tensor(sorted(o))


def grid_sites(split, keys=('grid', 'box', 'glob')):
    """sites from one pass over the photo (gridfeat.py): patch states [I, 14, 14, 128] + detector-box states; geometry as fractions of the image size."""
    G = torch.load(D + f'react/graphs_{split}.pt', map_location='cpu', weights_only=False); st, sc, bx = G['obj_start'], G['obj_score'], G['obj_box']; I = len(st) - 1; wh = torch.load(f'out/gg/grid/size_{split}.pt').float()
    n = (st[1:] - st[:-1]).tolist(); geom = torch.zeros(I, NOBJ, 6); mask = torch.zeros(I, NOBJ, dtype=torch.bool); boxes = torch.zeros(I, NOBJ, 4)
    for r_ in range(I):
        if not n[r_]: continue
        a, b = int(st[r_]), int(st[r_ + 1]); o = torch.argsort(sc[a:b], descending=True)[:NOBJ]; k = len(o); boxes[r_, :k] = (bx[a:b][o] / wh[r_].repeat(2)).clamp(0, 1); mask[r_, :k] = True; geom[r_, :k, 5] = sc[a:b][o]
    geom[..., :5] = box_geom(boxes); geom[~mask] = 0; P = [torch.load(p, mmap='grid' not in keys) for p in sorted(glob.glob(f'out/gg/grid/{split}_*of*.pt'))]; rows = torch.cat([p['rows'] for p in P]); assert (rows.sort().values == torch.arange(I)).all()
    S = dict(geom=geom, mask=mask, box=boxes, key=G['key'])
    for k in keys:
        t = torch.empty(I, *P[0][k].shape[1:], dtype=torch.float16)
        for p in P: t[p['rows']] = p[k]
        S['feat' if k == 'box' else k] = t
    return S


def load_sites(split, grid=''):
    if grid == 'both': return both_sites(split)
    return crop_sites(split) if grid == 'crop' else grid_sites(split) if grid else sites(D + f'react/graphs_{split}.pt', D + f'react/crops_{split}.pt')


def both_sites(split):
    """photo-pass states (feat, glob: 128) and B/32 crop vectors (feat32, glob32: 512) of the same boxes in the same order; geometry of the photo pass"""
    S, T = grid_sites(split, ('box', 'glob')), sites(D + f'react/graphs_{split}.pt', D + f'react/crops_{split}.pt')
    return merge_sites(S, T)


def merge_sites(S, T):
    """S: photo-pass sites, T: B/32 crop sites.  Same photos, same boxes, same order: equal masks, detector scores and (if stored) photo keys"""
    assert torch.equal(S['mask'], T['mask']) and torch.equal(S['geom'][..., 5], T['geom'][..., 5])
    if 'key' in S: assert len(S['key']) == len(T['key']) and all(int(a) == int(b) for a, b in zip(S['key'], T['key']))
    return dict({k: v for k, v in S.items() if k != 'grid'}, feat32=T['feat'], glob32=T['glob'])


def box_geom(b):
    w = (b[..., 2:] - b[..., :2]).clamp(min=1e-3); return torch.cat([(b[..., :2] + b[..., 2:]) / 2, w, w.prod(-1, keepdim=True).log()], -1)


def crop_sites(split):
    """every detector box encoded as its own picture (cropfeat.py), projected to 128 directions of its own patch statistics; boxes, order and geometry as in the photo pass"""
    S = grid_sites(split, ()); B = torch.load('out/gg/crop16/basis.pt'); I = len(S['mask'])
    for k, o in (('box', 'feat'), ('glob', 'glob')):
        t = torch.empty(I, *((NOBJ, 128) if k == 'box' else (128,)), dtype=torch.float16)
        for f in sorted(glob.glob(f'out/gg/crop16/{split}_*of*.pt')):
            q = torch.load(f, mmap=True); x = q[k]; t[q['rows']] = torch.cat([((z.float() - B['mu']) @ B['U']).half() for z in x.split(8192)])
        S[o] = t
    S['feat'][~S['mask']] = 0; return S


# ---------------------------------------------------------------------------------------------------------------------------- model
class WordPart(nn.Module):
    """what the words say without the photo (prior.py): log odds of the written order of a relation, antisymmetric under a swap of the two nouns; log p(modifier | noun)"""
    def __init__(s, vn, vm, vt, k=64):
        super().__init__(); s.f = nn.Embedding(vn, k); s.a = nn.Embedding(vn, k); s.b = nn.Embedding(vn, k); s.p = nn.Embedding(vt, k); s.q = nn.Embedding(vt, k); s.register_buffer('mod', torch.zeros(vn, vm))
        for e in (s.f, s.a, s.b, s.p, s.q): nn.init.normal_(e.weight, std=.1)
    def role(s, i, j, tok):
        m = (tok >= 0).float()[..., None]; t = tok.clamp(min=0); p, q = (s.p(t) * m).sum(-2), (s.q(t) * m).sum(-2); return ((s.f(i) - s.f(j)) * p).sum(-1) + ((s.a(i) * s.b(j) - s.a(j) * s.b(i)) * q).sum(-1)


def log_top(S):
    """log of a smooth upper bound on the largest eigenvalue of a positive matrix: |S^256|_F^(1/256) <= d^(1/512) x the eigenvalue (at most .8% too large for d = 64;
    with S^16 it could be 14%, which would cost up to .13 nats per word for a flat spectrum and be read as the price of the shared state)"""
    l = 0.
    for _ in range(8): n = S.norm(); S = S / n; l = 2 * (l + n.log()); S = S @ S      # S^(2^k) = e^l S
    return (l + S.norm().log()) / 256 + 1e-5                                          # 1e-5: keeps it above the eigenvalue after 32-bit rounding


class GG(nn.Module):
    def __init__(self, V, arm, d=32, r=4, lam=0.05, nemb=None, noglobal=False, excl=False, geo=False, grid='', topk=32, names='pos', words=False, proper='', mreg=''):
        super().__init__()
        self.arm, self.d, self.lam, self.noglobal, self.excl = arm, d, lam, noglobal, excl
        # names='content': two registers.  Words (nouns, modifiers, predicate choice) are measured on the content register only, the role layer on the position register only.  Then blank content gives every site the same
        # word probabilities, the pointer mass N(a, b) is symmetric and a role swap changes nothing (T1): direction can only come from content found AT a position.
        self.names = names
        # proper='fail': every word head reads the one shared site state with total probability 1; a failed read emits the default word p0 (fail_logp)
        self.proper = proper; assert not proper or (arm == 'gg' and grid != 'win' and names == 'pos' and not words and not excl)
        if grid and names == 'content': self.register_buffer('cell', torch.load('out/gg/grid/cell.pt') if os.path.exists('out/gg/grid/cell.pt') else torch.zeros(196, 128))    # mean patch state at each position
        self.grid, self.topk, fd = grid, topk, {'': 512, 'both': 640}.get(grid, 128)                             # grid: '' separate crops | 'det' photo-pass states on detector boxes | 'win' + sliding windows | 'both' crops and photo-pass states side by side
        if grid == 'win':
            W = windows(); e = torch.arange(14) / 14; ov = lambda lo, hi: (torch.minimum(e + 1 / 14, hi[:, None]) - torch.maximum(e, lo[:, None])).clamp(min=0)
            w = (ov(W[:, 1], W[:, 3])[:, :, None] * ov(W[:, 0], W[:, 2])[:, None]).flatten(1); self.register_buffer('win_w', w / w.sum(-1, keepdim=True)); self.register_buffer('win_box', W); self.register_buffer('win_g', torch.cat([box_geom(W), torch.zeros(len(W), 1)], -1))
        # mreg='photo': a second register of d numbers, prepared from the photo-pass features of the same site only; modifiers are measured on it, nouns and predicate words on the first one (which reads both sets).  st['phi'] = [first | second]
        self.mreg = mreg; assert not mreg or (grid == 'both' and arm == 'gg' and names == 'pos' and not words and not proper and not excl)
        if mreg: self.enc_m = nn.Linear(128 + 6, d); self.kind_m = nn.Parameter(torch.randn(2, d) * .1); self.phi_null_m = nn.Parameter(F.normalize(torch.randn(d), dim=0))
        self.enc = nn.Linear(fd + 6, d); self.kind = nn.Parameter(torch.randn(2, d) * .1)   # obj / global site-type offsets
        self.sal = nn.Linear(fd + 6, 1); self.null_logit = nn.Parameter(torch.zeros(()))
        self.phi_null = nn.Parameter(F.normalize(torch.randn(d), dim=0))
        for nm, v in (('n', V['n']), ('m', V['m']), ('t', V['t'])):
            self.register_buffer(f'lp0_{nm}', v.logp0.clone())
            setattr(self, f'E_{nm}', nn.Parameter(torch.randn(len(v), d)))
            setattr(self, f'b_{nm}', nn.Parameter(torch.zeros(len(v))))
        Vt = len(V['t']); self.geo = geo; dphi = d
        if geo:   # role register: the role layer reads a state prepared from the box position only, never from the crop, so direction cannot be learnt from what the objects are
            d = 32; self.genc = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, d)); self.chi_null = nn.Parameter(F.normalize(torch.randn(d), dim=0))
        self.A = nn.Parameter(torch.zeros(d, d))                       # shared role potential (eta) / shared antisymmetric form (bil)
        self.U = nn.Parameter(torch.randn(Vt, r, d) * .3); self.sg = nn.Parameter(torch.zeros(Vt, r))
        d = dphi
        if arm == 'bil': self.Wb = nn.Parameter(torch.randn(Vt, r, d) * .3)
        if arm == 'blind': self.wemb = nn.Embedding(len(V['n']), d)
        if arm == 'ggp':   # text prior inside the role layer and the modifier head (product with the image factors)
            self.wt = nn.Embedding(len(V['n']), d); self.At = nn.Parameter(torch.zeros(d, d))
            self.Ut = nn.Parameter(torch.randn(Vt, r, d) * .3); self.sgt = nn.Parameter(torch.zeros(Vt, r))
            self.mtn = nn.Embedding(len(V['n']), 32); nn.init.zeros_(self.mtn.weight); self.mtm = nn.Parameter(torch.randn(len(V['m']), 32) * .1)
        # words=True: caption = what the words already say (frozen WordPart) x what the photo adds.  Roles sigma(l_words + eta_s - eta_o); modifiers p(m | n, site) = p_words(m | n) g(m, site) / Z(n, site), null: p_words(m | n).
        # photo_only: log p(c | i) - log p_words(c), the photo's part of the score
        self.words, self.photo_only = words, False
        if words:
            assert arm == 'gg' and grid != 'win'; self.wp = WordPart(len(V['n']), len(V['m']), Vt)
            for q in self.wp.parameters(): q.requires_grad_(False)
        if arm == 'ctx': self.cn = nn.Parameter(torch.zeros(len(V['n']), 16)); self.ct = nn.Parameter(torch.randn(Vt, 16) * .1)

    # site states for a batch of images
    def image_state(self, S, idx, dev):
        f = S['feat'][idx].to(dev).float(); g = S['geom'][idx].to(dev); mk = S['mask'][idx].to(dev)
        if self.grid and self.names == 'content':   # patch states: position mean removed (so no linear readout of the content predicts the position), unit length; every region = mean of its patches
            pt = F.normalize(S['grid'][idx].to(dev).float().flatten(1, 2) - self.cell, dim=-1); b = torch.cat([g[..., :2] - g[..., 2:4] / 2, g[..., :2] + g[..., 2:4] / 2], -1); e = torch.arange(14, device=dev) / 14
            ov = lambda lo, hi: (torch.minimum(e + 1 / 14, hi[..., None]) - torch.maximum(e, lo[..., None])).clamp(min=0) + 1e-6
            w = (ov(b[..., 1], b[..., 3])[..., :, None] * ov(b[..., 0], b[..., 2])[..., None, :]).flatten(2); f = (w / w.sum(-1, keepdim=True)) @ pt; gl_ = pt.mean(1)
        elif self.grid == 'win': pt = S['grid'][idx].to(dev).float().flatten(1, 2)
        if self.grid == 'win':                                                                  # a window's state = uniform superposition of the patch states inside it
            f = torch.cat([f, torch.einsum('wp,ipd->iwd', self.win_w, pt)], 1); g = torch.cat([g, self.win_g.expand(len(idx), -1, -1)], 1); mk = torch.cat([mk, mk.new_ones(len(idx), len(self.win_g))], 1)
        gl = gl_ if self.grid and self.names == 'content' else S['glob'][idx].to(dev).float(); gg = torch.tensor([.5, .5, 1., 1., 0., 1.], device=dev).expand(len(idx), 6)
        f, gl = F.normalize(f, dim=-1), F.normalize(gl, dim=-1)
        if self.grid == 'both':   # each block has unit length
            f = torch.cat([F.normalize(S['feat32'][idx].to(dev).float(), dim=-1), f], -1); gl = torch.cat([F.normalize(S['glob32'][idx].to(dev).float(), dim=-1), gl], -1)
        x = torch.cat([torch.cat([gl, gg], -1)[:, None], torch.cat([f, g], -1)], 1)   # [I,1+NOBJ,518]
        xn = torch.cat([x[..., :-6], torch.zeros_like(x[..., -6:])], -1) if self.names == 'content' else x
        phi = self.enc(xn) + torch.cat([self.kind[1].expand(len(idx), 1, -1), self.kind[0].expand(len(idx), f.shape[1], -1)], 1)
        phi = torch.cat([self.phi_null.expand(len(idx), 1, -1), phi], 1)
        phi = F.normalize(phi, dim=-1)                                                                   # [I, M, d], M = 2 + NOBJ
        if self.mreg:
            pm = self.enc_m(x[..., 512:]) + torch.cat([self.kind_m[1].expand(len(idx), 1, -1), self.kind_m[0].expand(len(idx), f.shape[1], -1)], 1)
            phi = torch.cat([phi, F.normalize(torch.cat([self.phi_null_m.expand(len(idx), 1, -1), pm], 1), dim=-1)], -1)
        valid = torch.cat([torch.ones(len(idx), 2, dtype=torch.bool, device=dev), mk], 1)
        if self.noglobal: valid[:, 1] = False                                                            # nouns must ground to boxes (or null)
        sal = torch.cat([self.null_logit.expand(len(idx), 1), self.sal(x).squeeze(-1)], 1)
        logpi = torch.log_softmax(sal.masked_fill(~valid, NEG), -1)
        st = dict(phi=phi, valid=valid, logpi=logpi)
        if self.geo: st['chi'] = torch.cat([F.normalize(self.chi_null, dim=0).expand(len(idx), 1, -1), self.role_state(x)], 1)
        if self.excl: st['lx'] = self.log_excl(torch.cat([gg[:, None, :4], g[:, :, :4]], 1))
        return st

    def reg(self, phi, nm):
        """the register that word head nm measures"""
        return phi if not self.mreg else phi[..., self.d:] if nm == 'm' else phi[..., :self.d]

    def role_state(self, x):
        """site inputs [..., 518] -> role-register state: from the box (cx, cy, w, h, log area) if geo, else the shared site state of an object"""
        if not self.geo: return F.normalize(self.enc(x) + self.kind[0], dim=-1)
        g = x[..., -6:-1]; return F.normalize(self.genc(torch.cat([g[..., :4] * 2 - 1, g[..., 4:].clamp(min=-9) / 3], -1)), dim=-1)

    @staticmethod
    def log_excl(g):
        """co-argument exclusion.  Site a carries the region state |R_a> = uniform superposition over the positions inside its box; two pointers a, b pass the
        filter with probability 1 - |<R_a|R_b>|^2 = 1 - |A n B|^2 / (|A| |B|)  (swap test on the region registers; parameter-free; same site -> 0).
        The null site has no region: never excluded.  g [I, 1 + NOBJ, (cx, cy, w, h)] -> log weight [I, M, M], M = 2 + NOBJ."""
        lo, hi = g[..., :2] - g[..., 2:4] / 2, g[..., :2] + g[..., 2:4] / 2
        wh = (torch.minimum(hi[:, :, None], hi[:, None]) - torch.maximum(lo[:, :, None], lo[:, None])).clamp(min=0)
        a = (g[..., 2] * g[..., 3]).clamp(min=1e-8); k = (wh.prod(-1) ** 2 / (a[:, :, None] * a[:, None])).clamp(0, 1)
        l = torch.where(k > 1 - 1e-4, torch.full_like(k, NEG), torch.log((1 - k).clamp(min=1e-4)))
        return F.pad(l, (1, 0, 1, 0))

    def born_logp(self, phi, nm, null_first=True):
        """[..., M, d] -> [..., M, V] log p(w | site) (Born vocabulary measurement); site 0 = null emits p0 when null_first."""
        if self.proper: lp = self.fail_logp(phi, nm)[0]
        else:
            E = F.normalize(getattr(self, f'E_{nm}'), dim=-1)
            born = (self.reg(phi, nm) @ E.t()).pow(2)
            lp = getattr(self, f'lp0_{nm}') + getattr(self, f'b_{nm}') + torch.log(self.lam + (1 - self.lam) * self.d * born)
            lp = torch.log_softmax(lp, -1)
        if null_first: lp = torch.cat([getattr(self, f'lp0_{nm}').expand_as(lp[..., :1, :]), lp[..., 1:, :]], -2)
        return lp

    def head_operator(self, nm):
        """S = sum_w M_w, M_w = p0(w) e^{b_w} [lam I + (1 - lam) d |e_w><e_w|], and log L with L >= its largest eigenvalue"""
        E = F.normalize(getattr(self, f'E_{nm}'), dim=-1); a = (getattr(self, f'lp0_{nm}') + getattr(self, f'b_{nm}')).exp()
        S = (1 - self.lam) * self.d * (E.t() * a) @ E + self.lam * a.sum() * torch.eye(self.d, device=E.device)
        return S, log_top(S)

    def fail_logp(self, phi, nm):
        """proper word head on unit states phi [..., d]: p(w | phi) = <phi|M_w|phi> / L + (1 - z) p0(w), z = <phi|S|phi> / L = probability that the read succeeds.
        The words sum to 1 by construction (z is summed from the same terms).  -> log p [..., V], z [...]"""
        E = F.normalize(getattr(self, f'E_{nm}'), dim=-1); lp0 = getattr(self, f'lp0_{nm}')
        read = lp0 + getattr(self, f'b_{nm}') + torch.log(self.lam + (1 - self.lam) * self.d * (phi @ E.t()).pow(2)) - self.head_operator(nm)[1]
        z = read.exp().sum(-1, keepdim=True).clamp(max=1 - 1e-6)
        return torch.logaddexp(read, torch.log1p(-z) + lp0), z.squeeze(-1)

    @torch.no_grad()
    def success(self, S, rows, dev, bs=256):
        """success probability z of each word head over the whole-photo and box sites of the photos `rows` -> {head: (mean, smallest)}"""
        z = collections.defaultdict(list)
        for r in rows.split(bs):
            st = self.image_state(S, r, dev); phi = st['phi'][:, 1:][st['valid'][:, 1:]]
            for nm in 'nmt': z[nm].append(self.fail_logp(phi, nm)[1])
        return {nm: (torch.cat(v).mean().item(), torch.cat(v).min().item()) for nm, v in z.items()}

    def eta(self, phi, tok, A=None, U=None, sg=None):
        """role potential of each frame's predicate at each site: phi [P, M, d], tok [P, F, T] -> [P, F, M]."""
        A = self.A if A is None else A; U = self.U if U is None else U; sg = self.sg if sg is None else sg
        base = torch.einsum('pmd,de,pme->pm', phi, A, phi)[:, None]
        tm = (tok >= 0).float(); tk = tok.clamp(min=0)
        u = U[tk]                                                                                        # [P,F,T,r,d]
        q = torch.einsum('pftrd,pmd->pftrm', u, phi).pow(2) * sg[tk][..., None]
        return base + (q.sum(3) * tm[..., None]).sum(2)

    def tables(self, phi, null_first=True):
        """per-image word tables from site states phi [I, M, d]: noun/modifier log p [I, M, V], frame-token log p [I, M, M, Vt]
        (symmetric pair head; arm verb: direction-aware token softmax)."""
        T = {'n': self.born_logp(phi, 'n', null_first), 'm': self.born_logp(phi, 'm', null_first)}
        if self.words:   # photo factor of a modifier at a site and its normaliser for every noun (linear in the Born probabilities)
            r = self.b_m.exp() * (self.lam + (1 - self.lam) * self.d * (phi @ F.normalize(self.E_m, dim=-1).t()).pow(2)); T['gm'], T['zm'] = r.log(), (r @ self.wp.mod.exp().t()).log()     # [I, M, Vm], [I, M, Vn]
        if self.proper:   # the subject or the object site, each with probability 1/2, chooses the predicate word
            l = self.born_logp(phi, 't', False); T['t'] = torch.logaddexp(l[:, :, None], l[:, None]) - math.log(2); return T
        born = (self.reg(phi, 't') @ F.normalize(self.E_t, dim=-1).t()).pow(2)
        if self.grid == 'win':   # pair head without the M x M x V table: the normaliser is linear in the two sites, sum_t w_t (lam + (1 - lam) d (b_a + b_b) / 2)
            w = (self.lp0_t + self.b_t).exp(); T['bt'], T['zt'] = born, self.lam * w.sum() / 2 + (1 - self.lam) * self.d * .5 * (born @ w); return T
        pair = .5 * (born[:, :, None] + born[:, None, :])
        lg = self.lp0_t + self.b_t + torch.log(self.lam + (1 - self.lam) * self.d * pair)
        if self.arm == 'verb':
            q = torch.einsum('trd,imd->imtr', self.U, phi).pow(2)
            et = (q * self.sg[None, None]).sum(-1) + torch.einsum('imd,de,ime->im', phi, self.A, phi)[..., None]   # [I, M, Vt]
            lg = lg + et[:, :, None] - et[:, None, :]
        T['t'] = torch.log_softmax(lg, -1)
        return T

    def loglik(self, st, cap, img_of, extra=None, return_logZ=False, lw=None):
        """st: image state (tensors [I, ...]); cap: caption tensors [P, ...]; img_of: [P] image row of each caption -> log p(c | i) [P].
        lw [P, M]: log probability that each site survives the partial trace onto the caption's region (region_logw); None = whole image."""
        n, m, fr, tok, pl = cap
        P = n.shape[0]; dev = n.device
        nn_, mm_, tk = n.clamp(min=0), m.clamp(min=0), tok.clamp(min=0)
        if self.arm == 'blind':   # sites = the caption's own noun embeddings (site k <-> noun k); no image
            phi = F.normalize(self.wemb(nn_), dim=-1)                                                   # [P, K+1, d]
            M = K + 1; eye = torch.eye(M, dtype=torch.bool, device=dev)[None].expand(P, -1, -1)
            U = torch.where(eye, (self.lp0_n[nn_] * (n >= 0))[..., None], torch.full((P, M, M), NEG, device=dev))
            T = self.tables(phi, null_first=False); io = torch.arange(P, device=dev)
        else:
            phi = st['phi'][img_of]; M = phi.shape[1]; lpi = st['logpi'][img_of]
            if lw is not None: lpi = torch.log_softmax((lpi + lw).masked_fill(~st['valid'][img_of], NEG), -1)
            T = st['T'] if 'T' in st else self.tables(st['phi']); io = img_of
            Tn = T['n'].permute(0, 2, 1)                                                                  # [I, Vn, M]
            U = lpi[:, None, :] + Tn[io[:, None], nn_]                                    # [P, K+1, M]
            if self.arm == 'ctx':   # nouns of frames also see the frame's predicate tokens (text side channel)
                c = (self.ct[tk] * (tok >= 0).float()[..., None]).sum(2)                                   # [P, F+1, 16]
                ctxk = torch.zeros(P, K + 1, 16, device=dev)
                ctxk.scatter_add_(1, fr[..., 0:1].expand(-1, -1, 16), c); ctxk.scatter_add_(1, fr[..., 1:2].expand(-1, -1, 16), c)
                sh = ctxk @ self.cn.t()                                                                   # [P, K+1, Vn]
                logZ = torch.logsumexp(T['n'][io][:, None, :, :] + sh[:, :, None, :], -1)                 # [P, K+1, M]
                U = U + torch.gather(sh, 2, nn_[..., None]) - logZ
            U = U.masked_fill(~st['valid'][img_of][:, None, :], NEG)
        # modifiers on the noun's site
        Tm = T['m'].permute(0, 2, 1)                                                                      # [I, Vm, M]
        lm = Tm[io[:, None, None], mm_]                                                                   # [P, K+1, MM, M]
        if self.words:
            ph = T['gm'].permute(0, 2, 1)[io[:, None, None], mm_] - T['zm'].permute(0, 2, 1)[io[:, None], nn_][:, :, None]; ph = torch.cat([torch.zeros_like(ph[..., :1]), ph[..., 1:]], -1)      # null: the words alone
            lw_m = self.wp.mod[nn_[..., None], mm_]; lm = ph if self.photo_only else ph + lw_m[..., None]
            lr = self.wp.role(nn_.gather(1, fr[..., 0].clamp(max=K)), nn_.gather(1, fr[..., 1].clamp(max=K)), tok) * (tok[:, :, 0] >= 0)                                               # [P, F+1]
        U = U + (lm * (m >= 0).float()[..., None]).sum(2)
        if self.arm == 'ggp':   # modifier text factor: p(m | site, noun word) ~ p_img(m | site) exp(sh(noun, m)), normalised per (site, noun)
            sh = self.mtn(nn_) @ self.mtm.t()                                                             # [P, K+1, Vm]
            logZ = torch.logsumexp(T['m'][io][:, None, :, :] + sh[:, :, None, :], -1)                    # [P, K+1, M]
            nm_ = (m >= 0).float()
            U = U + (torch.gather(sh, 2, mm_) * nm_).sum(-1, keepdim=True) - nm_.sum(-1, keepdim=True) * logZ
        if extra is not None: U = U + extra                                                             # (diagnostics: d logp / d extra = site posterior)
        pad = (n < 0)
        U = torch.where(pad[..., None], torch.cat([torch.zeros(P, K + 1, 1, device=dev), torch.full((P, K + 1, M - 1), NEG, device=dev)], -1), U)
        if self.grid == 'win': return self.sum_topk(U, T, st, io, fr, tok, tk, pl)
        # frame factors E [P, F+1, M, M] (subject site, object site)
        Tt = T['t'].permute(0, 3, 1, 2)                                                                   # [I, Vt, M, M]
        Et = (Tt[io[:, None, None], tk] * (tok >= 0).float()[..., None, None]).sum(2)                    # [P, F+1, M, M]
        if self.arm == 'verb':
            E = Et
        elif self.arm == 'bil':
            tm = (tok >= 0).float()
            a = torch.einsum('pftrd,pmd->pftrm', self.U[tk], phi); b = torch.einsum('pftrd,pmd->pftrm', self.Wb[tk], phi)
            delta = torch.einsum('pftr,pftrj,pftrl->pfjl', self.sg[tk] * tm[..., None], a, b); delta = delta - delta.transpose(2, 3)
            delta = delta + torch.einsum('pjd,de,ple->pjl', phi, self.A - self.A.t(), phi)[:, None]
            E = Et + F.logsigmoid(delta)
        else:
            e = self.eta(st['chi'][img_of] if self.geo else phi, tok)                                                                        # [P, F+1, M]
            dl = e[:, :, :, None] - e[:, :, None, :]
            if self.arm == 'ggp':   # + text role potential of the frame's subject / object noun words
                et = self.eta(F.normalize(self.wt(nn_), dim=-1), tok, self.At, self.Ut, self.sgt)       # [P, F+1, K+1]
                ts = torch.gather(et, 2, fr[..., 0:1].clamp(max=K)); to = torch.gather(et, 2, fr[..., 1:2].clamp(max=K))
                dl = dl + (ts - to)[..., None]
            if self.names == 'content': lo = (torch.arange(M, device=dev) >= 2).float(); dl = dl * lo[:, None] * lo[None]     # null and whole photo have no position: no evidence about direction
            if self.words: E = Et + F.logsigmoid(dl + lr[..., None, None]) - (F.logsigmoid(lr)[..., None, None] if self.photo_only else 0.)
            elif self.proper: E = Et + torch.logaddexp(F.logsigmoid(e)[..., None], F.logsigmoid(-e)[:, :, None]) - math.log(2)   # [sigmoid(eta_s) + sigmoid(-eta_o)] / 2: a two-outcome measurement
            else: E = Et + F.logsigmoid(dl)
        fm = (tok[:, :, 0] >= 0)
        E = torch.where(fm[..., None, None], E, torch.zeros_like(E))
        if self.excl and self.arm != 'blind':
            X = torch.where(fm[..., None, None], st['lx'][img_of][:, None], torch.zeros_like(E)); E = E + X
            U0 = torch.where(pad[..., None], U, lpi[:, None, :].masked_fill(~st['valid'][img_of][:, None, :], NEG).expand_as(U))
            logZ = self.sumprod(U0, X, pl)                                                               # log success probability of the pointer filter
            if return_logZ: return self.sumprod(U, E, pl) - logZ, logZ
            return self.sumprod(U, E, pl) - logZ
        return self.sumprod(U, E, pl)

    def sum_topk(self, U, T, st, io, fr, tok, tk, pl):
        """the same sum over assignments with every framed noun restricted to its k best sites (a lower bound of log p(c|i); exact at k = M); nouns without a frame are summed over all sites."""
        P, N, M = U.shape; k = min(self.topk, M); fm = tok[:, :, 0] >= 0; ar = torch.arange(P, device=U.device)
        Uk, ix = U.topk(k, -1); hit = torch.zeros(P, N, dtype=torch.long, device=U.device).scatter_add_(1, fr.flatten(1), fm[..., None].expand(-1, -1, 2).long().flatten(1)) > 0
        Uk = torch.where(hit[..., None], Uk, torch.cat([torch.logsumexp(U, -1, keepdim=True), torch.full((P, N, k - 1), NEG, device=U.device)], -1))
        sa, sb = ix.gather(1, fr[..., 0:1].expand(-1, -1, k)), ix.gather(1, fr[..., 1:2].expand(-1, -1, k))                    # [P, F+1, k] sites of the subject / object noun
        i3, i2 = io[:, None, None, None], io[:, None, None]; tm = (tok >= 0).float(); ba, bb = T['bt'][i3, sa[..., None], tk[:, :, None]], T['bt'][i3, sb[..., None], tk[:, :, None]]   # [P, F+1, k, T]
        lg = (self.lp0_t + self.b_t)[tk][:, :, None, None] + torch.log(self.lam + (1 - self.lam) * self.d * .5 * (ba[:, :, :, None] + bb[:, :, None])) - torch.log(T['zt'][i2, sa][:, :, :, None] + T['zt'][i2, sb][:, :, None])[..., None]
        e = self.eta((st['chi'] if self.geo else st['phi'])[io], tok); E = (lg * tm[:, :, None, None]).sum(-1) + F.logsigmoid((e.gather(2, sa)[:, :, :, None] - e.gather(2, sb)[:, :, None]) * (((sa >= 2)[:, :, :, None] & (sb >= 2)[:, :, None]) if self.names == 'content' else 1.))
        return self.sumprod(Uk, torch.where(fm[..., None, None], E, torch.zeros_like(E)), pl)

    @staticmethod
    def region_logw(box, R):
        """reduced scene.  Site j carries its region state |A_j>; projecting the position register on region R keeps it with probability <A_j|P_R|A_j> = |A_j n R| / |A_j|.
        The whole-picture site keeps |R|, the null site (no region) is unaffected.  box [P, NOBJ, 4], R [P, 4], image fractions -> log weights [P, 2 + NOBJ]"""
        A = torch.cat([torch.tensor([0., 0., 1., 1.], device=box.device).expand(len(box), 1, 4), box.clamp(0, 1)], 1)
        wh = (torch.minimum(A[..., 2:], R[:, None, 2:]) - torch.maximum(A[..., :2], R[:, None, :2])).clamp(min=0)
        w = wh.prod(-1) / (A[..., 2:] - A[..., :2]).clamp(min=1e-6).prod(-1); w = w.clamp(0, 1)
        return F.pad(torch.where(w < 1e-3, torch.full_like(w, NEG), torch.log(w.clamp(min=1e-3))), (1, 0))

    def sumprod(self, U, E, pl):
        """exact log-sum over assignments: node factors U [P, K+1, M], frame factors E [P, F+1, M, M], elimination plan pl"""
        P, _, M = U.shape; dev = U.device
        B = U; ar = torch.arange(K + 1, device=dev)[None]
        done = torch.cat([torch.zeros(P, 1, device=dev), torch.full((P, M - 1), NEG, device=dev)], -1)
        for s_ in range(FF):
            c, p, f, cs = pl[:, s_, 0], pl[:, s_, 1], pl[:, s_, 2], pl[:, s_, 3].bool()
            real = (f < FF)
            bc = B.gather(1, c[:, None, None].expand(-1, 1, M)).squeeze(1)                               # [P, M]
            Ef = E.gather(1, f[:, None, None, None].expand(-1, 1, M, M)).squeeze(1)                       # [P, M, M]
            Ef = torch.where(cs[:, None, None], Ef, Ef.transpose(1, 2))                                   # rows = child site
            msg = torch.logsumexp(bc[:, :, None] + Ef, 1)                                                  # [P, M] over parent site
            msg = torch.where(real[:, None], msg, torch.zeros_like(msg))
            B = B.scatter_add(1, p[:, None, None].expand(-1, 1, M), msg[:, None])
            B = torch.where((real[:, None] & (ar == c[:, None]))[..., None], done[:, None], B)
        return torch.logsumexp(B, -1).sum(-1)


# ----------------------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='gg'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--nobj', type=int, default=12); ap.add_argument('--noglobal', action='store_true'); ap.add_argument('--excl', action='store_true'); ap.add_argument('--geo', action='store_true')
    ap.add_argument('--grid', default='', choices=['', 'det', 'win', 'crop', 'both']); ap.add_argument('--topk', type=int, default=32); ap.add_argument('--names', default='pos', choices=['pos', 'content'])
    ap.add_argument('--words', action='store_true'); ap.add_argument('--proper', default='', choices=['', 'fail']); ap.add_argument('--mreg', default='', choices=['', 'photo'])      # word heads: '' post-selected | 'fail' total probability 1, a failed read emits p0
    ap.add_argument('--regions', default='none', choices=['none', 'whole', 'reduced'])      # VG region text: scored on the whole image | on the reduced scene
    ap.add_argument('--d', type=int, default=32); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--eval_only', action='store_true')
    a = ap.parse_args()
    global NOBJ; NOBJ = a.nobj
    torch.manual_seed(a.seed); random.seed(a.seed); dev = 'cuda'
    os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/log.txt', 'a')
    def say(*x):
        s = ' '.join(str(y) for y in x); print(s, flush=True); log.write(s + '\n'); log.flush()
    say('args', vars(a))
    st = pickle.load(open(ST, 'rb'))
    tr_df = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); va_df = pickle.load(open(D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
    excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json')))
    cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss:
            cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    V = {'n': Vocab(cn, 3000), 'm': Vocab(cm, 2000), 't': Vocab(ct, 2000)}
    # images
    Str, Sev = load_sites('train', a.grid), load_sites('eval', a.grid)
    imtr = torch.load(D + 'react/img_coco_train2017.pt', weights_only=False)
    def rows(df, ss, keep_excl=False):
        caps, img = [], []
        for iid, s5 in zip(df['image_id'], ss):
            if (int(iid) in excl and not keep_excl) or int(iid) not in imtr: continue
            for s in s5: caps.append(s); img.append(int(imtr[int(iid)].item()))
        return caps, torch.tensor(img)
    trc, tri = rows(tr_df, st['train']); vac, vai = rows(va_df, st['val'])
    say(f'train captions {len(trc)} (images excluded for ARO overlap: {len(excl)}), val {len(vac)}; vocab n/m/t {len(V["n"])}/{len(V["m"])}/{len(V["t"])}')
    if a.smoke: trc, tri = trc[:20000], tri[:20000]; vac, vai = vac[:2000], vai[:2000]
    TR = encode_all(trc, V); VA = encode_all(vac, V)
    model = GG(V, a.arm, d=a.d, noglobal=a.noglobal, excl=a.excl, geo=a.geo, grid=a.grid, topk=a.topk, names=a.names, words=a.words, proper=a.proper, mreg=a.mreg)
    if a.words: model.wp.load_state_dict(torch.load('out/gg/prior.pt'))
    model.to(dev); assert not (a.grid in ('crop', 'both') and a.names == 'content'); assert a.names == 'pos' or a.geo; assert not (a.grid and a.names == 'content') or model.cell.abs().sum() > 0; assert not a.grid or (a.arm == 'gg' and not a.excl and a.regions != 'reduced')
    say('params', sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    if a.regions != 'none':
        rg = pickle.load(open(f'out/gg/reg/regions{V2}.pkl', 'rb'))
        if a.smoke: few = set(tri.tolist()); rg = [x for x in rg if x[0] in few]
        RC = encode_all([x[1] for x in rg], V); RB = torch.tensor([x[2] for x in rg]); wh = torch.load('out/gg/reg/imsize.pt', weights_only=False)     # [I, 2] pixel sizes
        SB = Str['box'] / wh[:, None].repeat(1, 1, 2).clamp(min=1); rgroups = collections.defaultdict(list)
        for ci, x in enumerate(rg): rgroups[x[0]].append(ci)
        say(f'region captions {len(rg)} on {len(rgroups)} images, scored on the ' + ('whole image' if a.regions == 'whole' else 'reduced scene'))

    def batch_ll(S, cap, img, grad):
        u, inv = torch.unique(img, return_inverse=True)
        stt = model.image_state(S, u, dev)
        return model.loglik(stt, [c.to(dev) for c in cap], inv.to(dev))

    def evaluate_ll(S, CAP, IMG, bs=256):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(IMG), bs):
                out.append(batch_ll(S, [c[i:i + bs] for c in CAP], IMG[i:i + bs], False).cpu())
        model.train(); return torch.cat(out)

    # derived val swaps (eval only): role swaps of the first frame, modifier swaps between two modified nouns
    def derive(lst):
        rs, ms = [], []
        for i, s in enumerate(lst):
            if s['frames']:
                a_, p_, c_ = s['frames'][0]
                if s['nouns'][a_] != s['nouns'][c_]:
                    q = dict(s); q['frames'] = [(c_, p_, a_)] + list(s['frames'][1:]); rs.append((i, q))
            mk = [k for k, mm in enumerate(s['mods'][:K]) if mm]
            if len(mk) >= 2 and s['mods'][mk[0]] != s['mods'][mk[1]]:
                q = dict(s); q['mods'] = [list(x) for x in s['mods']]; q['mods'][mk[0]], q['mods'][mk[1]] = s['mods'][mk[1]], s['mods'][mk[0]]; ms.append((i, q))
        return rs, ms
    vr, vm = derive(vac)
    def swap_acc(pairs, lst, img, S):
        if not pairs: return float('nan')
        P = encode_all([lst[i] for i, _ in pairs], V); N = encode_all([q for _, q in pairs], V); I = img[[i for i, _ in pairs]]
        lp, ln = evaluate_ll(S, P, I), evaluate_ll(S, N, I)
        return (lp > ln).float().mean().item()

    best, bestep = -1e9, -1
    if not a.eval_only:
        # batches = all captions of a.bs images (keeps the per-image word tables small)
        groups = collections.defaultdict(list)
        for ci, ii in enumerate(tri.tolist()): groups[ii].append(ci)
        groups = [torch.tensor(v) for v in groups.values()]; nimg = len(groups); step = 0; t0 = time.time()
        ep0 = 0; last = f'{a.out}/last.pt'; keep = a.grid or a.names == 'content' or a.words
        if keep and os.path.exists(last):   # continue after an interruption (pool machines switch to Windows): model, optimiser and best epoch; every epoch has its own seed, so the photo order is the same
            q = torch.load(last, map_location=dev); model.load_state_dict(q['model']); opt.load_state_dict(q['opt']); ep0, best, bestep, step = q['ep'] + 1, q['best'], q['bestep'], q['step']; say(f'RESUMED at epoch {ep0}')
        for ep in range(ep0, a.epochs):
            if keep: torch.manual_seed(1000 * (a.seed + 1) + ep)
            perm = torch.randperm(nimg)
            for i in range(0, nimg, a.bs):
                j = torch.cat([groups[g] for g in perm[i:i + a.bs].tolist()])
                if a.regions == 'none': loss = -batch_ll(Str, [c[j] for c in TR], tri[j], True).mean()
                else:
                    u, inv = torch.unique(tri[j], return_inverse=True); stt = model.image_state(Str, u, dev); stt['T'] = model.tables(stt['phi']); pos = {v: q for q, v in enumerate(u.tolist())}
                    loss = -model.loglik(stt, [c[j].to(dev) for c in TR], inv.to(dev)).mean(); k = [z for v in u.tolist() for z in rgroups.get(v, ())]
                    if k:
                        kt = torch.tensor(k); im = torch.tensor([rg[z][0] for z in k]); lw = GG.region_logw(SB[im].to(dev), RB[kt].to(dev)) if a.regions == 'reduced' else None
                        loss = loss - model.loglik(stt, [c[kt].to(dev) for c in RC], torch.tensor([pos[int(v)] for v in im], device=dev), lw=lw).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step(); step += 1
                if step % 200 == 0: say(f'ep {ep} step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s')
            vll = evaluate_ll(Str, VA, vai).mean().item()
            vrole = swap_acc(vr, vac, vai, Str); vmod = swap_acc(vm, vac, vai, Str)
            say(f'EPOCH {ep} val_ll {vll:.4f} val_role_swap {vrole:.4f} val_mod_swap {vmod:.4f} ({len(vr)}/{len(vm)} pairs) {time.time() - t0:.0f}s')
            if a.proper: say('   success z, mean / smallest over validation sites: ' + ' | '.join(f'{nm} {m_:.3f} / {lo:.4f}' for nm, (m_, lo) in model.success(Str, vai.unique(), dev).items()))
            if vll > best: best, bestep = vll, ep; torch.save(model.state_dict(), f'{a.out}/best.pt')
            if keep: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), ep=ep, best=best, bestep=bestep, step=step), last + '.tmp'); os.replace(last + '.tmp', last)
        say(f'best epoch {bestep} val_ll {best:.4f}')
    model.load_state_dict(torch.load(f'{a.out}/best.pt', map_location=dev))
    res = {'arm': a.arm, 'seed': a.seed, 'best_epoch': bestep, 'val_ll': best,
           'val_role_swap': swap_acc(vr, vac, vai, Str), 'val_mod_swap': swap_acc(vm, vac, vai, Str)}
    res.update(run_tests(model, V, st, Sev, Str, tri, evaluate_ll, encode_all, say, a.smoke))
    json.dump(res, open(f'{a.out}/results.json', 'w'), indent=1)
    say('RESULTS', json.dumps(res))


def run_tests(model, V, st, Sev, Str, tri, evaluate_ll, encode_all, say, smoke):
    import pickle as pk
    res = {}
    def img_rows(mapfile, keys):
        m = torch.load(mapfile, weights_only=False)
        return torch.tensor([int(m[int(k)].item()) if int(k) in m else -1 for k in keys])
    excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json')))
    vg = None
    # text choice (pos vs swapped caption, same image)
    for name, f, icol in (('svo_swap_full', 'svo-probes/processed/swap_full.pkl', 'pos_image_id'), ('svo_swap95', 'svo-probes/processed/swap.pkl', 'pos_image_id'),
                          ('aro_rel', 'aro/processed/test_rel.pkl', 'image_id'), ('aro_att', 'aro/processed/test_att.pkl', 'image_id')):
        df = pk.load(open(D + f, 'rb'))
        I = img_rows(D + ('react/img_svo.pt' if name.startswith('svo') else 'react/img_aro.pt'), df[icol])
        ok = I >= 0
        P = encode_all(st[name]['pos'], V); N = encode_all(st[name]['neg'], V)
        sel = ok.nonzero().squeeze(1)
        lp = evaluate_ll(Sev, [c[sel] for c in P], I[sel]); ln = evaluate_ll(Sev, [c[sel] for c in N], I[sel])
        win = (lp > ln).float(); tie = (lp == ln).float()
        r = {'acc': win.mean().item(), 'ties': tie.mean().item(), 'n': len(sel), 'missing_img': int((~ok).sum())}
        if name.startswith('aro'):
            if vg is None:
                vg = {int(x['image_id']): int(x['coco_id']) for x in json.load(open(D + 'vg/raw/image_data.json')) if x.get('coco_id')}
            clean = torch.tensor([vg.get(int(k), -1) not in excl for k in df[icol]])[sel]
            r['acc_clean'] = win[clean].mean().item(); r['n_clean'] = int(clean.sum())
        res[name] = r; say(name, r)
    # SVO image choice (std): caption vs positive / negative image
    df = pk.load(open(D + 'svo-probes/processed/test.pkl', 'rb'))
    Ip = img_rows(D + 'react/img_svo.pt', df['pos_image_id']); In = img_rows(D + 'react/img_svo.pt', df['neg_image_id'])
    sel = ((Ip >= 0) & (In >= 0)).nonzero().squeeze(1); C = encode_all(st['svo_test']['pos'], V); C = [c[sel] for c in C]
    lp, ln = evaluate_ll(Sev, C, Ip[sel]), evaluate_ll(Sev, C, In[sel])
    res['svo_std'] = {'acc': (lp > ln).float().mean().item(), 'ties': (lp == ln).float().mean().item(), 'n': len(sel)}
    for kind in ('subj_neg', 'verb_neg', 'obj_neg'):
        mk = torch.tensor(df[kind].values.astype(bool))[sel]
        res['svo_std'][kind] = (lp > ln)[mk].float().mean().item()
    say('svo_std', res['svo_std'])
    # COCO5k retrieval: t2i by log p(c|i); i2t by PMI log p(c|i) - log mean_bank p(c|i'), bank = 1000 training images
    if model.arm not in ('blind', 'ctx', 'ggp'):
        res['coco5k'] = coco5k(model, V, st, Sev, Str, tri, encode_all, say, smoke)
    return res


def coco5k(model, V, st, Sev, Str, tri, encode_all, say, smoke):
    dev = 'cuda'
    df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb'))
    m = torch.load(D + 'react/img_coco_val2017.pt', weights_only=False)
    img = torch.tensor([int(m[int(k)].item()) for k in df['image_id']])
    caps, cimg = [], []
    for i, ss in enumerate(st['coco5k']):
        for s in ss: caps.append(s); cimg.append(i)
    if smoke: img = img[:200]; keep = [j for j, c in enumerate(cimg) if c < 200]; caps = [caps[j] for j in keep]; cimg = [cimg[j] for j in keep]
    C = encode_all(caps, V); cimg = torch.tensor(cimg); nI, nC = len(img), len(caps)
    def cross(S, rows_, ib=32, cb=512):
        out = torch.zeros(len(rows_), nC)
        model.eval()
        with torch.no_grad():
            for i in range(0, len(rows_), ib):
                stt = model.image_state(S, rows_[i:i + ib], dev); stt['T'] = model.tables(stt['phi']); ni = min(ib, len(rows_) - i)
                for j in range(0, nC, cb):
                    cap = [c[j:j + cb].to(dev) for c in C]; nc = cap[0].shape[0]
                    capx = [c.repeat(ni, *([1] * (c.dim() - 1))) for c in cap]
                    io = torch.arange(ni, device=dev).repeat_interleave(nc)
                    out[i:i + ni, j:j + nc] = model.loglik(stt, capx, io).reshape(ni, nc).cpu()
        return out
    t0 = time.time()
    L = cross(Sev, img)                                                                                  # [nI, nC]
    g = torch.Generator().manual_seed(0); bank = tri.unique()[torch.randperm(len(tri.unique()), generator=g)[:200 if smoke else 1000]]
    Lb = cross(Str, bank); prior = torch.logsumexp(Lb, 0) - math.log(len(bank))
    pmi = L - prior[None]
    def recall(S, gt_of_query, axis):
        # axis 0: t2i (rank images per caption), 1: i2t (rank captions per image)
        out = {}
        if axis == 0:
            rk = (S > S[cimg, torch.arange(nC)][None]).sum(0) + .5 * ((S == S[cimg, torch.arange(nC)][None]).sum(0) - 1)
        else:
            gt = torch.full((nI, nC), False); gt[cimg, torch.arange(nC)] = True
            best_gt = torch.where(gt, S, torch.full_like(S, -1e30)).max(1).values
            rk = (S > best_gt[:, None]).sum(1).float()
        for k in (1, 5, 10): out[f'R@{k}'] = (rk < k).float().mean().item() * 100
        return out
    r = {'t2i': recall(L, None, 0), 'i2t_pmi': recall(pmi, None, 1), 'i2t_raw': recall(L, None, 1)}
    r['rsum'] = sum(r['t2i'].values()) + sum(r['i2t_pmi'].values()); r['secs'] = time.time() - t0
    say('coco5k', r)
    return r


if __name__ == '__main__':
    main()
