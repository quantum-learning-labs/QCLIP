"""Shared by vgx_form.py and vgx_phr.py: log p(caption | photo) of C256 for every photo-caption pair, optionally with one extra measurement per noun phrase, and with the joint sum over assignments replaced by separate pointers."""
import math, torch, torch.nn as nn, torch.nn.functional as F
def grid_ll(G, m, x, cap, extra=None, indep=False, rel=None):
    """extra [I, C, K+1, M]: added to every noun's site weights.  indep: every noun points on its own, w_k = softmax(U_k); a relation is read at the two separate pointers.  Equal to the joint sum if no noun is in two relations"""
    dev, NEG = x['phi'].device, G.NEG; n, md, fr, tok, pl = cap; phi, lpi, ok = x['phi'], x['logpi'], x['valid']; I, M, C = len(phi), phi.shape[1], len(n); T = x.get('lp') or {h: m.born_logp(phi, h) for h in 'nm'}
    U = lpi[:, None, None] + T['n'][:, :, n.clamp(min=0)].permute(0, 2, 3, 1); U = U.masked_fill(~ok[:, None, None], NEG) + (T['m'][:, :, md.clamp(min=0)] * (md >= 0)).sum(-1).permute(0, 2, 3, 1); U = U if extra is None else U + extra; pad = torch.full((M,), NEG, device=dev); pad[0] = 0; U = torch.where((n < 0)[None, :, :, None], pad, U)
    q, ix = torch.unique(tok.flatten(0, 1), dim=0, return_inverse=True); ix = ix.view(tok.shape[:2]); on = (q >= 0).float(); b = (phi @ F.normalize(m.E_t, dim=-1).t()).pow(2); w = (m.lp0_t + m.b_t).exp(); z = m.lam * w.sum() / 2 + (1 - m.lam) * m.d * .5 * (b @ w); z = (z[:, :, None] + z[:, None]).log()
    bq = b[:, :, q.clamp(min=0)]; tw = (m.lp0_t + m.b_t)[q.clamp(min=0)]; E = ((tw + torch.log(m.lam + (1 - m.lam) * m.d * .5 * (bq[:, :, None] + bq[:, None])) - z[..., None, None]) * on).sum(-1); e = m.eta(x['chi'], q[None].expand(I, -1, -1)); E = E.permute(0, 3, 1, 2) + F.logsigmoid(e[..., None] - e[:, :, None]); E = torch.where((q[:, 0] >= 0)[None, :, None, None], E, torch.zeros_like(E))
    if rel is not None: E = torch.where((q[:, 0] >= 0)[None, :, None, None], rel[:, None], torch.zeros_like(E))      # [I, M, M]: one given log factor for every relation
    U, E = U.flatten(0, 1), E[:, ix].flatten(0, 1)
    if not indep: return m.sumprod(U, E, pl.repeat(I, 1, 1)).view(I, C)
    Z = torch.logsumexp(U, -1); w = U - Z[..., None]; f = fr.repeat(I, 1, 1); a, b = (w.gather(1, f[..., j, None].expand(-1, -1, M)) for j in (0, 1)); r = torch.logsumexp((a[..., None] + b[:, :, None] + E).flatten(2), -1); return (Z.sum(-1) + r.masked_fill((tok[:, :, 0] < 0).repeat(I, 1), 0.).sum(-1)).view(I, C)
class Phrase(nn.Module):
    """one more measurement per noun phrase, made from CLIP's vector of the whole phrase: weight of site j = (1 - a) + a d <phi_j | t>^2, t a unit vector (a linear map + small network of the CLIP vector).  The null site gives 1.  a starts small: the model starts (almost) as it was"""
    def __init__(s, d=256, w=1024):
        super().__init__(); s.l = nn.Linear(512, d); s.u = nn.Sequential(nn.Linear(512, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.a = nn.Linear(512, 1); nn.init.zeros_(s.a.weight); nn.init.constant_(s.a.bias, -3.); s.off = nn.Linear(512, 1); nn.init.zeros_(s.off.weight); nn.init.zeros_(s.off.bias); s.d = d
    def table(s, phi, z):
        """[I, M, d], CLIP vectors [Q, 512] -> log weight [I, Q, M] and offset [Q]"""
        z = z.float(); t = F.normalize(s.l(z) + s.u(z), dim=-1); a = s.a(z).sigmoid(); g = torch.log((1 - a) + a * s.d * (phi @ t.t()).pow(2).permute(0, 2, 1)); return torch.cat([torch.zeros_like(g[..., :1]), g[..., 1:]], -1), s.off(z)[:, 0]
    def extra(s, phi, z, ph):
        """ph [C, K+1]: row of each noun phrase in z (-1: none) -> [I, C, K+1, M], caption offset [C]"""
        u, ix = torch.unique(ph.clamp(min=0), return_inverse=True); g, o = s.table(phi, z[u]); on = (ph >= 0).float(); return g[:, ix] * on[None, ..., None], (o[ix] * on).sum(-1)
