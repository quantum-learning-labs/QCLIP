"""Step 7D: structural readout. Score of (caption c, image I) = log Z / max(1, n_nouns) with
  Z = E_{a ~ uniform: caption nouns -> objects of I or the empty object} prod_nouns phi(n, a_n) prod_triples psi(r, a_s, a_o)
  log phi(n, j) = <U w_n, o_j> / sqrt(D) (o_j = the image TN's object leaf), log phi(n, empty) = nu
  psi(r, j, j') = 1 + sum_{image edges e: j -> j'} (exp(<V w_r, q_{p_e}>) - 1)   (directed: subject j, object j'; = exp(s) for one edge)
Normalised (v2, 2f7cab8 -> this): the uniform expectation divides each noun's sum by (#objects + 1) and psi = 1 without an edge, so
the score no longer grows with the image's object / edge count (v1: sum over assignments and psi = eps + sum exp(s) >= eps made
log Z increase with every extra object or edge: a graph-size bias the contrastive loss cannot use; gamma shrank to 0.03).
Parallel edges on one ordered pair combine as 1 + sum (e^s - 1) (exact e^{sum s} only for a single edge).
w = the caption words' vectors in the text model (bank row + word_base, gathered as RowAdam leaves). The caption's noun/relation
forest (caption_graph.py) is contracted exactly by leaf-to-root message passing, batched over every image of the batch, with the
sparse image edges scattered in (no dense m x m tensors). relations=False: psi = 1 (noun-object alignment only).
Logit added to the pooled one: gamma * S (gamma learned).

form='pmi' (step 7E): each ordered object pair carries a label l in {none, predicates}; psi(r, j, j') = p(l | r) / pi(l), i.e.
log psi = s(r, l) - log sum_l' pi(l') e^{s(r, l')}, with pi = the label frequencies over ordered object pairs of the graphs and
s(r, none) = <V w_r, q_none>. Then E_pi[psi] = 1: a random object pair is neutral, a matching edge gains and a mismatch (wrong
predicate, reversed edge, or no edge) costs by the same normalisation, so the score has no "more edges is better" direction.
Soft graphs (graph_tn_soft, REACT++): objects are the gated leaves the contraction uses, and the assignment expectation weights
object j by its node gate v_j (empty object weight 1) instead of uniformly. Pairs with the empty object have psi = 1; parallel edges on one ordered pair average their psi.
tie=True: q_p = W_t (m_p - mean m), where m_p is the image TN's own relation modifier (R_p = A diag(m_p) B): the readout's
predicate embedding IS the image generator (no free q_p); gradients of the readout reach m_p.
rel_off (eval): psi = 1 (relations ablated). sc_fn (eval tools): callable(relation words) -> s [T, n_pred + 1] (oracle tests)."""
import math
from collections import defaultdict
import numpy as np, torch, torch.nn as nn
from modules.models.fusion.caption_graph import REGISTRY, MODS, caption_graph


def box_geom(a, b):
    """[*, 4] boxes (x0, y0, x1, y1) -> [*, 9] translation/scale-invariant geometry of b relative to a (as s11/s12 probes)."""
    wa, ha = (a[:, 2] - a[:, 0]).clamp(min=1), (a[:, 3] - a[:, 1]).clamp(min=1); wb, hb = (b[:, 2] - b[:, 0]).clamp(min=1), (b[:, 3] - b[:, 1]).clamp(min=1)
    dx = ((b[:, 0] + b[:, 2]) - (a[:, 0] + a[:, 2])) / 2; dy = ((b[:, 1] + b[:, 3]) - (a[:, 1] + a[:, 3])) / 2
    ix = ((torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp(min=0) * (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp(min=0))
    iou = ix / (wa * ha + wb * hb - ix)
    return torch.stack([dx / wa, dy / ha, dx / wb, dy / hb, torch.log(wb / wa), torch.log(hb / ha), iou, ix / (wa * ha), ix / (wb * hb)], 1).clamp(-10, 10)


class GeoHead(nn.Module):
    """Step 11: noun-blind relation head. A relation word r has a distribution alpha_r = softmax(V_g w_r) over K latent geometric
    relation types; an ordered object pair (a, b) of an image has beta_ab = softmax(MLP(box_geom(box_a, box_b))) over the same
    types, from the two boxes only (no classes, no crops). psi(r, a, b) = alpha_r . beta_ab / alpha_r . mean_pairs(beta): the mean
    of psi over the image's ordered pairs a != b is exactly 1 (no size bias); pairs with the empty object or a == b have psi = 1.
    Channel score G(c, I) = mean over the caption's triples (s, r, o) of log sum_{a, b} pi_s(a) pi_o(b) psi(r, a, b), pi = the
    noun alignment of the structural readout (softmax of its noun unaries over the top-k objects + the empty object).
    Logit: + gamma_g * G. Own term (ml weight): -mean log Psi over the batch's positive (caption, image) triples with pi and the word
    vectors detached, i.e. a positive-only likelihood whose gradient reaches only the head (V_g, MLP): within the paired image the
    aligned pair's geometry must explain the relation word better than the image's other ordered pairs (incl. the reversed one)."""

    def __init__(self, word_dim, K=16, hidden=64, topk=3, gamma=0.1, ml=1.0):
        super().__init__()
        self.K, self.topk, self.ml = int(K), int(topk), float(ml)
        self.Vg = nn.Linear(word_dim, self.K)
        self.mlp = nn.Sequential(nn.Linear(9, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, self.K))
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))
        self.register_buffer('box', torch.zeros(0, 4), persistent=False)   # [n_objects, 4], set by the factory from the graph file


class StructReadout(nn.Module):
    def __init__(self, word_dim, obj_dim, n_pred, rel_dim=32, relations=True, gamma=0.1, form='v2', tie=False, adjectives=False, pos_ml=0.0, geo=None):
        super().__init__()
        # step 11: noun-blind geometric relation head (GeoHead; its own score channel G and positive-only term)
        self._G, self._geo_loss = None, None
        # step 9: positive-only maximum likelihood of p(l | r). On a positive pair, d S / d theta_rel = E_posterior[d log psi] =
        # E_posterior[d log p(l | r)] (pi fixed), so pos_ml * (-mean diag S) with its gradient restricted to the relation
        # parameters is the posterior-weighted (EM-style) likelihood of the image predicate label given the caption relation word.
        self.pos_ml, self._S = float(pos_ml or 0.0), None
        self.adjectives = adjectives   # step 8: noun modifiers ([n, n] words) as unary factors on their noun's object variable
        assert form in ('v2', 'pmi') and (not tie or form == 'pmi')
        self.D, self.relations, self.form, self.tie, self.n_pred = obj_dim, relations, form, tie, n_pred
        self.rel_off, self.sc_fn = False, None
        self.register_buffer('log_prior', torch.full((n_pred + 1,), -math.log(n_pred + 1)), persistent=False)
        if form == 'pmi':
            self.q_none = nn.Parameter(torch.randn(rel_dim) * 0.1)
        if tie:
            self.Wt = nn.Linear(obj_dim, rel_dim, bias=False); nn.init.normal_(self.Wt.weight, std=1.0 / math.sqrt(obj_dim))
        self.U = nn.Linear(word_dim, obj_dim, bias=False); nn.init.normal_(self.U.weight, std=0.1 / math.sqrt(word_dim))
        self.V = nn.Linear(word_dim, rel_dim, bias=False); nn.init.normal_(self.V.weight, std=0.1 / math.sqrt(word_dim))
        self.q = nn.Parameter(torch.randn(n_pred, rel_dim) * 0.1)
        self.log_eps = nn.Parameter(torch.tensor(0.0)); self.nu = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))
        self.text = None; self.image = None   # set by the factory (references, not submodules)
        self.override = {}   # graph row -> (object rows, relations): per-error / graph-choice tools (corrupted graphs)
        self.geo = GeoHead(word_dim, **geo) if geo else None

    def set_prior(self, obj_start, rels, rows):
        """pi over ordered object pairs (j != j') of graph rows `rows`: label 0 = no edge, p + 1 = predicate p."""
        cnt = np.zeros(self.n_pred + 1); pairs = 0
        for r in rows:
            n = obj_start[r + 1] - obj_start[r]; pairs += n * (n - 1)
            lab = defaultdict(set)
            for s_, o_, p_ in rels[r]:
                if s_ != o_: lab[(s_, o_)].add(p_)
            for ps in lab.values():
                for p_ in ps: cnt[p_ + 1] += 1.0 / len(ps)
            cnt[0] += n * (n - 1) - len(lab)
        pi = (cnt + 1e-3) / (cnt + 1e-3).sum()
        self.log_prior.copy_(torch.from_numpy(np.log(pi)).to(self.log_prior))
        return pi, pairs

    def _pred_mods(self):
        # the image TN's relation modifiers m_p ('m:<p>' rows, dense-gradient bank) -> [n_pred, D]; zero rows for unseen predicates
        if not hasattr(self.image, 'engine') or not any(k.startswith('m:') for k in self.image.engine.sym_loc):
            Mh = self.image.m   # soft graphs (graph_tn_soft): relation modifiers are the [n_pred, D] parameter m (U0-R)
            return Mh - Mh.mean(0, keepdim=True)
        eng = self.image.engine
        if not hasattr(self, '_mrows'):
            locs = [eng.sym_loc.get(f'm:{p}') for p in range(self.n_pred)]
            have = [p for p, l in enumerate(locs) if l is not None]
            assert have and len({locs[p][0] for p in have}) == 1
            self._mrows = (locs[have[0]][0], torch.tensor(have), torch.tensor([locs[p][1] for p in have]))
        b, have, rows = self._mrows
        dev = self.q.device
        Mh = eng._bank(b).index_select(0, rows.to(dev))
        Mh = Mh - Mh.mean(0, keepdim=True)
        return torch.zeros(self.n_pred, Mh.shape[1], device=dev, dtype=Mh.dtype).index_copy(0, have.to(dev), Mh)

    def q_eff(self):
        q = self.Wt(self._pred_mods()) if self.tie else self.q
        return torch.cat([self.q_none.unsqueeze(0), q]) if self.form == 'pmi' else q

    def _word_vecs(self, words):
        # words: list of str -> [len, word_dim] word vectors (bank row + word_base); RowAdam leaf in training
        tm = self.text; dev = self.q.device
        rows, have = [], []
        for w in words:
            loc = tm.sym_loc.get('w:' + w)
            have.append(loc is not None); rows.append(loc[1] if loc is not None else 0)
        b = tm._word_bank if tm.word_scale is not None else next(tm.sym_loc['w:' + w][0] for w in words if 'w:' + w in tm.sym_loc)
        uniq, inv = np.unique(np.array(rows, dtype=np.int64), return_inverse=True)
        u = torch.from_numpy(uniq).to(dev)
        if torch.is_grad_enabled():
            leaf = tm._bank(b).detach().index_select(0, u).requires_grad_(); tm._active.append((b, u, leaf))
        else:
            leaf = tm._bank(b).index_select(0, u)
        v = leaf.index_select(0, torch.from_numpy(inv).to(dev)) * torch.tensor(have, device=dev, dtype=leaf.dtype).unsqueeze(1)
        return v + tm.extra['word_base'] if tm.word_scale is not None else v

    def score_matrix(self, captions, img_vecs):
        """captions: list of (einsum, symbols); img_vecs: [B_i, 1] graph rows -> S [B_c, B_i] (before gamma)."""
        return self._contract(captions, img_vecs)

    def _contract(self, captions, img_vecs, cav=False):
        """score_matrix; cav=True also runs the downward pass and returns (S, d) with the cavity quantities of step 8 (see
        LiteralReadout): full node beliefs, noun unaries, modifier terms and, per triple, the pair mass of each image label."""
        dev = self.q.device
        graphs = [REGISTRY.get(id(s)) for _, s in captions]
        rows = img_vecs[:, 0].round().long().tolist(); Bi = len(rows)
        im = self.image
        # images: objects (index 0 = empty), padded to M + 1
        starts = im.obj_start
        objs_of = lambda r: list(self.override[r][0]) if r in self.override else list(range(starts[r], starts[r + 1]))
        rels_of = lambda r: self.override[r][1] if r in self.override else im.rel[r]
        nobj = [len(objs_of(r)) for r in rows]; M = max(nobj) if nobj else 0
        obj_rows = torch.tensor([j for r in rows for j in objs_of(r)], dtype=torch.long, device=dev)
        logw = None
        if hasattr(im, 'struct_objects') and len(obj_rows):   # soft graphs: gated objects, weighted by their node gate v_j
            O, logw = im.struct_objects(rows, obj_rows)
        else:
            O = im._data('x', obj_rows) if len(obj_rows) else torch.zeros(0, self.D, device=dev)
        Opad = torch.zeros(Bi, M, self.D, device=dev); mask = torch.zeros(Bi, M + 1, dtype=torch.bool, device=dev); mask[:, 0] = True
        Wpad = torch.zeros(Bi, M, device=dev) if logw is not None else None
        o = 0
        for i, n in enumerate(nobj):
            Opad[i, :n] = O[o:o + n]; mask[i, 1:n + 1] = True
            if Wpad is not None: Wpad[i, :n] = logw[o:o + n]
            o += n
        # image edges (flat): image index, subject slot, object slot (slots 1..M), predicate
        ei, es, eo, ep, ek = [], [], [], [], []
        for i, r in enumerate(rows):
            rr = [e for e in rels_of(r) if self.form != 'pmi' or e[0] != e[1]]
            mult = defaultdict(int)
            for s_, o_, _ in rr: mult[(s_, o_)] += 1
            for s_, o_, p_ in rr:
                ei.append(i); es.append(s_ + 1); eo.append(o_ + 1); ep.append(p_); ek.append(1.0 / mult[(s_, o_)])
        ei, es, eo, ep = (torch.tensor(x, dtype=torch.long, device=dev) for x in (ei, es, eo, ep))
        ek = torch.tensor(ek, dtype=torch.float32, device=dev)
        rel_on = self.relations and not self.rel_off
        # caption nodes / triples (flat)
        words, node_cap, ncap = [], [], []
        tri = []   # (child node, parent node, relation word index into words, parent_is_subject)
        depth_of, parent_of = {}, {}
        node_off = 0; rel_words = []; cap_off = []; rel_cap = []
        for c, g in enumerate(graphs):
            cap_off.append(node_off)
            if g is None: g = ([], [])
            nouns, triples = g
            n = len(nouns); ncap.append(n)
            for _, w in nouns: words.append(w); node_cap.append(c)
            # forest -> rooted trees (BFS from the lowest index of each component)
            adj = defaultdict(list)
            for s_, r_, o_ in triples: adj[s_].append((o_, r_, True)); adj[o_].append((s_, r_, False))
            seen = set()
            for root in range(n):
                if root in seen: continue
                seen.add(root); depth_of[node_off + root] = 0; frontier = [root]
                while frontier:
                    nxt = []
                    for u in frontier:
                        for v, r_, u_is_subj in adj[u]:
                            if v in seen: continue
                            seen.add(v); depth_of[node_off + v] = depth_of[node_off + u] + 1
                            tri.append((node_off + v, node_off + u, len(rel_words), u_is_subj)); rel_words.append(r_); rel_cap.append(c); nxt.append(v)
                    frontier = nxt
            node_off += n
        N = node_off; Bc = len(graphs)
        if N == 0:
            return (torch.zeros(Bc, Bi, device=dev), None) if cav else torch.zeros(Bc, Bi, device=dev)
        Wn = self._word_vecs(words)   # [N, word_dim]
        logphi = torch.einsum('nd,imd->nim', self.U(Wn), Opad) / math.sqrt(self.D)   # [N, Bi, M]
        logb = torch.cat([self.nu.expand(N, Bi, 1), logphi], dim=2).masked_fill(~mask.unsqueeze(0), float('-inf'))
        if self.geo is not None and not cav:
            self._G, self._geo_loss = self._geo(graphs, cap_off, ncap, logphi, mask, nobj, obj_rows, Bc, Bi, rel_on)
        if Wpad is None:
            logb = logb - torch.log(torch.tensor(nobj, device=dev, dtype=logb.dtype) + 1).view(1, Bi, 1)   # uniform expectation
        else:   # expectation under a ~ (empty: 1, object j: v_j) / (1 + sum_j v_j)
            Wm = Wpad.masked_fill(~mask[:, 1:], float('-inf'))
            norm = torch.logsumexp(torch.cat([torch.zeros(Bi, 1, device=dev), Wm], 1), 1)
            logb = logb + torch.cat([torch.zeros(Bi, 1, device=dev), Wpad], 1).unsqueeze(0) - norm.view(1, Bi, 1)
        mods = [(cap_off[c] + k, w) for c, (_, s_) in enumerate(captions) for k, w in MODS.get(id(s_), []) if k < ncap[c]] if self.adjectives else []
        la = None
        if mods:   # modifier a on noun node n: log factor <U w_a, o_j> / sqrt(D) on objects j >= 1, 0 on the empty object
            Wa = self._word_vecs([w for _, w in mods])
            la = torch.cat([torch.zeros(len(mods), Bi, 1, device=dev), torch.einsum('ad,imd->aim', self.U(Wa), Opad) / math.sqrt(self.D)], 2)
            logb = logb.index_add(0, torch.tensor([n for n, _ in mods], device=dev), la)
        upm = {}   # depth -> (triples, upward log messages), for the downward pass
        if tri and rel_on:
            if self.sc_fn is not None:
                sc = self.sc_fn(rel_words).to(dev)
            else:
                Wr = self._word_vecs(rel_words)
                sc = (self.V(Wr) @ self.q_eff().T).clamp(-20, 20)   # [T, n_pred] (v2) or [T, n_pred + 1] (pmi, col 0 = none)
            if self.form == 'pmi':
                psi = (sc - torch.logsumexp(sc + self.log_prior, dim=1, keepdim=True)).exp()
        maxd = max(depth_of.values()) if depth_of else 0
        byd = defaultdict(list)
        for t in tri: byd[depth_of[t[0]]].append(t)
        for d in range(maxd, 0, -1):   # children at depth d send to parents at depth d - 1
            ts = byd[d]
            if not ts: continue
            ch = torch.tensor([t[0] for t in ts], device=dev); pa = torch.tensor([t[1] for t in ts], device=dev)
            lb = logb.index_select(0, ch)   # [C, Bi, M+1]
            lmax = lb.amax(dim=2, keepdim=True).clamp_min(-1e30)
            pc = (lb - lmax).exp()   # [C, Bi, M+1]
            if rel_on and self.form == 'pmi':
                ri = torch.tensor([t[2] for t in ts], device=dev); subj = torch.tensor([t[3] for t in ts], device=dev)
                tot = pc.sum(dim=2); pn = psi.index_select(0, ri)[:, 0]   # [C, Bi], [C]: psi of a non-edge pair
                msg = (pc[:, :, 0] + pn.unsqueeze(1) * (tot - pc[:, :, 0])).unsqueeze(2).expand(-1, -1, M + 1).clone()
                msg[:, :, 0] = tot   # parent unassigned: psi = 1
                if len(ei):
                    w = (psi.index_select(0, ri)[:, ep + 1] - pn.unsqueeze(1)) * ek.unsqueeze(0)   # [C, E]
                    src = torch.where(subj.unsqueeze(1), eo.unsqueeze(0), es.unsqueeze(0))
                    tgt = torch.where(subj.unsqueeze(1), es.unsqueeze(0), eo.unsqueeze(0))
                    flat = pc.reshape(len(ts), -1)
                    val = w * flat.gather(1, ei.unsqueeze(0) * (M + 1) + src)
                    msg = (msg.reshape(len(ts), -1).scatter_add(1, ei.unsqueeze(0) * (M + 1) + tgt, val)).reshape(len(ts), Bi, M + 1)
                logm = torch.log(msg.clamp_min(1e-30)) + lmax
                if cav: upm[d] = (ts, logm)
                logb = logb.index_add(0, pa, logm.masked_fill(~mask.unsqueeze(0), 0.0))
                continue
            msg = pc.sum(dim=2, keepdim=True).expand(-1, -1, M + 1).clone()   # psi = 1 without an edge
            if rel_on and len(ei):
                ri = torch.tensor([t[2] for t in ts], device=dev); subj = torch.tensor([t[3] for t in ts], device=dev)
                w = sc.index_select(0, ri)[:, ep].exp() - 1   # [C, E]: psi - 1 on each edge
                src = torch.where(subj.unsqueeze(1), eo.unsqueeze(0), es.unsqueeze(0))   # parent is subject: child at the edge's object
                tgt = torch.where(subj.unsqueeze(1), es.unsqueeze(0), eo.unsqueeze(0))
                flat = pc.reshape(len(ts), -1)   # [C, Bi*(M+1)]
                val = w * flat.gather(1, ei.unsqueeze(0) * (M + 1) + src)
                msg = (msg.reshape(len(ts), -1).scatter_add(1, ei.unsqueeze(0) * (M + 1) + tgt, val)).reshape(len(ts), Bi, M + 1)
            elif not rel_on:
                msg = pc.sum(dim=2, keepdim=True).expand(-1, -1, M + 1)
            logm = torch.log(msg.clamp_min(1e-30)) + lmax
            if cav: upm[d] = (ts, logm)
            logb = logb.index_add(0, pa, logm.masked_fill(~mask.unsqueeze(0), 0.0))
        roots = torch.tensor([u for u in range(N) if depth_of[u] == 0], device=dev)
        rootz = torch.logsumexp(logb.index_select(0, roots), dim=2)   # [R, Bi]
        rc = torch.tensor([node_cap[u] for u in roots.tolist()], device=dev)
        logZ = torch.zeros(Bc, Bi, device=dev).index_add(0, rc, rootz)
        S = logZ / torch.tensor(ncap, device=dev, dtype=logZ.dtype).clamp_min(1).unsqueeze(1)
        if not cav:
            return S
        # ---- step 8: downward pass. full[n] = log of the unnormalised marginal of noun n's object (all factors).
        assert self.form == 'pmi' or not rel_on, 'cavities: pmi form or relations off'
        P = self.n_pred; full = logb.clone(); tmass = []
        def kern(p, ri, src, tgt):   # p [C, Bi, M+1] at the sending node -> message at the receiving node (pmi kernel or 1)
            C = p.shape[0]; tot = p.sum(2)
            if not rel_on:
                return tot.unsqueeze(2).expand(-1, -1, M + 1)
            pn = psi.index_select(0, ri)[:, 0]
            msg = (p[:, :, 0] + pn.unsqueeze(1) * (tot - p[:, :, 0])).unsqueeze(2).expand(-1, -1, M + 1).clone(); msg[:, :, 0] = tot
            if len(ei):
                w = (psi.index_select(0, ri)[:, ep + 1] - pn.unsqueeze(1)) * ek.unsqueeze(0)
                val = w * p.reshape(C, -1).gather(1, ei.unsqueeze(0) * (M + 1) + src)
                msg = msg.reshape(C, -1).scatter_add(1, ei.unsqueeze(0) * (M + 1) + tgt, val).reshape(C, Bi, M + 1)
            return msg
        for d in range(1, maxd + 1):
            if d not in upm: continue
            ts, logm = upm[d]
            ch = torch.tensor([t[0] for t in ts], device=dev); pa = torch.tensor([t[1] for t in ts], device=dev)
            ri = torch.tensor([t[2] for t in ts], device=dev); subj = torch.tensor([t[3] for t in ts], device=dev).unsqueeze(1)
            out_u = full.index_select(0, pa) - logm   # parent belief without this child's message
            lo = out_u.amax(dim=2, keepdim=True).clamp_min(-1e30); po = (out_u - lo).exp()
            psl = torch.where(subj, es.unsqueeze(0), eo.unsqueeze(0)) if len(ei) else None   # parent's slot on each edge
            csl = torch.where(subj, eo.unsqueeze(0), es.unsqueeze(0)) if len(ei) else None   # child's slot
            down = kern(po, ri, psl, csl)
            full = full.index_add(0, ch, (torch.log(down.clamp_min(1e-30)) + lo).masked_fill(~mask.unsqueeze(0), 0.0))
            if rel_on:   # pair mass per image label of this triple, without its psi: Z(r') ~ A + sum_l W_l psi_r'(l)
                lc = logb.index_select(0, ch); mc = lc.amax(dim=2, keepdim=True).clamp_min(-1e30); pc = (lc - mc).exp()
                to, tc, po0, pc0 = po.sum(2), pc.sum(2), po[:, :, 0], pc[:, :, 0]
                ne = (to - po0) * (tc - pc0); C = len(ts)
                Wp = torch.zeros(C, Bi * P, device=dev)
                if len(ei):
                    val = ek.unsqueeze(0) * po.reshape(C, -1).gather(1, ei.unsqueeze(0) * (M + 1) + psl) * pc.reshape(C, -1).gather(1, ei.unsqueeze(0) * (M + 1) + csl)
                    Wp = Wp.scatter_add(1, (ei * P + ep).unsqueeze(0).expand(C, -1), val)
                Wp = Wp.reshape(C, Bi, P)
                tmass.append((ri, to * tc - ne, torch.cat([(ne - Wp.sum(2)).clamp_min(0).unsqueeze(2), Wp], 2)))
        unary = torch.cat([self.nu.expand(N, Bi, 1), logphi], dim=2)
        d = {'rel_cap': rel_cap, 'full': full, 'unary': unary, 'nouns': words, 'node_cap': node_cap, 'mods': mods, 'la': la, 'rel_words': rel_words,
             'tmass': tmass, 'Opad': Opad, 'mask': mask, 'Bc': Bc, 'Bi': Bi, 'mod_cap': [node_cap[n] for n, _ in mods]}
        return S, d

    def logits(self, captions, img_vecs):
        S = self.score_matrix(captions, img_vecs); self._S = S
        if self.geo is not None:
            return self.gamma * S + self.geo.gamma * self._G
        return self.gamma * S

    def _geo(self, graphs, cap_off, ncap, logphi, mask, nobj, obj_rows, Bc, Bi, rel_on):
        """GeoHead channel G [Bc, Bi] and (training, square batch) its positive-only loss. See GeoHead."""
        gh = self.geo; dev = logphi.device
        trip = [(cap_off[c] + s_, cap_off[c] + o_, r_, c) for c, g in enumerate(graphs) if g is not None for s_, r_, o_ in g[1] if s_ != o_]
        G = torch.zeros(Bc, Bi, device=dev)
        n_pair = np.array(nobj) * (np.array(nobj) - 1)
        if not trip or not rel_on or n_pair.sum() == 0 or logphi.shape[2] == 0:
            return G, None
        M = logphi.shape[2]
        # ordered pairs a != b of every image (flat), their geometry types beta and the per-image mean
        n = np.array(nobj); offs = np.concatenate([[0], np.cumsum(n)[:-1]])
        pi = np.repeat(np.arange(Bi), n * n); within = np.concatenate([np.arange(k * k) for k in n]) if n.sum() else np.zeros(0, int)
        a = within // np.maximum(n[pi], 1); b = within % np.maximum(n[pi], 1); keep = a != b
        pi, a, b = pi[keep], a[keep], b[keep]
        ga = obj_rows[torch.from_numpy(offs[pi] + a).to(dev)]; gb = obj_rows[torch.from_numpy(offs[pi] + b).to(dev)]
        beta = torch.softmax(gh.mlp(box_geom(gh.box.index_select(0, ga), gh.box.index_select(0, gb))), -1)   # [P, K]
        pit = torch.from_numpy(pi).to(dev)
        bbar = torch.zeros(Bi, gh.K, device=dev).index_add(0, pit, beta) / torch.from_numpy(np.maximum(n_pair, 1)).to(dev, beta.dtype).unsqueeze(1)
        bbar = torch.where(torch.from_numpy(n_pair > 0).to(dev).unsqueeze(1), bbar, torch.full_like(bbar, 1.0 / gh.K))
        PI = torch.full((Bi, M, M), -1, dtype=torch.long, device=dev)
        PI[pit, torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev)] = torch.arange(len(pi), device=dev)
        # noun alignment over the top-k objects + the empty object
        k = min(gh.topk, M)
        lp = logphi.masked_fill(~mask[:, 1:].unsqueeze(0), float('-inf'))
        val, idx = lp.topk(k, dim=2)   # [N, Bi, k]
        lpi = torch.cat([self.nu.expand(val.shape[0], Bi, 1), val], 2)
        ts = torch.tensor([t[0] for t in trip], device=dev); to = torch.tensor([t[1] for t in trip], device=dev)
        tc = torch.tensor([t[3] for t in trip], device=dev)
        Wr = self._word_vecs([t[2] for t in trip])

        def logpsi(ts, to, Wr, lpi, idx, cols=None, detach=False):
            # cols None: all images [T, Bi]; else the paired image of each triple [T, 1]
            if cols is None:
                ls, lo, is_, io = lpi[ts], lpi[to], idx[ts], idx[to]; ii = torch.arange(Bi, device=dev).view(1, Bi, 1, 1)
            else:
                ls = lpi[ts].gather(1, cols.view(-1, 1, 1).expand(-1, 1, lpi.shape[2])); lo = lpi[to].gather(1, cols.view(-1, 1, 1).expand(-1, 1, lpi.shape[2]))
                is_ = idx[ts].gather(1, cols.view(-1, 1, 1).expand(-1, 1, k)); io = idx[to].gather(1, cols.view(-1, 1, 1).expand(-1, 1, k))
                ii = cols.view(-1, 1, 1, 1)
            if detach: ls, lo, Wr = ls.detach(), lo.detach(), Wr.detach()
            ps, po = torch.softmax(ls, 2), torch.softmax(lo, 2)   # [T, B, k+1]
            al = torch.softmax(gh.Vg(Wr), -1)   # [T, K]
            pair = PI[ii, is_.unsqueeze(3), io.unsqueeze(2)]   # [T, B, k, k]
            valid = pair >= 0
            num = torch.einsum('tbxyk,tk->tbxy', beta[pair.clamp_min(0)], al)
            den = (bbar[ii.view(ii.shape[0], ii.shape[1])] * al.unsqueeze(1)).sum(-1)   # [T, B]
            psi = torch.where(valid, num / den.clamp_min(1e-12).unsqueeze(2).unsqueeze(3), torch.ones_like(num))
            Q = torch.ones(psi.shape[0], psi.shape[1], k + 1, k + 1, device=dev, dtype=psi.dtype); Q[:, :, 1:, 1:] = psi
            return torch.log(torch.einsum('tbx,tbxy,tby->tb', ps, Q, po).clamp_min(1e-30))

        lps = logpsi(ts, to, Wr, lpi, idx)   # [T, Bi]
        cnt = torch.zeros(Bc, device=dev).index_add(0, tc, torch.ones(len(trip), device=dev)).clamp_min(1)
        G = G.index_add(0, tc, lps) / cnt.unsqueeze(1)
        loss = None
        if self.training and gh.ml and Bc == Bi:
            loss = -logpsi(ts, to, Wr, lpi, idx, cols=tc, detach=True).mean()
        return G, loss

    def rel_params(self):
        ps = [self.V.weight] + ([self.Wt.weight] if self.tie else [self.q]) + ([self.q_none] if self.form == 'pmi' else [])
        return ps

    def eval_logits(self, captions, img_vecs):
        return self.logits(captions, img_vecs)


class LiteralReadout(StructReadout):
    """Step 8A: literal pseudo-likelihood. Each caption word w (head noun, modifier, relation word) is predicted from the image and
    the rest of the caption, over the same-class alternatives of a fixed vocabulary V_c (most frequent train words of its class):
        P(w | rest, I) = exp(b_w) Z(c[w <- w], I) / sum_{w' in V_c} exp(b_w') Z(c[w <- w'], I)
    Z is the readout's tree contraction (StructReadout); substituting one word changes one factor, so all alternatives come from the
    word's cavity (downward pass): nouns sum_j cav(j) phi(w', j), modifiers likewise, relations A + sum_l W_l psi_w'(l). b_w is a
    learned unigram prior: a speaker = prior x literal truth; b never enters the literal score.
    Training loss = mean over the batch's words of -log P(w | rest, I_paired). Retrieval / choice score (literal arms):
        PMI(c, I) = sum_w [log P(w | rest, I) - log softmax(b)_w]
    (the image-free speaker's log-probability subtracted: a constant per caption for text->image, the language-prior correction
    for image->text). Words outside V_c are skipped (coverage reported by vocab_stats)."""

    def __init__(self, *a, k_noun=1024, k_rel=256, k_mod=256, nce=True, weight=1.0, **kw):
        super().__init__(*a, **kw)
        self.K = {'n': k_noun, 'r': k_rel, 'a': k_mod}; self.nce, self.weight = bool(nce), float(weight)
        self.b = nn.ParameterDict({c: nn.Parameter(torch.zeros(k)) for c, k in self.K.items()})
        self.vocab = {c: [] for c in self.K}; self._vidx = {c: {} for c in self.K}

    def get_extra_state(self):
        return {'vocab': self.vocab}

    def set_extra_state(self, state):
        self._set_vocab(state['vocab'])

    def _set_vocab(self, vocab):
        self.vocab = {c: list(vocab[c]) for c in self.K}; self._vidx = {c: {w: i for i, w in enumerate(v)} for c, v in self.vocab.items()}

    def build_vocab(self, df, min_count=5):
        from collections import Counter
        cnt = {c: Counter() for c in self.K}
        for ss in df['captions_symbols']:
            for s_ in (ss if ss and isinstance(ss[0], list) else [ss]):
                g = REGISTRY.get(id(s_))
                if g is None: continue
                cnt['n'].update(w for _, w in g[0]); cnt['r'].update(r for _, r, _ in g[1]); cnt['a'].update(w for _, w in MODS.get(id(s_), []))
        tm = self.text
        voc = {c: [w for w, k in cnt[c].most_common() if k >= min_count and 'w:' + w in tm.sym_loc][:self.K[c]] for c in self.K}
        self._set_vocab(voc)
        tot = {c: sum(cnt[c].values()) for c in self.K}
        return {c: {'size': len(voc[c]), 'token_coverage': sum(cnt[c][w] for w in voc[c]) / max(1, tot[c])} for c in self.K}

    def _cand(self, c):
        # vocabulary word vectors [K_c, word_dim] and prior logits [K_c] (padding -inf)
        v = self.vocab[c]; K = self.K[c]; dev = self.q.device
        W = self._word_vecs(v) if v else torch.zeros(0, self.U.in_features, device=dev)
        if len(v) < K: W = torch.cat([W, torch.zeros(K - len(v), W.shape[1], device=dev, dtype=W.dtype)])   # padding (prior -inf)
        b = self.b[c].masked_fill(torch.arange(K, device=dev) >= len(v), float('-inf'))
        return W, b

    def _terms(self, d, cols=None, img_chunk=128):
        """Per-word log P(w | rest, I) and log prior. cols=None: all images -> [n_terms, Bi]; cols (LongTensor per caption): paired
        image of each caption -> [n_terms]. Returns (logp, logprior, caption index of each term)."""
        dev = self.q.device; Opad, mask, full = d['Opad'], d['mask'], d['full']; Bi = d['Bi']; out = []
        # ---- nouns
        specs = []
        cav_n = full - d['unary']
        specs.append(('n', d['nouns'], cav_n, d['node_cap'], self.nu))
        if d['mods']:
            nn_ = torch.tensor([n for n, _ in d['mods']], device=dev)
            specs.append(('a', [w for _, w in d['mods']], full.index_select(0, nn_) - d['la'], d['mod_cap'], None))
        for cls, words, cav, capi, nu in specs:
            vidx = self._vidx[cls]; W, b = self._cand(cls)
            tgt = torch.tensor([vidx.get(w, -1) for w in words], device=dev); keep = (tgt >= 0).nonzero().squeeze(1)
            if not self.vocab[cls] or not len(keep): continue
            cav = cav.index_select(0, keep); tgt = tgt.index_select(0, keep); ci = torch.tensor(capi, device=dev).index_select(0, keep)
            Uw = self.U(W) / math.sqrt(self.D)   # [K, D]
            e0 = nu if nu is not None else torch.zeros((), device=dev)
            if cols is not None:   # paired image per term
                im = cols.index_select(0, ci)
                cv = cav.gather(1, im.view(-1, 1, 1).expand(-1, 1, cav.shape[2])).squeeze(1)   # [T, M+1]
                ph = torch.einsum('kd,tmd->tkm', Uw, Opad.index_select(0, im))   # [T, K, M]
                sc = torch.logsumexp(torch.cat([(cv[:, :1] + e0).unsqueeze(1).expand(-1, ph.shape[1], 1), cv[:, 1:].unsqueeze(1) + ph], 2), 2)   # [T, K]
                lg = sc + b
                out.append((lg.gather(1, tgt.view(-1, 1)).squeeze(1) - torch.logsumexp(lg, 1), torch.log_softmax(b, 0)[tgt], ci, cls))
            else:
                res = []
                for i0 in range(0, Bi, img_chunk):
                    i1 = min(Bi, i0 + img_chunk)
                    ph = torch.einsum('kd,imd->ikm', Uw, Opad[i0:i1])   # [bi, K, M]
                    ph = torch.cat([e0.expand(ph.shape[0], ph.shape[1], 1), ph], 2).masked_fill(~mask[i0:i1].unsqueeze(1), float('-inf'))
                    mp = ph.amax(2, keepdim=True); ep_ = (ph - mp).exp()   # [bi, K, M+1]
                    cv = cav[:, i0:i1].permute(1, 0, 2); mcv = cv.amax(2, keepdim=True).clamp_min(-1e30); ec = (cv - mcv).exp()   # [bi, T, M+1]
                    sc = torch.log(torch.bmm(ec, ep_.transpose(1, 2)).clamp_min(1e-30)) + mcv + mp.transpose(1, 2)   # [bi, T, K]
                    lg = sc + b
                    res.append((lg.gather(2, tgt.view(1, -1, 1).expand(lg.shape[0], -1, 1)).squeeze(2) - torch.logsumexp(lg, 2)).T)
                out.append((torch.cat(res, 1), torch.log_softmax(b, 0)[tgt], ci, cls))
        # ---- relations
        if d['tmass']:
            W, b = self._cand('r'); vidx = self._vidx['r']
            if self.vocab['r']:
                sc_ = (self.V(W) @ self.q_eff().T).clamp(-20, 20)   # [K, P+1]
                psiK = (sc_ - torch.logsumexp(sc_ + self.log_prior, dim=1, keepdim=True)).exp()
                ri = torch.cat([t[0] for t in d['tmass']]); A = torch.cat([t[1] for t in d['tmass']]); Wl = torch.cat([t[2] for t in d['tmass']])
                tgt = torch.tensor([vidx.get(d['rel_words'][r], -1) for r in ri.tolist()], device=dev); keep = (tgt >= 0).nonzero().squeeze(1)
                if len(keep):
                    A, Wl, tgt, ri = A.index_select(0, keep), Wl.index_select(0, keep), tgt.index_select(0, keep), ri.index_select(0, keep)
                    capr = torch.tensor(d['rel_cap'], device=dev).index_select(0, ri)
                    if cols is not None:
                        im = cols.index_select(0, capr)
                        A = A.gather(1, im.view(-1, 1)); Wl = Wl.gather(1, im.view(-1, 1, 1).expand(-1, 1, Wl.shape[2]))   # [T, 1(, P+1)]
                    sc = torch.log((A.unsqueeze(2) + torch.einsum('til,kl->tik', Wl, psiK)).clamp_min(1e-30))   # [T, Bi|1, K]
                    lg = sc + b
                    lp = lg.gather(2, tgt.view(-1, 1, 1).expand(-1, lg.shape[1], 1)).squeeze(2) - torch.logsumexp(lg, 2)
                    out.append((lp.squeeze(1) if cols is not None else lp, torch.log_softmax(b, 0)[tgt], capr, 'r'))
        return out

    def literal_loss(self, captions, img_vecs):
        """Mean -log P(w | rest, I_k) over the words of caption k with its own image k (the batch diagonal)."""
        _, d = self._contract(captions, img_vecs, cav=True)
        if d is None: return torch.zeros((), device=self.q.device), 0
        terms = self._terms(d, cols=torch.arange(len(captions), device=self.q.device))
        if not terms: return torch.zeros((), device=self.q.device), 0
        lp = torch.cat([t[0] for t in terms])
        return -lp.mean(), len(lp)

    def pmi_matrix(self, captions, img_vecs):
        """PMI(c, I) for every caption x image: [B_c, B_i]."""
        S, d = self._contract(captions, img_vecs, cav=True)
        out = torch.zeros(len(captions), len(img_vecs), device=self.q.device)
        if d is None: return out
        for lp, lpr, ci, _ in self._terms(d):
            out = out.index_add(0, ci, lp - lpr.unsqueeze(1))
        return out

    def eval_logits(self, captions, img_vecs):
        # the score added to (nce arm) or replacing (literal-only arm) the pooled readout at evaluation
        return self.logits(captions, img_vecs) if self.nce else self.pmi_matrix(captions, img_vecs)
