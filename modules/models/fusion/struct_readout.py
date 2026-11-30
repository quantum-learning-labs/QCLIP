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
from modules.models.fusion.caption_graph import REGISTRY, caption_graph


class StructReadout(nn.Module):
    def __init__(self, word_dim, obj_dim, n_pred, rel_dim=32, relations=True, gamma=0.1, form='v2', tie=False):
        super().__init__()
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
        node_off = 0; rel_words = []
        for c, g in enumerate(graphs):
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
                            tri.append((node_off + v, node_off + u, len(rel_words), u_is_subj)); rel_words.append(r_); nxt.append(v)
                    frontier = nxt
            node_off += n
        N = node_off; Bc = len(graphs)
        if N == 0:
            return torch.zeros(Bc, Bi, device=dev)
        Wn = self._word_vecs(words)   # [N, word_dim]
        logphi = torch.einsum('nd,imd->nim', self.U(Wn), Opad) / math.sqrt(self.D)   # [N, Bi, M]
        logb = torch.cat([self.nu.expand(N, Bi, 1), logphi], dim=2).masked_fill(~mask.unsqueeze(0), float('-inf'))
        if Wpad is None:
            logb = logb - torch.log(torch.tensor(nobj, device=dev, dtype=logb.dtype) + 1).view(1, Bi, 1)   # uniform expectation
        else:   # expectation under a ~ (empty: 1, object j: v_j) / (1 + sum_j v_j)
            Wm = Wpad.masked_fill(~mask[:, 1:], float('-inf'))
            norm = torch.logsumexp(torch.cat([torch.zeros(Bi, 1, device=dev), Wm], 1), 1)
            logb = logb + torch.cat([torch.zeros(Bi, 1, device=dev), Wpad], 1).unsqueeze(0) - norm.view(1, Bi, 1)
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
            logb = logb.index_add(0, pa, logm.masked_fill(~mask.unsqueeze(0), 0.0))
        roots = torch.tensor([u for u in range(N) if depth_of[u] == 0], device=dev)
        rootz = torch.logsumexp(logb.index_select(0, roots), dim=2)   # [R, Bi]
        rc = torch.tensor([node_cap[u] for u in roots.tolist()], device=dev)
        logZ = torch.zeros(Bc, Bi, device=dev).index_add(0, rc, rootz)
        return logZ / torch.tensor(ncap, device=dev, dtype=logZ.dtype).clamp_min(1).unsqueeze(1)

    def logits(self, captions, img_vecs):
        return self.gamma * self.score_matrix(captions, img_vecs)
