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
Logit added to the pooled one: gamma * S (gamma learned)."""
import math
from collections import defaultdict
import numpy as np, torch, torch.nn as nn
from modules.models.fusion.caption_graph import REGISTRY, caption_graph


class StructReadout(nn.Module):
    def __init__(self, word_dim, obj_dim, n_pred, rel_dim=32, relations=True, gamma=0.1):
        super().__init__()
        self.D, self.relations = obj_dim, relations
        self.U = nn.Linear(word_dim, obj_dim, bias=False); nn.init.normal_(self.U.weight, std=0.1 / math.sqrt(word_dim))
        self.V = nn.Linear(word_dim, rel_dim, bias=False); nn.init.normal_(self.V.weight, std=0.1 / math.sqrt(word_dim))
        self.q = nn.Parameter(torch.randn(n_pred, rel_dim) * 0.1)
        self.log_eps = nn.Parameter(torch.tensor(0.0)); self.nu = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))
        self.text = None; self.image = None   # set by the factory (references, not submodules)
        self.override = {}   # graph row -> (object rows, relations): per-error / graph-choice tools (corrupted graphs)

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
        O = im._data('x', obj_rows) if len(obj_rows) else torch.zeros(0, self.D, device=dev)
        Opad = torch.zeros(Bi, M, self.D, device=dev); mask = torch.zeros(Bi, M + 1, dtype=torch.bool, device=dev); mask[:, 0] = True
        o = 0
        for i, n in enumerate(nobj):
            Opad[i, :n] = O[o:o + n]; mask[i, 1:n + 1] = True; o += n
        # image edges (flat): image index, subject slot, object slot (slots 1..M), predicate
        ei, es, eo, ep = [], [], [], []
        for i, r in enumerate(rows):
            for s_, o_, p_ in rels_of(r):
                ei.append(i); es.append(s_ + 1); eo.append(o_ + 1); ep.append(p_)
        ei, es, eo, ep = (torch.tensor(x, dtype=torch.long, device=dev) for x in (ei, es, eo, ep))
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
        logb = logb - torch.log(torch.tensor(nobj, device=dev, dtype=logb.dtype) + 1).view(1, Bi, 1)   # uniform expectation
        if tri and self.relations:
            Wr = self._word_vecs(rel_words)
            sc = (self.V(Wr) @ self.q.T).clamp(-20, 20)   # [T, n_pred]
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
            msg = pc.sum(dim=2, keepdim=True).expand(-1, -1, M + 1).clone()   # psi = 1 without an edge
            if self.relations and len(ei):
                ri = torch.tensor([t[2] for t in ts], device=dev); subj = torch.tensor([t[3] for t in ts], device=dev)
                w = sc.index_select(0, ri)[:, ep].exp() - 1   # [C, E]: psi - 1 on each edge
                src = torch.where(subj.unsqueeze(1), eo.unsqueeze(0), es.unsqueeze(0))   # parent is subject: child at the edge's object
                tgt = torch.where(subj.unsqueeze(1), es.unsqueeze(0), eo.unsqueeze(0))
                flat = pc.reshape(len(ts), -1)   # [C, Bi*(M+1)]
                val = w * flat.gather(1, ei.unsqueeze(0) * (M + 1) + src)
                msg = (msg.reshape(len(ts), -1).scatter_add(1, ei.unsqueeze(0) * (M + 1) + tgt, val)).reshape(len(ts), Bi, M + 1)
            elif not self.relations:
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
