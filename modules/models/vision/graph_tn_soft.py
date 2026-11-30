"""Step 7B: soft scene-graph image TN on generated graphs (vision.method: graph_soft; REACT++ files from tools/tn/s7_react_graphs.py).

As graph_tn.ImageGraphTN (copy-tensor objects, apex with the global CLIP vector, exact levelwise contraction), but every node and
candidate edge carries a gate learned from the detector score, and an optional message-passing refinement updates them:
  edge e = (s, o, p, score):  T_e = (1 - w_e) J + w_e R_p,  R_p = A diag(m_p) B,  J = all-ones ("no edge" between copy tensors)
            = A' diag(m'_e) B'  with A' = [A | 1], B' = [B ; 1^T], m'_e = [w_e m_p, 1 - w_e]   (CP chain of rank D + 1)
  node i:    o_i = base + v_i h_i,   h_i^0 = P crop_i + E[class_i]
  gates:     w_e = sigmoid(a_e logit(score_e) + b_e + beta_p + eta <h_s, R_p h_o>),  v_i = sigmoid(a_n logit(score_i) + b_n + <h_i, u>)
  refinement (refine_rounds K): h_i <- h_i + gamma mean_{e at i} w_e (R_p h_o if i = s else R_p^T h_s), gates recomputed each round
Init a = 1, b = 0, beta = 0 (gates = detector scores), A = B = I, m = 1 (R_p = I), gamma = eta = 0, u = 0 (refinement off): K > 0 is a
strict extension of K = 0. A, B, m, E, P, base, gates are ordinary parameters; the edge / node / global / A' / B' tensors enter the
engine as data leaves ('e:<edge row>', 'x:<object row>', 'y:<graph row>', 'u:0', 'v:0'); S ('s:apex') is a bank (dense grads).
graph_negatives K: per graph with an edge, K variants with one edge corrupted (even k: predicate relabelled, via a virtual edge row;
odd k: subject/object reversed); negatives() draws one per image (extra negative columns in the loss)."""
import os, random, multiprocessing
from collections import defaultdict
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from opt_einsum.parser import get_symbol
from modules.models.text.einsum_classical import TNModel, _batched
from modules.models.vision.graph_tn import elim_path, _graph_plan


_SYM = {}
def _sym(name, shape):
    # one shared symbol dict per name (millions of graphs / variants reference the same objects instead of copies)
    d = _SYM.get(name)
    if d is None: d = _SYM[name] = {'name': name, 'shape': shape}
    return d

def compile_soft(row, obj_rows, edges, D, A):
    # edges: [(edge row, s local, o local)]
    n = len(obj_rows); z = get_symbol(0); k = [get_symbol(1 + j) for j in range(n)]
    ins, syms = [z], [_sym(f'y:{row}', (A,))]
    S, U, V = _sym('s:apex', (D, A)), _sym('u:0', (D, D + 1)), _sym('v:0', (D + 1, D))
    for j in range(n):
        ins += [k[j], k[j] + z]; syms += [_sym(f'x:{obj_rows[j]}', (D,)), S]
    for i, (er, s, o) in enumerate(edges):
        r = get_symbol(1 + n + i)
        ins += [k[s] + r, r, r + k[o]]; syms += [U, _sym(f'e:{er}', (D + 1,)), V]
    return ','.join(ins) + '->' + z, syms


class SoftGraphTN(nn.Module):
    def __init__(self, embedding_dim, graph_path, crops_path, graph_dim=32, apex_dim=128, use_global=True, scale_free=True,
                 refine_rounds=0, graph_negatives=0, rows=None):
        super().__init__()
        G = torch.load(graph_path)
        D, A = graph_dim, apex_dim
        self.D, self.A, self.use_global, self.K = D, A, use_global, int(refine_rounds or 0)
        n_cls, n_pred = len(G['class_names']), len(G['predicate_names'])
        os_, rs_ = G['obj_start'].tolist(), G['rel_start'].tolist(); ng = len(os_) - 1
        rel = G['rel']; ne = len(rel)
        self.n_pred, self.obj_start = n_pred, os_   # structural readout (step 7E): object ranges and (s, o, p) edges per graph
        rl = rel[:, :3].tolist()
        self.rel = [[tuple(rl[e]) for e in range(rs_[g], rs_[g + 1])] for g in range(ng)]
        es = torch.tensor([os_[g] for g in range(ng) for _ in range(rs_[g + 1] - rs_[g])], dtype=torch.long)
        e_s, e_o, e_p, e_sc = es + rel[:, 0], es + rel[:, 1], rel[:, 2].clone(), G['rel_score'].float()
        self.graph_negatives = int(graph_negatives or 0)
        self.metas = [None] * ng; self.graphs = [None] * ng; self.neg = [None] * ng
        keep = set(range(ng)) if rows is None else set(rows)
        virt_p, virt_src = [], []   # relabel variants: virtual edge rows ne + i (same s, o, score as virt_src[i], predicate virt_p[i])
        def meta(obj_rows, edges):   # edges [(row, s local, o local)] -> tensors for the per-batch preparation
            o0 = obj_rows[0] if len(obj_rows) else 0
            return (np.asarray(obj_rows, dtype=np.int64), np.array([e for e, _, _ in edges], dtype=np.int64),
                    np.array([o0 + s for _, s, _ in edges], dtype=np.int64), np.array([o0 + o for _, _, o in edges], dtype=np.int64))
        todo = []
        for g in range(ng):
            if g not in keep: continue
            objs = list(range(os_[g], os_[g + 1])); edges = [(e, int(rel[e, 0]), int(rel[e, 1])) for e in range(rs_[g], rs_[g + 1])]
            self.graphs[g] = compile_soft(g, objs, edges, D, A); self.metas[g] = meta(objs, edges)
            todo.append((self.graphs[g], len(objs), edges))
            if self.graph_negatives and edges:
                rng, out = random.Random(g), []
                for k in range(self.graph_negatives):
                    ee = list(edges); i = rng.randrange(len(ee)); er, s, o = ee[i]
                    if k % 2 == 0:
                        virt_src.append(er); virt_p.append(rng.choice([q for q in range(n_pred) if q != int(e_p[er])]))
                        ee[i] = (ne + len(virt_p) - 1, s, o)
                    else:
                        ee[i] = (er, o, s)
                    c = compile_soft(g, objs, ee, D, A); out.append((c, meta(objs, ee))); todo.append((c, len(objs), ee))
                self.neg[g] = out
        if virt_p:
            vs = torch.tensor(virt_src)
            e_s, e_o, e_sc = torch.cat([e_s, e_s[vs]]), torch.cat([e_o, e_o[vs]]), torch.cat([e_sc, e_sc[vs]])
            e_p = torch.cat([e_p, torch.tensor(virt_p)])
        self._neg_rng = random.Random(12345)
        crops = torch.load(crops_path)
        self.register_buffer('crops', F.normalize(crops.float(), dim=-1).half(), persistent=False); del crops
        for name, t in (('cls', G['obj_cls'].long()), ('oscore', G['obj_score'].float()), ('glob', F.normalize(G['glob'].float(), dim=-1)),
                        ('e_s', e_s), ('e_o', e_o), ('e_p', e_p), ('e_sc', e_sc)):
            self.register_buffer(name, t, persistent=False)
        self.n_obj, self.n_edge = len(self.cls), len(e_p)
        self.P = nn.Linear(G['glob'].shape[1], D, bias=False); self.E = nn.Embedding(n_cls, D); nn.init.normal_(self.E.weight, std=D ** -0.5)
        self.base = nn.Parameter(torch.randn(D) / D ** 0.5)
        self.P_g = nn.Linear(G['glob'].shape[1], A, bias=False); self.base_g = nn.Parameter(torch.randn(A) / A ** 0.5)
        self.A_rel = nn.Parameter(torch.eye(D)); self.B_rel = nn.Parameter(torch.eye(D)); self.m = nn.Parameter(torch.ones(n_pred, D))
        self.gate = nn.Parameter(torch.tensor([1.0, 0.0, 1.0, 0.0]))   # a_e, b_e, a_n, b_n
        self.beta = nn.Parameter(torch.zeros(n_pred))
        self.gamma, self.eta = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        self.u = nn.Parameter(torch.zeros(D))
        self.capped, self.tw = G.get('capped'), G['tw']
        eng = TNModel(out_dim=A, engine='levelwise', init='glorot', scale_free=scale_free, head='plain')
        eng.row_grads, eng.data_fn = False, self._data
        order = [[_sym(f'x:{j}', (D,)) for j in range(self.n_obj)], [_sym(f'y:{g}', (A,)) for g in range(ng)],
                 [_sym(f'e:{e}', (D + 1,)) for e in range(self.n_edge)], [_sym('u:0', (D, D + 1)), _sym('v:0', (D + 1, D)), _sym('s:apex', (D, A))]]
        eng.from_symbols(order)
        with torch.no_grad():
            b, r = eng.sym_loc['s:apex']; nn.init.normal_(eng._bank(b)[r], std=D ** -0.5)
        plans, seen = [], set()
        for (e, sy), n, edges in todo:
            key = _batched(e)
            if key in seen: continue
            seen.add(key); plans.append((e, tuple(tuple(d['shape']) for d in sy), elim_path(n, [(s, o, 0) for _, s, o in edges])))
        if len(plans) > 2000:
            with multiprocessing.get_context('fork').Pool(int(os.environ.get('TN_PATH_WORKERS', 0)) or len(os.sched_getaffinity(0))) as pool:
                found = pool.map(_graph_plan, plans, chunksize=256)
        else:
            found = [_graph_plan(t) for t in plans]
        for key, path, plan, _ in found:
            eng.path_cache[key] = path; eng.level_cache[key] = plan
        self.engine = eng
        self.head = nn.Linear(A, embedding_dim, bias=False)
        self._cache = None

    @staticmethod
    def _logit(p):
        p = p.clamp(1e-4, 1 - 1e-4); return torch.log(p) - torch.log1p(-p)

    def _prepare(self, metas):
        # per batch: refined node leaves and edge leaves for every object / edge the batch's graphs use
        dev = self.cls.device
        obj = torch.from_numpy(np.unique(np.concatenate([m[0] for m in metas]))).to(dev)
        er = np.concatenate([m[1] for m in metas]); es = np.concatenate([m[2] for m in metas]); eo = np.concatenate([m[3] for m in metas])
        if len(er):
            _, first = np.unique(er, return_index=True); er, es, eo = er[first], es[first], eo[first]   # one orientation per edge row
        omap = torch.full((self.n_obj,), -1, dtype=torch.long, device=dev); omap[obj] = torch.arange(len(obj), device=dev)
        h = self.P(self.crops.index_select(0, obj).float()) + self.E(self.cls.index_select(0, obj))
        er_t = torch.from_numpy(er).to(dev); p = self.e_p.index_select(0, er_t)
        si, oi = omap[torch.from_numpy(es).to(dev)], omap[torch.from_numpy(eo).to(dev)]
        R = self.A_rel @ torch.diag_embed(self.m) @ self.B_rel   # [n_pred, D, D]
        a_e, b_e, a_n, b_n = self.gate
        le = a_e * self._logit(self.e_sc.index_select(0, er_t)) + b_e + self.beta[p]
        def edge_gate(h):
            if not len(er): return le
            return torch.sigmoid(le + self.eta * torch.einsum('ed,edf,ef->e', h[si], R[p], h[oi]))
        for _ in range(self.K):
            if not len(er): break
            w = edge_gate(h).unsqueeze(1)
            to_s = w * torch.einsum('edf,ef->ed', R[p], h[oi]); to_o = w * torch.einsum('efd,ef->ed', R[p], h[si])
            agg = torch.zeros_like(h).index_add_(0, si, to_s).index_add_(0, oi, to_o)
            deg = torch.zeros(len(h), device=dev).index_add_(0, si, torch.ones_like(w[:, 0])).index_add_(0, oi, torch.ones_like(w[:, 0]))
            h = h + self.gamma * agg / deg.clamp_min(1).unsqueeze(1)
        v = torch.sigmoid(a_n * self._logit(self.oscore.index_select(0, obj)) + b_n + h @ self.u).unsqueeze(1)
        X = self.base + v * h
        self._vcache = (omap, v[:, 0])
        emap = torch.full((self.n_edge,), -1, dtype=torch.long, device=dev)
        if len(er):
            w = edge_gate(h); emap[er_t] = torch.arange(len(er), device=dev)
            M = torch.cat([w.unsqueeze(1) * self.m[p], (1 - w).unsqueeze(1)], dim=1)
        else:
            M = torch.zeros(0, self.D + 1, device=dev)
        self._cache = (omap, X, emap, M)

    def struct_objects(self, graph_rows, obj_rows):
        # structural readout: object leaves (gated, as the contraction sees them) and log node gates for obj_rows
        self._prepare([self.metas[r] for r in graph_rows])
        omap, X, _, _ = self._cache; _, v = self._vcache; i = omap.index_select(0, obj_rows)
        self._cache = self._vcache = None
        return X.index_select(0, i), torch.log(v.index_select(0, i).clamp_min(1e-6))

    def _data(self, kind, rows):
        if kind == 'x':
            omap, X, _, _ = self._cache; return X.index_select(0, omap.index_select(0, rows))
        if kind == 'e':
            _, _, emap, M = self._cache; return M.index_select(0, emap.index_select(0, rows))
        if kind == 'u':
            return torch.cat([self.A_rel, torch.ones(self.D, 1, device=self.A_rel.device)], dim=1).unsqueeze(0).expand(len(rows), -1, -1)
        if kind == 'v':
            return torch.cat([self.B_rel, torch.ones(1, self.D, device=self.B_rel.device)], dim=0).unsqueeze(0).expand(len(rows), -1, -1)
        if self.use_global:
            return self.base_g + self.P_g(self.glob.index_select(0, rows))
        return self.base_g.expand(len(rows), -1)

    def contract(self, batch, metas):
        self._prepare(metas)
        eng = self.engine
        if not hasattr(eng, '_plans'):
            eng._plans, eng._struct_ids, eng._structs = {}, {}, []
        groups = defaultdict(list)
        for i, (e, syms) in enumerate(batch):
            sid, rows = eng._plan(e, syms); groups[sid].append((i, rows))
        out = eng._levelwise(groups); self._cache = None
        return out

    def forward(self, img_vecs):
        rows = img_vecs[:, 0].round().long().tolist()
        out = self.contract([self.graphs[r] for r in rows], [self.metas[r] for r in rows])
        return F.normalize(self.head(out), dim=-1, eps=1e-12)

    def negatives(self, img_vecs):
        rows = img_vecs[:, 0].round().long().tolist()
        batch, metas, valid = [], [], []
        for r in rows:
            negs = self.neg[r]
            if negs:
                c, mt = self._neg_rng.choice(negs); batch.append(c); metas.append(mt); valid.append(True)
            else:
                batch.append(self.graphs[r]); metas.append(self.metas[r]); valid.append(False)
        out = self.contract(batch, metas)
        return F.normalize(self.head(out), dim=-1, eps=1e-12), torch.tensor(valid, device=out.device)
