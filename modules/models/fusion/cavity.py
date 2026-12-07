"""Step 8B-1: word prediction on the CCG text TN (cavity readout).

A caption word is masked (its leaf reads a neutral vector, word_base) and the rest of the CCG tree is contracted with the image at the
root. Under detached normalisations (TNModel.detach_norms: same values) the text TN output is exactly linear in the masked word's
vector u, so the score <s(c[w <- u]), v_I> is affine in u and its gradient at the mask is the cavity
    c(rest, I) = d/du <s_lin(c[w <- u]), v_I>    (one open wire, in the word space)
    P(w | rest, I) = softmax_{w' in V_cls} (exp(log_scale) <u_w', c> + b_w')
over the same-class vocabulary V_cls (class = the type-tensor core the word leg attaches to). For a multilinear TN this equals the
softmax over every one-word substitution of the caption's own score (alternatives from the model's vocabulary, no data negatives).
Training: mask_rate > 0 masks each in-vocabulary word with that probability (at least one per caption; all masked words read the
neutral vector, so each is predicted from the unmasked rest); mask_rate 0 masks one word per caption. A learned null image v_null
replaces the image for a fraction null_p of the captions (the language prior). Retrieval / choice score (literal-only arm, nce false):
    PMI(c, I) = sum over the caption's in-vocabulary words of [log P(w | rest, I) - log P(w | rest, null)]
with every word masked in turn; at evaluation the linear map u -> s_lin is built from the 128 basis substitutions (exact, frozen
normalisations of the masked caption). nce true: the readout adds nothing to the pooled logit (logits = 0); the loss adds to InfoNCE.
Interface as LiteralReadout / CaptionerReadout: literal_loss, eval_logits, logits, build_vocab, nce, weight."""
import math
from collections import Counter, defaultdict
import torch, torch.nn as nn, torch.nn.functional as F

MAX_B = 32768   # size of the prior-logit vector (all class vocabularies concatenated)


class CavityReadout(nn.Module):
    def __init__(self, word_dim, out_dim, k=512, min_count=5, mask_rate=0.15, null_p=0.1, nce=False, weight=1.0, scale=10.0,
                 eval_group=4, max_mask=65536, prior=True, detach_image=False, ctx_free=False, poe=False, ar=0, **_):
        super().__init__()
        self.D, self.out_dim, self.K, self.min_count = word_dim, out_dim, k, min_count
        self.mask_rate, self.null_p, self.nce, self.weight = float(mask_rate), float(null_p), bool(nce), float(weight)
        self.eval_group, self.max_mask = eval_group, max_mask
        self.detach_image = bool(detach_image)   # true: the prediction loss trains the text TN (and readout) only, never the image encoder
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale)))
        self.v_null = nn.Parameter(torch.randn(out_dim) / math.sqrt(out_dim))
        self.b = nn.Parameter(torch.zeros(MAX_B), requires_grad=bool(prior))
        self.ctx_free = bool(ctx_free)   # 8B-2 top-down: every word leaf neutral, each word predicted from image + tree position only   # prior false: no unigram escape, b stays 0
        # 8C fix 1 (poe): product of experts. log P(w | I, slot) = prior(w | slot) + residual(w, I, slot), softmax over the class vocabulary.
        #   prior    = exp(log_scale0) <sg(u_w), P normalize(sg(G^T e))> + b_w: tree position (and context) only, through a fixed probe e
        #              of the detached cavity map G; its own loss trains P, b, log_scale0 only (never the shared TN, words or image).
        #   residual = exp(log_scale) <u_w, G^T (v_I - mean_batch v) / sg|G^T v_I|>: image-centred, so a constant image gives exactly 0
        #              and collapse cannot lower the loss; trains the shared TN, word vectors and image encoder.
        #   loss = CE(sg(prior) + residual) + CE(prior)  (Clark et al. 2019 / RUBi-style bias expert); no null-image replacement.
        self.poe = bool(poe)
        # 8D-B left-to-right: ar = k > 0 -> k sampled target words per caption, each predicted from the image and the words BEFORE it
        # (later words neutral); sum over all positions = log P(c | I) by the chain rule (normalised sequence likelihood, not pseudo-likelihood)
        self.ar = int(ar or 0)
        if self.poe:
            self.P = nn.Parameter(torch.eye(word_dim)); self.log_scale0 = nn.Parameter(torch.tensor(math.log(scale)))
            self.register_buffer('probe', F.normalize(torch.randn(out_dim, generator=torch.Generator().manual_seed(0)), dim=0))
        self.vocab = {}; self._off = {}; self._vidx = {}; self._occ = {}
        self.override = {}   # graph-choice tools (unused: the image enters through the image model)
        self.text = None; self.image = None

    # ---- vocabulary
    def get_extra_state(self):
        return {'vocab': self.vocab}

    def set_extra_state(self, state):
        self._set_vocab(state['vocab'])

    def _set_vocab(self, vocab):
        self.vocab = {c: list(w) for c, w in vocab.items()}; self._off, self._vidx, o = {}, {}, 0
        for c in sorted(self.vocab):
            self._off[c] = o; self._vidx[c] = {w: i for i, w in enumerate(self.vocab[c])}; o += len(self.vocab[c])
        assert o <= MAX_B, o

    def occurrences(self, expr, arr):
        # [(slot, class, word)] of the caption's word leaves; class = name of the tensor sharing the word's index
        hit = self._occ.get(id(arr))
        if hit is not None and hit[0] is arr: return hit[1]
        ins = expr.split('->')[0].split(','); out = []
        for p, d in enumerate(arr):
            if not d['name'].startswith('w:'): continue
            ch = ins[p]; nb = [q for q, s in enumerate(ins) if q != p and ch in s]
            if len(ch) != 1 or len(nb) != 1: continue
            out.append((p, arr[nb[0]]['name'], d['name'][2:]))
        self._occ[id(arr)] = (arr, out)
        return out

    def _captions(self, df):
        for e, ss in zip(df['captions_einsum'], df['captions_symbols']):
            if isinstance(ss, float): continue
            if ss and isinstance(ss[0], dict): e, ss = [e], [ss]
            for e_, s_ in zip(e, ss): yield e_, s_

    def build_vocab(self, df):
        cnt = defaultdict(Counter); tm = self.text
        for e, s in self._captions(df):
            for _, c, w in self.occurrences(e, s): cnt[c][w] += 1
        voc = {}
        for c, ws in cnt.items():
            v = [w for w, n in ws.most_common() if n >= self.min_count and 'w:' + w in tm.sym_loc][:self.K]
            if len(v) >= 2: voc[c] = v
        # keep the largest classes if the prior vector would overflow
        keep, tot = {}, 0
        for c in sorted(voc, key=lambda c: -sum(cnt[c][w] for w in voc[c])):
            if tot + len(voc[c]) > MAX_B: continue
            keep[c] = voc[c]; tot += len(voc[c])
        self._set_vocab(keep); self._mask_bank()
        n_all = sum(sum(ws.values()) for ws in cnt.values())
        n_cov = sum(cnt[c][w] for c, ws in keep.items() for w in ws)
        return {'classes': len(keep), 'entries': tot, 'token_coverage': n_cov / max(1, n_all)}

    def _mask_bank(self):
        tm = self.text
        if tm._mask_bank is None: tm.add_mask_bank(self.max_mask, self.D)

    def _word_vecs(self, words):
        # [len, D] word vectors (bank row + word_base); RowAdam leaf in training (as StructReadout._word_vecs)
        tm = self.text; b = tm._word_bank; dev = self.b.device
        rows = torch.tensor([tm.sym_loc['w:' + w][1] for w in words], device=dev)
        uniq, inv = torch.unique(rows, return_inverse=True)
        if torch.is_grad_enabled():
            leaf = tm._bank(b).detach().index_select(0, uniq).requires_grad_(); tm._active.append((b, uniq, leaf))
        else:
            leaf = tm._bank(b).index_select(0, uniq)
        return leaf.index_select(0, inv) + tm.extra['word_base']

    def _eligible(self, expr, arr):
        return [(p, c, self._vidx[c][w]) for p, c, w in self.occurrences(expr, arr) if c in self._vidx and w in self._vidx[c]]

    @staticmethod
    def _masked(arr, slots, rows):
        a = list(arr)
        for p, q in zip(slots, rows): a[p] = {**arr[p], 'name': f'z:{q}'}
        return a

    def _forget(self, arrs):
        pl = getattr(self.text, '_plans', None)
        if pl is not None:
            for a in arrs: pl.pop(id(a), None)

    # ---- training
    def literal_loss(self, captions, img_vecs):
        """Mean -log P(w | rest, I_k) over the masked words of caption k with its own image k (null image for a fraction null_p)."""
        tm = self.text; dev = self.b.device; self._mask_bank()
        batch, sel, tgt = [], [], []   # masked captions, their batch index, (row, class, target index) per masked word
        q = 0
        for i, (e, s) in enumerate(captions):
            el = self._eligible(e, s)
            if not el: continue
            if self.ar:   # one copy of the caption per sampled target: target masked, every later word neutral
                pick = el if self.ar >= len(el) else [el[j] for j in sorted(torch.randperm(len(el))[:self.ar].tolist())]
                for (p0, c0, t0) in pick:
                    later = [p for p, d in enumerate(s) if d['name'][:2] == 'w:' and p > p0]
                    rows = list(range(q, q + 1 + len(later))); q += len(rows)
                    batch.append((e, self._masked(s, [p0] + later, rows))); sel.append(i); tgt.append((rows[0], c0, t0))
                continue
            if self.ctx_free:
                m = el; ep = {p for p, _, _ in el}; rest = [p for p, d in enumerate(s) if d['name'][:2] == 'w:' and p not in ep]
            else:
                m = [o for o, r in zip(el, torch.rand(len(el)).tolist()) if r < self.mask_rate] if self.mask_rate > 0 else []
                if not m: m = [el[int(torch.randint(len(el), ()))]]
                rest = []
            rows = list(range(q, q + len(m) + len(rest))); q += len(m) + len(rest)
            batch.append((e, self._masked(s, [p for p, _, _ in m] + rest, rows))); sel.append(i)
            tgt += [(r, c, t) for r, (_, c, t) in zip(rows, m)]
        if not batch: return torch.zeros((), device=dev), 0
        assert q <= self.max_mask, q
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.detach_image):
            v = F.normalize(self.image(img_vecs.index_select(0, torch.tensor(sel, device=img_vecs.device))), dim=-1)
        if not self.poe:
            drop = torch.rand(len(sel), device=dev) < self.null_p
            v = torch.where(drop.unsqueeze(1), F.normalize(self.v_null, dim=0).expand_as(v), v)
        Z = tm.extra['word_base'].detach().expand(q, self.D).clone().requires_grad_(True)
        tm.data_fn = lambda kind, rows: Z.index_select(0, rows)
        tm.detach_norms = True
        try:
            s_lin = tm(batch)
        finally:
            tm.detach_norms = False; self._forget([a for _, a in batch])
        if self.poe:
            return self._poe_loss(s_lin, Z, v, tgt)
        cav, = torch.autograd.grad((s_lin * v).sum(), Z, create_graph=True)   # [q, D]: the open wire of every masked word
        if self.ctx_free or self.ar: cav = F.normalize(cav, dim=1)   # all-neutral caption: centred output 0, cavity magnitude undefined -> direction only
        by_cls = defaultdict(list)
        for r, c, t in tgt: by_cls[c].append((r, t))
        lp = []
        for c, items in by_cls.items():
            U = self._word_vecs(self.vocab[c]); o = self._off[c]
            r = torch.tensor([a for a, _ in items], device=dev); t = torch.tensor([b for _, b in items], device=dev)
            lg = self.log_scale.exp() * cav.index_select(0, r) @ U.T + self.b[o:o + len(U)]
            lp.append(lg.gather(1, t.view(-1, 1)).squeeze(1) - torch.logsumexp(lg, 1))
        lp = torch.cat(lp)
        return -lp.mean(), len(lp)

    def _poe_loss(self, s_lin, Z, v, tgt):
        dev = self.b.device
        own, = torch.autograd.grad((s_lin * v.detach()).sum(), Z, retain_graph=True)                       # G^T v_I (scale only)
        pro, = torch.autograd.grad((s_lin * self.probe.expand_as(v)).sum(), Z, retain_graph=True)          # G^T e (prior feature)
        res, = torch.autograd.grad((s_lin * (v - v.mean(0, keepdim=True))).sum(), Z, create_graph=True)  # G^T (v_I - vbar)
        res = res / own.norm(dim=1, keepdim=True).clamp(min=1e-6)
        pf = F.normalize(pro, dim=1) @ self.P.T
        by_cls = defaultdict(list)
        for r, c, t in tgt: by_cls[c].append((r, t))
        lp, lp0, lpi = [], [], []
        for c, items in by_cls.items():
            U = self._word_vecs(self.vocab[c]); o = self._off[c]
            r = torch.tensor([a for a, _ in items], device=dev); t = torch.tensor([b for _, b in items], device=dev).view(-1, 1)
            l0 = self.log_scale0.exp() * pf.index_select(0, r) @ U.detach().T + self.b[o:o + len(U)]
            l1 = l0.detach() + self.log_scale.exp() * res.index_select(0, r) @ U.T
            lp0.append(l0.gather(1, t).squeeze(1) - torch.logsumexp(l0, 1)); lp.append(l1.gather(1, t).squeeze(1) - torch.logsumexp(l1, 1))
        lp, lp0 = torch.cat(lp), torch.cat(lp0)
        self.last_stats = {'ce': -lp.mean().item(), 'ce_prior': -lp0.mean().item(), 'pmi': (lp - lp0).mean().item()}
        return -(lp.mean() + lp0.mean()), len(lp)

    # ---- evaluation
    @torch.no_grad()
    def linear_maps(self, items):
        """items: [(einsum, symbols, slot)] -> (J [n, out, D], base [n, out], n1 [n], sd [n], n2 [n]) in float64: the masked caption's
        text output as an exact affine map of the masked word vector u under frozen normalisations,
            s_lin(u) = gain * C((J u - base) / n1) / (sd * n2),   C = mean subtraction."""
        tm = self.text; D = self.D; dev = self.b.device; self._mask_bank()
        assert tm.centre and tm.engine == 'levelwise', 'cavity eval needs text.centre and the levelwise engine'
        if not hasattr(tm, '_plans'): tm._plans, tm._struct_ids, tm._structs = {}, {}, []   # before any forward (TNModel.forward)
        n = len(items); per = D + 1
        arrs = [self._masked(s, [p], [g * per + j]) for g, (e, s, p) in enumerate(items) for j in range(per)]
        batch = [(items[g][0], a) for g, a in zip((g for g in range(n) for _ in range(per)), arrs)]
        Z = torch.cat([torch.eye(D, device=dev), tm.extra['word_base'].detach().view(1, D)]).repeat(n, 1)
        tm.data_fn = lambda kind, rows: Z.index_select(0, rows)
        groups = defaultdict(list)
        try:
            for k, (e, a) in enumerate(batch):
                sid, rows = tm._plan(e, a); groups[sid].append((k, rows))
            real, ls, base, bls = tm.centred_parts(groups)
        finally:
            self._forget(arrs)
        real, ls, base, bls = real.double().view(n, per, -1), ls.double().view(n, per), base.double().view(n, per, -1)[:, -1], bls.double().view(n, per)[:, -1]
        top = torch.maximum(ls[:, -1], bls)
        J = (real[:, :D] * (ls[:, :D] - top.unsqueeze(1)).exp().unsqueeze(2)).transpose(1, 2)   # [n, out, D]: column j = J e_j
        b0 = base * (bls - top).exp().unsqueeze(1)
        r0 = real[:, -1] * (ls[:, -1] - top).exp().unsqueeze(1)   # the neutral caption (u = word_base): r0 = J word_base
        d0 = r0 - b0; n1 = d0.norm(dim=1)
        x0 = d0 / n1.unsqueeze(1); xc = x0 - x0.mean(1, keepdim=True)
        sd = (xc.pow(2).mean(1) + tm.norm_head.eps).sqrt()
        g = tm.norm_head.weight.double() if tm.norm_head.weight is not None else torch.ones(J.shape[1], dtype=torch.float64, device=dev)
        n2 = (g * xc / sd.unsqueeze(1)).norm(dim=1)
        return J, b0, n1, sd, n2, r0

    def _s_lin(self, U, J, b0, n1, sd, n2):
        # U [K, D] -> [K, out] (float64) for one masked caption
        tm = self.text
        g = tm.norm_head.weight.double() if tm.norm_head.weight is not None else 1.0
        X = (U.double() @ J.T - b0) / n1
        return g * (X - X.mean(1, keepdim=True)) / (sd * n2)

    @torch.no_grad()
    def pmi_matrix(self, captions, img_vecs, return_parts=False):
        """PMI(c, I) for every caption x image: [B_c, B_i] (every in-vocabulary word masked in turn)."""
        dev = self.b.device
        if getattr(self, '_vcache', (None,))[0] is not img_vecs:   # global retrieval scores every caption chunk against the same images
            self._vcache = (img_vecs, F.normalize(self.image(img_vecs.to(dev)), dim=-1).double())
        V = self._vcache[1]; vn = F.normalize(self.v_null, dim=0).double()
        out = torch.zeros(len(captions), len(V), dtype=torch.float64, device=dev); lpi = torch.zeros_like(out)
        occ = [(i, e, s, p, c, t) for i, (e, s) in enumerate(captions) for p, c, t in self._eligible(e, s)]
        sc = self.log_scale.exp().double(); Ucache = {}
        for g0 in range(0, len(occ), self.eval_group):
            chunk = occ[g0:g0 + self.eval_group]
            J, b0, n1, sd, n2, _ = self.linear_maps([(e, s, p) for _, e, s, p, _, _ in chunk])
            for k, (i, _, _, _, c, t) in enumerate(chunk):
                if c not in Ucache: Ucache[c] = self._word_vecs(self.vocab[c])
                S = self._s_lin(Ucache[c], J[k], b0[k], n1[k], sd[k], n2[k])   # [K, out]
                bb = self.b[self._off[c]:self._off[c] + len(S)].double().unsqueeze(1)
                lg = sc * S @ V.T + bb; lgn = sc * S @ vn + bb.squeeze(1)
                lp = lg[t] - torch.logsumexp(lg, 0); lpn = lgn[t] - torch.logsumexp(lgn, 0)
                out[i] += lp - lpn; lpi[i] += lp
        return (out.float(), lpi.float()) if return_parts else out.float()

    def logits(self, captions, img_vecs):
        return torch.zeros(len(captions), len(img_vecs), device=self.b.device)

    def eval_logits(self, captions, img_vecs):
        # added to (nce arm: nothing) or replacing (prediction-only arm) the pooled readout at evaluation
        return self.logits(captions, img_vecs) if self.nce else self.pmi_matrix(captions, img_vecs)
