"""Step 8A control: autoregressive captioner on the same image encoder. The image TN's object leaves o_j (base + crop + class, as
the literal readout uses) are projected to d, plus one token per directed image edge (subject, object, predicate: W [o_s; o_o] +
q_p, the same relation information the literal readout gets), and read by a small transformer decoder (cross-attention), which predicts the caption's
words left to right (the words of the stored pregroup diagram, lower-cased; vocabulary = most frequent train words + unk).
A learned 'null image' token replaces the objects for a fraction null_p of the training captions, so the same decoder also models
P(c) without an image. Retrieval / choice score = log P(c | I) - log P(c | null) (the language-prior correction; constant per caption
for text->image). Interface as LiteralReadout: literal_loss (mean token cross-entropy on the batch diagonal), eval_logits, nce=False."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from modules.models.fusion.caption_graph import WORDS

PAD, BOS, EOS, UNK = 0, 1, 2, 3


class CaptionerReadout(nn.Module):
    def __init__(self, obj_dim, d=256, layers=2, heads=4, vocab=5000, max_len=24, null_p=0.1, weight=1.0, n_pred=56, edges=True, **_):
        super().__init__()
        self.D, self.d, self.V, self.max_len, self.null_p, self.weight, self.nce = obj_dim, d, vocab, max_len, null_p, float(weight), False
        self.edges = edges; self.inp_e = nn.Linear(2 * obj_dim, d); self.pred = nn.Embedding(n_pred, d)
        self.inp = nn.Linear(obj_dim, d); self.null = nn.Parameter(torch.randn(1, d) * 0.02); self.img_tok = nn.Parameter(torch.randn(1, d) * 0.02)
        self.emb = nn.Embedding(vocab, d); self.pos = nn.Parameter(torch.randn(max_len + 2, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers); self.ln = nn.LayerNorm(d); self.out = nn.Linear(d, vocab)
        self.vocab = []; self._vidx = {}
        self.text = None; self.image = None
        self.override = {}   # graph row -> (object rows, relations): graph-choice tools (corrupted graphs), as StructReadout

    def get_extra_state(self):
        return {'vocab': self.vocab}

    def set_extra_state(self, state):
        self.vocab = list(state['vocab']); self._vidx = {w: i + 4 for i, w in enumerate(self.vocab)}

    def build_vocab(self, df):
        from collections import Counter
        cnt = Counter(); n = 0
        for ss in df['captions_symbols']:
            for s_ in (ss if ss and isinstance(ss[0], list) else [ss]):
                w = WORDS.get(id(s_))
                if w is not None: cnt.update(w); n += len(w)
        self.set_extra_state({'vocab': [w for w, _ in cnt.most_common(self.V - 4)]})
        return {'size': len(self.vocab) + 4, 'token_coverage': sum(cnt[w] for w in self.vocab) / max(1, n)}

    def _tokens(self, captions):
        dev = self.null.device; seqs = []
        for _, s_ in captions:
            w = (WORDS.get(id(s_)) or [])[:self.max_len]
            seqs.append([self._vidx.get(x, UNK) for x in w] + [EOS])
        L = max(map(len, seqs)); tok = torch.full((len(seqs), L), PAD, dtype=torch.long)
        for i, t in enumerate(seqs): tok[i, :len(t)] = torch.tensor(t)
        return tok.to(dev)

    def _memory(self, img_vecs):
        # [Bi, 1+M+E, d] (image token, projected objects, edge tokens) and key padding mask (True = pad)
        im = self.image; dev = self.null.device
        rows = img_vecs[:, 0].round().long().tolist(); st = im.obj_start
        objs_of = lambda r: list(self.override[r][0]) if r in self.override else list(range(st[r], st[r + 1]))
        rels_of = lambda r: self.override[r][1] if r in self.override else im.rel[r]
        n = [len(objs_of(r)) for r in rows]; M = max(n) if n else 0
        idx = torch.tensor([j for r in rows for j in objs_of(r)], dtype=torch.long, device=dev)
        X = im._data('x', idx) if len(idx) else torch.zeros(0, self.D, device=dev)
        O = self.inp(X)
        ed = [[e for e in rels_of(r) if e[0] != e[1]] if self.edges else [] for r in rows]; E = max(map(len, ed)) if ed else 0
        mem = torch.zeros(len(rows), 1 + M + E, self.d, device=dev); pad = torch.ones(len(rows), 1 + M + E, dtype=torch.bool, device=dev)
        mem[:, 0] = self.img_tok; pad[:, 0] = False; o = 0
        for i, k in enumerate(n):
            mem[i, 1:k + 1] = O[o:o + k]; pad[i, 1:k + 1] = False
            if ed[i]:
                s_ = torch.tensor([o + e[0] for e in ed[i]], device=dev); o_ = torch.tensor([o + e[1] for e in ed[i]], device=dev)
                p_ = torch.tensor([e[2] for e in ed[i]], device=dev)
                mem[i, 1 + M:1 + M + len(ed[i])] = self.inp_e(torch.cat([X[s_], X[o_]], 1)) + self.pred(p_); pad[i, 1 + M:1 + M + len(ed[i])] = False
            o += k
        return mem, pad

    def _seq_logp(self, tok, mem, pad):
        # tok [N, L] targets (EOS-terminated, PAD after); mem [N, S, d] -> per-sequence sum log p [N] and token count [N]
        N, L = tok.shape
        x = torch.cat([torch.full((N, 1), BOS, dtype=torch.long, device=tok.device), tok[:, :-1]], 1)
        h = self.emb(x) + self.pos[:L].unsqueeze(0)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tok.device), 1)
        h = self.dec(h, mem, tgt_mask=causal, tgt_key_padding_mask=(x == PAD) & (torch.arange(L, device=tok.device) > 0), memory_key_padding_mask=pad)
        lp = torch.log_softmax(self.out(self.ln(h)), -1).gather(2, tok.unsqueeze(2)).squeeze(2)
        valid = tok != PAD
        return (lp * valid).sum(1), valid.sum(1)

    def _null_mem(self, N):
        return self.null.expand(N, 1, self.d), torch.zeros(N, 1, dtype=torch.bool, device=self.null.device)

    def literal_loss(self, captions, img_vecs):
        tok = self._tokens(captions); mem, pad = self._memory(img_vecs)
        drop = torch.rand(len(captions), device=tok.device) < self.null_p
        if drop.any():   # null image: the null token in slot 0, objects masked
            mem = mem.clone(); mem[drop, 0] = self.null.squeeze(0); pad = pad.clone(); pad[drop, 1:] = True
        lp, n = self._seq_logp(tok, mem, pad)
        return -lp.sum() / n.sum().clamp_min(1), int(n.sum())

    @torch.no_grad()
    def eval_logits(self, captions, img_vecs, max_seq=8192):
        """[B_c, B_i]: log P(c | I) - log P(c | null)."""
        tok = self._tokens(captions); mem, pad = self._memory(img_vecs); Bc, Bi = len(captions), len(img_vecs)
        prior, _ = self._seq_logp(tok, *self._null_mem(Bc))
        out = torch.empty(Bc, Bi, device=tok.device)
        per = max(1, max_seq // Bi)
        for c0 in range(0, Bc, per):
            c1 = min(Bc, c0 + per); k = c1 - c0
            t = tok[c0:c1].unsqueeze(1).expand(k, Bi, -1).reshape(k * Bi, -1)
            lp, _ = self._seq_logp(t, mem.unsqueeze(0).expand(k, -1, -1, -1).reshape(k * Bi, *mem.shape[1:]),
                                   pad.unsqueeze(0).expand(k, -1, -1).reshape(k * Bi, -1))
            out[c0:c1] = lp.view(k, Bi)
        return out - prior.unsqueeze(1)

    def logits(self, captions, img_vecs):
        return self.eval_logits(captions, img_vecs)
