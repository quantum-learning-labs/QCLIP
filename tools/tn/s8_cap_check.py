"""Step 8A captioner control checks (CPU): eval_logits(c, I) == per-pair log P(c|I) - log P(c|null) computed one pair at a time;
causal (changing a later word leaves earlier token log-probs unchanged); gradients reach decoder, null token and object leaves.
  PYTHONPATH=. python tools/tn/s8_cap_check.py"""
import torch, torch.nn as nn
from modules.models.fusion.captioner import CaptionerReadout
from modules.models.fusion.caption_graph import WORDS
torch.manual_seed(0); D = 8
class Image:
    def __init__(self, nobj):
        self.obj_start = [0]
        for n in nobj: self.obj_start.append(self.obj_start[-1] + n)
        self.X = nn.Parameter(torch.randn(self.obj_start[-1], D))
        self.rel = [[(0, 1, 2)], [(1, 3, 0), (2, 0, 4), (3, 3, 1)], []]
    def _data(self, kind, rows): return self.X[rows]
cap = CaptionerReadout(D, d=32, layers=2, heads=4, vocab=20, max_len=10, n_pred=5).eval()
img = Image([2, 4, 1]); cap.__dict__['image'] = img
cap.set_extra_state({'vocab': ['w%d' % i for i in range(12)]})
caps = []
for c in range(4):
    s = [{'n': c}]; WORDS[id(s)] = ['w%d' % torch.randint(0, 14, ()).item() for _ in range(torch.randint(2, 7, ()).item())]; caps.append(('e', s))
X = torch.tensor([[0.], [1.], [2.]]); ok = True
with torch.no_grad():
    L = cap.eval_logits(caps, X, max_seq=5)
    ref = torch.zeros(4, 3)
    for c in range(4):
        tok = cap._tokens([caps[c]]); pr, _ = cap._seq_logp(tok, *cap._null_mem(1))
        for i in range(3):
            m, p = cap._memory(X[i:i + 1]); ref[c, i] = cap._seq_logp(tok, m, p)[0] - pr
e = float((L - ref).abs().max()); print(f'[1] batched vs per-pair: {e:.1e}'); ok &= e < 1e-4
with torch.no_grad():
    tok = cap._tokens([caps[0]]); m, p = cap._memory(X[:1]); t2 = tok.clone(); t2[0, -2] = (t2[0, -2] + 1) % 20
    def tlp(t):
        N, Lq = t.shape; x = torch.cat([torch.full((N, 1), 1), t[:, :-1]], 1); h = cap.emb(x) + cap.pos[:Lq]
        h = cap.dec(h, m, tgt_mask=torch.triu(torch.ones(Lq, Lq, dtype=torch.bool), 1), memory_key_padding_mask=p)
        return torch.log_softmax(cap.out(cap.ln(h)), -1).gather(2, t.unsqueeze(2)).squeeze()
    e = float((tlp(tok)[:-2] - tlp(t2)[:-2]).abs().max()); print(f'[2] causal (earlier tokens unchanged): {e:.1e}'); ok &= e < 1e-5
cap.train()
cap.null_p = 0.0; loss, n = cap.literal_loss(caps[:3], X); loss.backward(); go = float(img.X.grad.norm())
cap.zero_grad(); cap.null_p = 1.0; loss1, _ = cap.literal_loss(caps[:3], X); loss1.backward()
gn = float(cap.null.grad.norm()); gx = float(img.X.grad.norm()) - go
print('[3] loss', float(loss), 'tokens', n, f'object grad (no drop) {go:.1e}; all dropped: null grad {gn:.1e}, extra object grad {gx:.1e}')
ok &= go > 0 and gn > 0 and abs(gx) < 1e-12
print('ALL OK' if ok else 'CHECK FAILED')
