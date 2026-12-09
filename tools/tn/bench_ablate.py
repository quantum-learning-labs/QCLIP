"""Benchmark a text.compose: hybrid TN with one of its two text paths switched off at eval.
usage: bench_ablate.py {tn_only|bow_only} <benchmark.py args...>
tn_only: the lexical path (bow_proj of the mean word vector) is zero, sentence = unit(TN) -> head.
bow_only: the TN path is zero, sentence = mix * unit(bow) -> head (= a BoW readout of the same word vectors)."""
import sys, runpy, torch
from modules.models.text.einsum_classical import TNModel
mode = sys.argv.pop(1)
if mode == 'tn_only':
    TNModel._bow_vec = lambda self, batch: torch.zeros(len(batch), self.out_dim, device=self._bank(0).device)
elif mode == 'bow_only':
    # only the outer call is zeroed (_centred for text.centre models, else _levelwise); inner tracked calls stay intact
    def zero(f):
        def g(self, groups, *a, **k):
            r = f(self, groups, *a, **k)
            return torch.zeros_like(r) if (self.centre or f is _c or not k) and torch.is_tensor(r) else r
        return g
    _c, _l = TNModel._centred, TNModel._levelwise
    TNModel._centred = zero(_c)
    TNModel._levelwise = lambda self, groups, *a, **k: (torch.zeros_like(_l(self, groups)) if not self.centre and not a and not k else _l(self, groups, *a, **k))
else:
    raise SystemExit('mode must be tn_only or bow_only')
sys.argv[0] = 'scripts/benchmark.py'
runpy.run_path('scripts/benchmark.py', run_name='__main__')
