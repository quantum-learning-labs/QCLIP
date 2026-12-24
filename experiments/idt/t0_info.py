"""T0: how much does one COCO caption teach about relation direction through GG's frozen pointer?  (eval only)
w = normalised pointer weight over ordered site pairs (nouns, modifiers, symmetric predicate head).  With no direction knowledge (s = 1/2) the score for the
direction of an unordered pair {a,b} is (w_ab - w_ba)/2, so information relative to a perfect pointer (1/4) is  I_rel = E sum_{a<b} (w_ab - w_ba)^2.
Reuses roleid.py's definitions verbatim (run from the gg worktree; writes only to the path given)."""
import sys, json, torch
src = open('experiments/gg/roleid.py').read(); out = sys.argv[1]; runs = sys.argv[2:]; sys.argv = ['experiments/gg/roleid.py', '0']
src = src.split("arms = [('vg', 'quad')")[0].replace('fr = fr[:240000]', 'fr = fr[:20000]'); __file__ = 'experiments/gg/roleid.py'
assert 'fr[:20000]' in src and 'optim' not in src; exec(src)
res = {}
for run in runs:
    g = load(run); S = {k: [] for k in ('info', 'contrast', 'same', 'top')}
    for q in torch.arange(len(fr)).split(500):
        x, t, N, lx, ns, no = batch(q); w = (N - torch.logsumexp(N.flatten(1), 1)[:, None, None]).exp(); d = (w - w.transpose(1, 2)).abs(); keep = t[:, 0] >= 0
        S['info'].append((d.pow(2).sum((1, 2)) / 2)[keep]); S['contrast'].append((d.sum((1, 2)) / 2)[keep]); S['same'].append(w.diagonal(dim1=1, dim2=2).sum(1)[keep]); S['top'].append(w.flatten(1).amax(1)[keep])
    S = {k: torch.cat(v).cpu() for k, v in S.items()}; assert float(S['info'].max()) <= 1 + 1e-4
    i = S['info'].sort().values; res[run] = {k: round(v.mean().item(), 4) for k, v in S.items()} | {'n': len(i), 'info_median': round(i[len(i) // 2].item(), 4), 'share_of_info_in_top10pct': round((i[-len(i) // 10:].sum() / i.sum()).item(), 3), 'frac_info_below_.05': round((i < .05).float().mean().item(), 3)}
    print(run, res[run], flush=True)
json.dump(res, open(out, 'w'), indent=1); print('T0 DONE')
