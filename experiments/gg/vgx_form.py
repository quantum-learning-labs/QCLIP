"""Does the joint sum over assignments matter?  Trained models, nothing retrained: joint sum against separate pointers (vgx_ctrlib.grid_ll indep).   vgx_form.py <run> ...   -> out/gg/vgx/form.json"""
import json, os, sys, time, torch
RUNS = sys.argv[1:]; sys.argv = ['dials.py', 'none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dials as X, vgx_ctrlib as Q
Bo, G, dev = X.Bo, X.G, 'cuda'; torch.set_grad_enabled(False); data = X.Data(['c256']); ci = data.sets['test'][4]; C = data.enc['test']; R = {}; t0 = time.time()
deg = torch.zeros(len(C[0]), G.K + 1).scatter_add_(1, C[2].flatten(1), (C[3][:, :, 0] >= 0).float()[..., None].expand(-1, -1, 2).flatten(1))[:, :G.K]; many = deg.max(1).values >= 2; print('COCO captions with a noun in two or more relations: %.3f' % many.float().mean(), 'any relation %.3f' % (deg.max(1).values >= 1).float().mean(), flush=True)
def cross(m, S, rows, indep, ib=50, cb=500):
    out = torch.empty(len(rows), len(C[0]), device=dev)
    for i in range(0, len(rows), ib):
        x = m.image_state(S, rows[i:i + ib], dev); x['lp'] = {h: m.born_logp(x['phi'], h) for h in 'nm'}
        for j in range(0, len(C[0]), cb): out[i:i + ib, j:j + cb] = Q.grid_ll(G, m, x, [c[j:j + cb].to(dev) for c in C], None, indep)
    return out
for run in RUNS:
    m = Bo.load(run, data.V); P = {}
    for k in (False, True): L, b = (cross(m, data.S[w]['c256'], r, k) for w, r in (('test', data.sets['test'][1]), ('bank', torch.arange(1000)))); P[k] = L - Bo.lme(b)[None]; r = X.recalls(X.ranks(P[k], P[k], ci)); R[f'{run} {"separate" if k else "joint"}'] = dict(rsum=sum(r), R=r); print(run, 'separate pointers' if k else 'joint sum', 'COCO5k %.1f' % sum(r), ['%.1f' % v for v in r], f'[{time.time() - t0:.0f}s]', flush=True)
    d = (P[True] - P[False]).abs(); print('  largest difference where no noun is in two relations %.5f' % d[:, ~many.to(dev)].max(), ' mean size elsewhere %.3f nat' % d[:, many.to(dev)].mean(), flush=True); json.dump(R, open('out/gg/vgx/form.json', 'w'), indent=1)
print('FORM DONE')
