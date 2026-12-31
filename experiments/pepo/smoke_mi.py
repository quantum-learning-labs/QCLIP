"""P4 smoke helper (wf5): neighbour MI of K on held photos (non-dev), at init (same build as run(): torch.manual_seed(seed)) and for a trained model.
Reports per-photo mean neighbour MI: median over photos, spread across photos (SD of photo means), and the between-photo share of the MI variance
(does trained phi make K depend on the photo?).  Usage: python smoke_mi.py <comb.pt> <cells.pt> <keep.pt> <arm> <seed> [trained.pt ...]"""
import sys, json, torch, pepo as P
comb, cells, keepf, arm, seed = sys.argv[1:6]; trained = sys.argv[6:]
d = torch.load(comb, mmap=True, weights_only=False); c = torch.load(cells, mmap=True, weights_only=False); kp = torch.load(keepf, weights_only=False)
N, ntr = len(d['V']), d['ntr']; assert len(c['X']) == N; cidx = torch.arange(N)                                     # cells8 is in comb row order
rows = [i for i in range(ntr, N) if not kp['dev'][i] and cidx[i] >= 0][:256]; g = int(round(c['X'].shape[1] ** .5))
z = P.cell_z(c['X'][cidx[torch.tensor(rows)]].to(P.dev), g); pos = P.edges(g)[1].to(P.dev)
@torch.no_grad()
def stats(M):
    M.eval(); mis = []
    for j in range(0, len(rows), 32): mis.append(P.insertion_mi(M.lattice(M.prep_z(z[j:j + 32]))['Kh'][:, pos]).float())
    mi = torch.cat(mis); pm = mi.mean(1)                                                     # [photos, edges], per-photo mean
    return dict(n_photos=len(rows), mi_nbr_median=mi.median().item(), mi_nbr_q10=mi.quantile(.1).item(), mi_nbr_q90=mi.quantile(.9).item(),
                photo_mean_median=pm.median().item(), photo_mean_sd=pm.std().item(), photo_mean_q10=pm.quantile(.1).item(), photo_mean_q90=pm.quantile(.9).item(),
                between_photo_var_share=(pm.var() / mi.var().clamp_min(1e-30)).item(), within_photo_sd=mi.std(1).mean().item())
torch.manual_seed(int(seed)); M = P.build(arm, d['nn'], d['nt'], g).to(P.dev); out = {'init': stats(M)}
for f in trained: M.load_state_dict(torch.load(f, map_location=P.dev, weights_only=False)['model']); out[f.rsplit('/', 1)[-1]] = stats(M)
print('SMOKE_MI ' + json.dumps(out), flush=True)
