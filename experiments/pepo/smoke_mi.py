"""P4 smoke helper (wf5): neighbour MI of K on held photos (non-dev), at init (same build as run(): torch.manual_seed(seed)) and for a trained model.
Reports per-photo mean neighbour MI: median over photos, spread across photos (SD of photo means), and the between-photo share of the MI variance
(does trained phi make K depend on the photo?).
wf8: mi_* are on the bond network (for field arms, D: without the readout field); *_w = with the field; copy share mean and per-cell SD.  Usage: python smoke_mi.py <comb.pt> <cells.pt> <keep.pt> <arm> <seed> [trained.pt ...]"""
import sys, json, torch, pepo as P
comb, cells, keepf, arm, seed = sys.argv[1:6]; trained = sys.argv[6:]
d = torch.load(comb, mmap=True, weights_only=False); c = torch.load(cells, mmap=True, weights_only=False); kp = torch.load(keepf, weights_only=False)
N, ntr = len(d['V']), d['ntr']; assert len(c['X']) == N; cidx = torch.arange(N)                                     # cells8 is in comb row order
rows = [i for i in range(ntr, N) if not kp['dev'][i] and cidx[i] >= 0][:256]; g = int(round(c['X'].shape[1] ** .5))
z = P.cell_z(c['X'][cidx[torch.tensor(rows)]].to(P.dev), g); pos = P.edges(g)[1].to(P.dev)
@torch.no_grad()
def stats(M):
    M.eval(); mis = []
    miw, cs = [], []
    for j in range(0, len(rows), 32):
        lat = M.lattice(M.prep_z(z[j:j + 32])); mis.append(P.insertion_mi(lat.get('Kh_bond', lat['Kh'])[:, pos]).float())   # wf8: bond network (field arms: without the field)
        if 'Kh_bond' in lat: miw.append(P.insertion_mi(lat['Kh'][:, pos]).float())
        if 'w' in lat: cs.append(lat['w'][..., :M.KG // 2].sum(-1))
    mi = torch.cat(mis); pm = mi.mean(1)                                                     # [photos, edges], per-photo mean
    out = dict(n_photos=len(rows), mi_nbr_median=mi.median().item(), mi_nbr_q10=mi.quantile(.1).item(), mi_nbr_q90=mi.quantile(.9).item(),
               photo_mean_median=pm.median().item(), photo_mean_sd=pm.std().item(), photo_mean_q10=pm.quantile(.1).item(), photo_mean_q90=pm.quantile(.9).item(),
               between_photo_var_share=(pm.var() / mi.var().clamp_min(1e-30)).item(), within_photo_sd=mi.std(1).mean().item())
    if miw: w_ = torch.cat(miw); out.update(mi_nbr_median_w=w_.median().item(), mi_nbr_q10_w=w_.quantile(.1).item())   # wf8: MI as the score sees it
    if cs: c_ = torch.cat(cs); out.update(copy_share=c_.mean().item(), copy_share_cell_sd=c_.std(-1).mean().item())
    return out
torch.manual_seed(int(seed)); M = P.build(arm, d['nn'], d['nt'], g).to(P.dev); out = {'init': stats(M)}
for f in trained: M.load_state_dict(torch.load(f, map_location=P.dev, weights_only=False)['model']); out[f.rsplit('/', 1)[-1]] = stats(M)
print('SMOKE_MI ' + json.dumps(out), flush=True)
