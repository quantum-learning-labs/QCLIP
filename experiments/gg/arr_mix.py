"""OUR words with a STRONG reader's arrangement: what would C256 gain on COCO5k if it read the arrangement as well as BLIP does?   (32 best candidates of C256, 4,000 queries per direction, cross-fitted rankers)
 d_j = BLIP(real caption) - BLIP(rearranged caption j) on the same photo.
 control   C256's word score + how strongly BLIP separates the two arrangements, |d_j| (says nothing about which one it prefers)
 test      the same + the sign: d_j.   LEAKS: on photos that do not match, BLIP prefers the odd-sounding rearrangement, so the sign also says whether the words fit
 clean     the same with d_j replaced by its excess over what other photos with the same word fit show (fit = BLIP's best score over all arrangements, 40 levels, per number of alternatives; learned on the other folds)
 -> out/gg/arr/mix.json"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ['arr_blip.py', 'none']; import arr_blip as AB; from torch.nn.functional import logsigmoid
OUT = 'out/gg/arr/'; D = torch.load(OUT + 'blip.pt', weights_only=False); g = torch.Generator().manual_seed(0); R = {}; tot = []
def hits(z, Y): best = z.masked_fill(~Y, -1e9).max(1).values; rk = (z > best[:, None]).sum(1).float() + 1e3 * (~Y.any(1)).float(); return torch.stack([(rk < k).float() for k in (1, 5, 10)], 1) * 100
for side, w, s, Y in (('photo for caption', D['w1'], D['s1'], D['photos'] == D['own'][:, None]), ('caption for photo', D['w2'], D['s2'], D['own2'])):
    d = s[..., :1] - s[..., 1:]; on = ~d.isnan(); d = d.nan_to_num(0); n = on.sum(-1, keepdim=True).clamp(min=1).float(); a = d.abs(); folds = torch.randint(4, (len(w),), generator=g)
    con = torch.cat([w[..., None], a.sum(-1, keepdim=True) / n, a.max(-1, keepdim=True).values, on.sum(-1, keepdim=True).float()], -1); sig = torch.cat([d.sum(-1, keepdim=True) / n, d.min(-1, keepdim=True).values, d.max(-1, keepdim=True).values, (logsigmoid(d) * on).sum(-1, keepdim=True)], -1)
    fit = s.nan_to_num(-1e9).max(-1).values; r = torch.zeros_like(d); wrong = ~Y
    for f in range(4):
        tr, te = folds != f, folds == f; e = torch.quantile(fit[tr].flatten()[::3], torch.linspace(0, 1, 41)[1:-1]); bt, be = torch.bucketize(fit[tr], e), torch.bucketize(fit[te], e); dt, ot = d[tr], on[tr] & wrong[tr][..., None]
        for q in range(40): sel = (bt == q)[..., None] & ot; mu, sd = dt[sel].mean(), dt[sel].std() + 1e-3; hit = (be == q)[..., None] & on[te]; r[te] = torch.where(hit, (d[te] - mu) / sd, r[te])
    con2 = torch.cat([con, r.abs().sum(-1, keepdim=True) / n, r.abs().max(-1, keepdim=True).values], -1); cln = torch.cat([r.sum(-1, keepdim=True) / n, r.min(-1, keepdim=True).values, r.max(-1, keepdim=True).values, (logsigmoid(r) * on).sum(-1, keepdim=True)], -1)
    Z = {'C256 words': w, 'control 2': AB.ranker(con2, Y, folds), 'clean': AB.ranker(torch.cat([con2, cln], -1), Y, folds), 'control': AB.ranker(con, Y, folds), 'test': AB.ranker(torch.cat([con, sig], -1), Y, folds)}; h = {k: hits(z, Y) for k, z in Z.items()}; x = h['clean'] - h['control 2']; tot.append(x.sum(1)); leak = (h['test'] - h['control']).sum(1).mean().item(); R[f'{side}, leaking version'] = leak; print(f'{side}: leaking version adds %+.1f; excess on the right photo %.2f, on others %.2f' % (leak, r[on & Y[..., None]].mean(), r[on & ~Y[..., None]].mean()))
    for k in h: R[f'{side}, {k}'] = h[k].mean(0).tolist(); print(f'{side:18s} {k:12s} R@1/5/10 ' + ' '.join('%.1f' % v for v in h[k].mean(0)) + '  sum %.1f' % h[k].mean(0).sum())
    bs = torch.stack([x[torch.randint(len(x), (len(x),), generator=g)].sum(1).mean() for _ in range(2000)]); R[f'{side}, gain'] = [x.sum(1).mean().item(), bs.quantile(.025).item(), bs.quantile(.975).item()]; print(f'{side}: BLIP-level arrangement reading on our words adds (clean) %+.1f [%+.1f, %+.1f], R@1 %+.1f' % (*R[f'{side}, gain'], x[:, 0].mean()))
bs = torch.stack([sum(x[torch.randint(len(x), (len(x),), generator=g)].mean() for x in tot) for _ in range(2000)]); R['both'] = [sum(x.mean().item() for x in tot), bs.quantile(.025).item(), bs.quantile(.975).item()]; print('both directions: %+.1f [%+.1f, %+.1f]' % tuple(R['both'])); json.dump(R, open(OUT + 'mix.json', 'w'), indent=1); print('MIX DONE')
