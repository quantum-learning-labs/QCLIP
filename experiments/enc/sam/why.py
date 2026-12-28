"""Where the SAM pointer goes wrong (after the result; explains, decides nothing)."""
import sys, torch
sys.path.insert(0, '/cs/research/pplv/comp_bridge/qclip_wt/gg/experiments/gg'); import mask as K
O = sys.argv[1]; it = torch.load('/cs/research/pplv/comp_bridge/qclip_wt/gg/out/gg/mask/items.pt', weights_only=False)['old']; t = it['box']; once = it['once']; print('items', len(t), 'both names occur once in the photo', int(once.sum()))
R = {a: [torch.load(f'{O}/{a}_s{s}.pt', weights_only=False, map_location='cpu')['res'] for s in range(3)] for a in ('det', 'win', 'sam')}; exd, exs = R['det'][0]['exists'], R['sam'][0]['exists']; av = lambda f, a: sum(f(r) for r in R[a]) / 3
for a in R:
    hit = lambda r: r['best']['iou'] >= .5; oth = lambda r: torch.stack([torch.stack([(K.iou(z, p).max() >= .5) if len(z) else torch.tensor(False) for z, p in zip(it['twin'][i], r['best']['pick'][i])]) for i in range(len(t))]); ot = [oth(r) for r in R[a]]; ex = R[a][0]['exists']; bothc = ex.all(1)
    ms = [~hit(r) & ex for r in R[a]]; f = lambda g: sum(g(r, o)[m].float().mean() for r, o, m in zip(R[a], ot, ms)).item() / 3
    print(f"{a}: right on objects WITH a detector box {av(lambda r: hit(r)[exd].float().mean(), a):.3f} (n {int(exd.sum())}), without one but with a SAM region {av(lambda r: hit(r)[~exd & exs].float().mean(), a):.3f} (n {int((~exd & exs).sum())}) | both right when both have a region {av(lambda r: r['best']['both'][bothc].mean(), a):.3f} (n {int(bothc.sum())}) | names once in photo: both {av(lambda r: r['best']['both'][once].mean(), a):.3f}")
    print(f"   misses with a region present: another object of the same name {f(lambda r, o: o):.3f}, partial overlap .3-.5 {f(lambda r, o: (r['best']['iou'] >= .3)):.3f}, centre inside the object {f(lambda r, o: r['best']['inside']):.3f}, almost no overlap {f(lambda r, o: r['best']['iou'] < .05):.3f} | both right if same-name objects count {sum(((hit(r) | o).all(1)).float().mean() for r, o in zip(R[a], ot)).item() / 3:.3f}")
print('WHY DONE')
