"""T2: can COCO captions teach image-driven direction once the noun habit has its own score?  GG pointer frozen; only small role heads are trained.
{full = crop + geometry, geom} x {no noun score, n = noun score trained and dropped at test} x {cap = 240k COCO caption frames, vgp = VG relations fed as captions}.
Data, pointer, head and word-free test are roleid_ptr.py's, verbatim (run from the gg worktree)."""
import sys, json, torch
out, seed = sys.argv[1], sys.argv[2]; sys.argv = ['experiments/gg/roleid_ptr.py', seed]; __file__ = sys.argv[0]
src = open(__file__).read().split("arms = [('vg', 'quad')")[0]; assert src.count('cap = cap[:len(vgf)]') == 1; exec(src.replace('cap = cap[:len(vgf)]', 'cap = cap[:240000]'))
def view(x, inp): return x if inp == 'full' else torch.cat([x[..., :512] * 0, x[..., 512:]], -1)
arms = [(s_, i_, z_) for s_ in ('cap', 'vgp') for i_ in ('full', 'geom') for z_ in ('', 'n')]; H, O = {}, {}
for k in arms: torch.manual_seed(100 + SEED); H[k] = Head('mlp').to(dev); O[k] = torch.optim.AdamW(H[k].parameters(), 1e-3, weight_decay=1e-4)
torch.manual_seed(SEED); loss = collections.defaultdict(float); n_ = collections.Counter()
for sname, lo, hi, ep in (('cap', 0, nC, 3), ('vgp', nC, len(fr), 4)):
    for e in range(ep):
        for q in (torch.randperm(hi - lo) + lo).split(1024):
            x, t, N, lx, ns, no = batch(q); keep = t[:, 0] >= 0; Z = torch.logsumexp(N.flatten(1), 1)
            for k in [a_ for a_ in arms if a_[0] == sname]:
                h = H[k].eta(view(x, k[1]), t); dl = h[:, :, None] - h[:, None]
                if k[2]: dl = dl + (H[k].word(ns, t) - H[k].word(no, t))[:, None, None]
                l = -(torch.logsumexp((N + F.logsigmoid(dl)).flatten(1), 1) - Z)[keep].mean(); O[k].zero_grad(); l.backward(); O[k].step()
                if e == ep - 1: loss[k] += l.item(); n_[k] += 1
        print(sname, 'epoch', e, f'{time.time() - t0:.0f}s', flush=True)
items = {}
for k in arms:
    H[k].eval()
    with torch.no_grad(): h = H[k].eta(view(XT, k[1]), tk); d = h[:, 0] - h[:, 1]; rep('_'.join(k), d); items['_'.join(k)] = d.cpu().tolist()
json.dump(dict(res=res, items=items, known=known.tolist(), geo=sp.tolist(), img=cl.tolist(), pred=[r[2] for r in te], loss={'_'.join(k): loss[k] / n_[k] for k in arms}, n_cap=nC, n_vg=len(vgf)), open(out, 'w')); print('T2 DONE')
