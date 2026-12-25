"""Pointer gate with DINOv2 features (reports/2026-12-25_gg_pointer_dino.md): point.py with other region features; everything else unchanged."""
import os, sys, torch, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); s = open(here + '/point.py').read(); FEAT, RING = 'clip', False
def IN(): return (256 if FEAT == 'both' else 128) * (2 if RING else 1) + 5
a, b = s.index('def sites_of('), s.index('def IOU('); s = s[:a] + '''DX = torch.load('out/gg/dino/sites.pt'); DI = torch.full((len(Str['mask']),), -1, dtype=torch.long); DI[DX['rows']] = torch.arange(len(DX['rows'])); _e = torch.arange(14, device=dev) / 14
def ovl(b): return ((torch.minimum(_e + 1 / 14, b[..., 3:4]) - torch.maximum(_e, b[..., 1:2])).clamp(min=0)[..., :, None] * (torch.minimum(_e + 1 / 14, b[..., 2:3]) - torch.maximum(_e, b[..., 0:1])).clamp(min=0)[..., None, :]).flatten(-2)
def ringw(b): h = (b[..., 2:] - b[..., :2]) / 2; w = (ovl(torch.cat([b[..., :2] - h, b[..., 2:] + h], -1).clamp(0, 1)) - ovl(b)).clamp(min=0) + 1e-6; return w / w.sum(-1, keepdim=True)     # surroundings: half the region's size on each side, the region itself cut out
RWIN = ringw(wbd)
def sites_of(SS, idx, win_):
    g = SS['geom'][idx].to(dev)[..., :5]; b = SS['box'][idx].to(dev).float(); m = SS['mask'][idx].to(dev); B = len(idx); rw = idx if SS is Str else u[idx]; di = DI[rw]; assert (di >= 0).all(); fs = []
    for src in (('clip', 'dino') if FEAT == 'both' else (FEAT,)):
        f, pt = (SS['feat'][idx], SS['grid'][idx]) if src == 'clip' else (DX['box'][di], DX['grid'][di]); f = f.to(dev).float(); pt = pt.to(dev).float().flatten(1, 2) if win_ or RING else None
        if win_: f = torch.cat([f, torch.einsum('wp,ipd->iwd', ww, pt)], 1)
        fs.append(F.normalize(f, dim=-1))
        if RING: r = ringw(b) @ pt; r = torch.cat([r, torch.einsum('wp,ipd->iwd', RWIN, pt)], 1) if win_ else r; fs.append(F.normalize(r, dim=-1))
    if win_: g = torch.cat([g, wg.expand(B, -1, -1)], 1); b = torch.cat([b, wbd.expand(B, -1, -1)], 1); m = torch.cat([m, m.new_ones(B, len(wbd))], 1)
    return torch.cat(fs, -1), g, b, m
''' + s[b:]
assert s.count('nn.Linear(133,') == 3; s = s.replace('nn.Linear(133,', 'nn.Linear(IN(),'); head, _ = s.split("ARMS = [('born'"); exec(head); va_ = {}
for f_, w_, r_ in (('clip', 0, 0), ('dino', 0, 0), ('both', 0, 0), ('clip', 1, 0), ('dino', 1, 0), ('both', 1, 0), ('clip', 1, 1), ('dino', 1, 1), ('both', 1, 1)):
    FEAT, RING = f_, bool(r_); n = f'{f_} {"boxes + windows" if w_ else "boxes"}{" + surroundings" if r_ else ""}'; M, v, cv = train('mlp', bool(w_), True); va_[n] = v; torch.save(M.state_dict(), f'out/gg/dino/point_{f_}_{w_}{r_}.pt'); show(n, test(n, lambda c, f, g, m, M=M: M(f, g, m), bool(w_)), f'| held-out phrases {v:.3f} (region exists {cv:.3f}) {time.time() - t0:.0f}s')
ch = max([k for k in va_ if not k.startswith('clip')], key=va_.get); bt = max([k for k in OUT if k.startswith('today')], key=lambda k: OUT[k]['both'].mean()); print('\nCHOSEN on held-out training photos:', ch, '| best today:', bt)
print('(1) both right, chosen - best today', boot(OUT[ch]['both'] - OUT[bt]['both'])); print('(2) direction reliable, chosen - G2 pointer', boot(OUT[ch]['dir'] - OUT['today G2']['dir'], rel_ok), '| all items', boot(OUT[ch]['dir'] - OUT['today G2']['dir']))
for x, y in (('dino boxes', 'clip boxes'), ('dino boxes + windows', 'clip boxes + windows'), ('both boxes + windows', 'clip boxes + windows'), ('dino boxes + windows + surroundings', 'dino boxes + windows'), ('clip boxes + windows + surroundings', 'clip boxes + windows')): print(f'   {x} - {y}: both right', boot(OUT[x]['both'] - OUT[y]['both']), ' one right', boot(OUT[x]['one'] - OUT[y]['one']))
k = OUT[ch]['both'].bool(); print('direction reliable where both right: %.3f (n %d), otherwise %.3f' % (OUT[ch]['dir'][rel_ok & k].mean(), int((rel_ok & k).sum()), OUT[ch]['dir'][rel_ok & ~k].mean())); torch.save(OUT, 'out/gg/dino/point2.pt'); print('POINT2 DONE', f'{time.time() - t0:.0f}s')
