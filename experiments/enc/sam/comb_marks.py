"""Choice and marks of the combined model (reports/2026-12-29_combined.md).  comb_marks.py choose | fresh <U|Um>"""
import sys, torch
S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'
def ci(x): J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
f = lambda m: '%+.3f [%+.3f, %+.3f]' % m
if sys.argv[1] == 'choose':
    Z = {c: torch.load(f'{S}comb_{c}/group_sam_true.pt')[0] for c in ('V', 'Vm', 'U', 'Um')}
    for c, z in Z.items(): print(f'OLD ITEMS {c:2s}', ' | '.join(f"{k}: C {z[k, 'C'][0].mean():.3f} J {z[k, 'J'][0].mean():.3f} J - C {f(ci(z[k, 'J'][0] - z[k, 'C'][0]))}" for k in ('sam', 'true')))
    print('CHOSEN', max(('U', 'Um'), key=lambda c: Z[c]['sam', 'J'][0].mean().item()))
else:
    c = sys.argv[2]; Z = {k: torch.load(f'{S}{d}/group_fresh2.pt')[0] for k, d in ((c, f'comb_{c}'), ('captions only', 'weak_D2'), ('VG only', 'comb_' + c.replace('U', 'V')), ('VG only, 9,500 photos', 'weak1'), ('boxes given', 'joint'))}
    for w, z in Z.items(): print(f'FRESH {w:22s}', ' | '.join(f"{k}: C {z[k, 'C'][0].mean():.3f} J {z[k, 'J'][0].mean():.3f} J - C {f(ci(z[k, 'J'][0] - z[k, 'C'][0]))}" for k in ('sam', 'mix', 'true')))
    a = ci(Z[c]['sam', 'J'][0] - Z[c]['sam', 'C'][0]); print('MARK 1, J - C, automatic regions, needs +.05 and lower > 0:', f(a), 'PASS' if a[0] >= .05 and a[1] > 0 else 'MISS')
    b = ci(Z[c]['sam', 'J'][0] - Z['captions only']['sam', 'J'][0]); print('MARK 2, J minus captions-only J, automatic regions, needs lower > 0:', f(b), 'PASS' if b[1] > 0 else 'MISS')
