"""POST HOC (chosen after seeing geocmp): does the right photo favour the right caption more than a wrong photo does?  win(margin(true photo) - margin(other photo)), mean over 3 derangements; exactly .5 if the photo is ignored,
whatever the word bias.  Same bootstrap as geocmp.  + spread of the role-free word bias (|prior margin|).  CPU."""
import torch, os, pickle
O = 'out/gg/board/'; ARM = {k: ['%s_e30d64_s%d' % (p, s) for s in range(3)] for k, p in (('A', 'gg'), ('B', 'rw'), ('G1', 'g1'), ('G2', 'g2'), ('G3', 'g3'))}; win = lambda d: (d > 0).float() + .5 * (d == 0).float()
P = {r: torch.load(f'{O}text2_{r}.pt', weights_only=False) for R in ARM.values() for r in R}
if os.path.exists(O + 'text2_clip.pt'): P['clip'] = torch.load(O + 'text2_clip.pt', weights_only=False); ARM['CLIP'] = ['clip']
def boot(x, cl, n=4000):
    u, inv = torch.unique(cl, return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); g = torch.Generator().manual_seed(0)
    b = torch.cat([(lambda r: s[r].sum(1) / c[r].sum(1))(torch.randint(len(u), (200, len(u)), generator=g)) for _ in range(n // 200)]); return '%.3f [%.3f, %.3f]' % (x.mean(), b.quantile(.025), b.quantile(.975))
lr = torch.tensor(pickle.load(open('data/aro/processed/test_rel.pkl', 'rb'))['true_caption'].str.contains('to the left of|to the right of').values); sl = slice(None)
for n, k, m in (('SVO swap', 'svo_swap_full', sl), ('SugarCrepe swap-object', 'sc_swap_object', sl), ('ARO-Rel left/right', 'aro_rel', lr), ('ARO-Rel other', 'aro_rel', ~lr), ('ARO-Att', 'aro_att', sl), ('SC swap-attribute', 'sc_swap_atribute', sl), ('SC replace-relation', 'sc_replace_relation', sl)):
    cl = P['gg_e30d64_s0'][k]['img'][m]; f = lambda r: win(P[r][k]['true'][None] - P[r][k]['other']).mean(0)[m]; t = {a: torch.stack([f(r) for r in R]).mean(0) for a, R in ARM.items()}
    print(f'{n:24s} n={len(cl):5d} ' + ' | '.join(f'{a} {boot(v, cl)}' for a, v in t.items())); print(' ' * 33 + f"G2-B {boot(t['G2'] - t['B'], cl)} | G1-A {boot(t['G1'] - t['A'], cl)}   mean |word margin| " + ' '.join('%s %.2f' % (a, torch.stack([P[r][k]['prior'][m].abs().mean() for r in R]).mean()) for a, R in ARM.items()))
