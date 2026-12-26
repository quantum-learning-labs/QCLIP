"""Exact check of theorems 1 and 2 on small random worlds: photos i, words w, arrangements g with p(i, w, g) random; gallery of N photos (or captions); best possible recall@k with and without g, by enumeration of sampled galleries."""
import torch
torch.manual_seed(0); D = torch.double
def world(I, W, A, sharp):
    pi = torch.distributions.Dirichlet(torch.ones(I, dtype=D)).sample(); pw = torch.distributions.Dirichlet(torch.full((I, W), .3, dtype=D)).sample(); pg = torch.distributions.Dirichlet(torch.full((I, W, A), sharp, dtype=D)).sample(); return pi, pw, pg
def recall(pi, pw, pg, N, k, n, side):
    I, W, A = pg.shape; joint = pi[:, None, None] * pw[:, :, None] * pg; pwm = (pi[:, None] * pw).sum(0); pwg = joint.sum(0); f = torch.multinomial(joint.flatten(), n, True); i, w, g = f // (W * A), f // A % W, f % A
    if side == 'photo for caption':                                                  # right photo in column 0, the scorers see only a permutation-invariant score, ties split evenly
        G = torch.cat([i[:, None], torch.multinomial(pi, n * (N - 1), True).view(n, N - 1)], 1); full = pw[G, w[:, None]] * pg[G, w[:, None], g[:, None]]; bag = pw[G, w[:, None]]
    else:
        h = torch.multinomial(pwg.flatten(), n * (N - 1), True).view(n, N - 1); w2, g2 = torch.cat([w[:, None], h // A], 1), torch.cat([g[:, None], h % A], 1); r = pw[i[:, None], w2] / pwm[w2]; bag = r; full = r * pg[i[:, None], w2, g2] / (pwg[w2, g2] / pwm[w2])
    def rk(s): own = s[:, :1]; more = (s > own * (1 + 1e-12)).sum(1); tie = ((s - own).abs() <= own * 1e-12).sum(1) - 1; return ((k - more).clamp(min=0) / (tie + 1)).clamp(max=1).double().mean().item()
    pgw = pwg / pwm[:, None]; return rk(full), rk(bag), (pwm * (1 - (pgw ** 2).sum(1))).sum().item(), (pwm * (1 - pgw.max(1).values)).sum().item(), (joint.sum(2) * (.5 * (pg - pgw[None]).abs().sum(2))).sum().item()
worst = {}; tight = 0
for t in range(160):
    sharp = [.02, .1, .5, 2.][t % 4]; I, W, A = int(torch.randint(3, 30, (1,))), int(torch.randint(1, 5, (1,))), int(torch.randint(2, 5, (1,))); N, k = int(torch.randint(2, 40, (1,))), 1 + t % 3; x = world(I, W, A, sharp)
    for side in ('photo for caption', 'caption for photo'):
        f, b, gini, eps, tv = recall(*x, N, k, 40000, side); gain = f - b; worst[side, 'gain - TV'] = max(worst.get((side, 'gain - TV'), -9), gain - tv); worst[side, 'TV - Gini'] = max(worst.get((side, 'TV - Gini'), -9), tv - gini); worst[side, 'gain'] = max(worst.get((side, 'gain'), -9), gain); worst[side, 'gain (min)'] = min(worst.get((side, 'gain (min)'), 9), gain)
        if side == 'photo for caption': worst[side, 'gain - P(not default)'] = max(worst.get((side, 'gain - P(not default)'), -9), gain - eps)
        tight = max(tight, gain / max(tv, 1e-9) if tv > .05 else 0)
print('largest value over 160 random worlds (a bound holds if its line is <= 0, sampling error about .003):'); [print('  ', *k, '%+.4f' % v) for k, v in worst.items()]; print('largest gain / bound: %.2f' % tight)
