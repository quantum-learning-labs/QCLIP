"""Learning curve of the frozen pointer (report 2026-12-28_encoder_pointer.md, follow-up 1): 1/4, 1/2, all photos, same number of steps."""
import sys, torch, encptr as E
D = E.ptr.data(); full = D['train']; ph = E.Photos(D, 0); steps = len(full) // E.K.BATCH * E.EP; H = {}
for n in (2375, 4750, 9500):
    D['train'] = full[:n]; E.EP = round(steps / (n // E.K.BATCH)); r = []
    for s in range(3): M, (h, e, w, c) = E.train('F', s, ph, D); t = E.K.rates(E.K.evaluate(E.K.model_score(M, ph), D['old']))['best']; r.append((h, *t)); print(f'CURVE {n} photos seed {s}: held-out {h:.3f} (epoch {e} of {E.EP}) test one {t[0]} both {t[1]}', flush=True)
    H[n] = torch.tensor(r); print(f'CURVE MEAN {n}: held-out {H[n][:, 0].mean():.3f} one {H[n][:, 1].mean():.3f} both {H[n][:, 2].mean():.3f}', flush=True)
print('CURVE DONE')
