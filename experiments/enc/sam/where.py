"""Where does the weight that is 'elsewhere' in crowd.py go?  where.py <dir with the model folders>   (theory report, section 7)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f'{HERE}/crowd.py').read(); cut_ = s.index("for c in ('comb_Um'"); exec(s[:cut_], globals())
NM = ['right', 'piece', 'surround', 'OTHER', 'OTHER piece', 'OTHER surround', 'partial', 'no overlap']
def kinds(bb, t, o):                        # exclusive classes of each region against the right subject t and the other same-noun object o
    k = torch.full((len(bb),), 7, device=dev); W = [inter(bb, q[None])[:, 0] for q in (t, o)]
    k[(torch.maximum(W[0], W[1]) / area(bb)) >= .3] = 6
    for a, q in ((1, o), (0, t)): w = W[a]; k[w / area(q[None]) >= .7] = 3 * a + 2; k[w / area(bb) >= .7] = 3 * a + 1
    io = torch.stack([w / (area(bb) + area(q[None]) - w) for w, q in zip(W, (t, o))]); best = io.argmax(0); k[(io.max(0)[0] >= .5)] = (3 * best)[io.max(0)[0] >= .5]; return k
@torch.no_grad()
def where(M, R):
    out = []
    for j in torch.arange(n, device=dev).split(16):
        x, b, v = (z[j] for z in R); nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); P = [M(x, b, v, nn_[:, f], pr[:, f]).double() for f in range(4)]
        for q, i in enumerate(j.tolist()):
            for f in range(4):
                t, o = WHO[i][f // 2].to(dev), WHO[i][1 - f // 2].to(dev); ob = I['box'][i][-4 + f].to(dev); p = P[f][q].flatten().softmax(0).view(v.shape[1], -1); k = kinds(b[q], t, o); m = p.sum(1); w = inter(b[q], ob[None])[:, 0]; oo = (w / (area(b[q]) + area(ob[None]) - w)) >= .5
                have = ((k == 0) & v[q]).any() & ((k == 3) & v[q]).any() & (oo & v[q]).any(); out.append(torch.stack([*(m[k == c].sum() for c in range(8)), have.double(), *(((k == c) & v[q]).sum().double() for c in range(8))]))
    return torch.stack(out).cpu().view(n, 4, -1)
O2 = {}; print('classes', NM)
for c in ('comb_Um', 'comb_Us', 'joint'):
    MD = [model(c, 'J', s) for s in range(3)]; lab = torch.stack([run(M, (XL, BL, VL))[0] for M in MD]).mean(0)
    for nm, R in (('labelled', (XL, BL, VL)), ('overlap 100', add('overlap', 100)), ('all', (XA, BA, VA))):
        W = torch.stack([where(M, R) for M in MD]).mean(0); h = W[..., 8] > 0; m = W[h].mean(0); full = h.all(1); r = torch.stack([run(M, R)[0] for M in MD]).mean(0); assert abs(W[..., :8].sum(-1) - 1).max() < 1e-3
        print(f'{c} {nm:11s} facts with all three boxes {h.double().mean():.2f} | ' + ' '.join(f'{a} {b:.2f}' for a, b in zip(NM, m[:8])) + ' | regions ' + ' '.join(f'{b:.1f}' for b in m[9:]) + f' | acc {r.mean():.3f}, photos with all boxes ({int(full.sum())}) {r[full].mean():.3f} vs labelled {lab[full].mean():.3f}', flush=True); O2[c, nm] = dict(W=W, acc=r, lab=lab)
torch.save(O2, 'where_out.pt'); print('WHERE DONE')
