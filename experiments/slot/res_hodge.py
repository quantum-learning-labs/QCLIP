# Hodge decomposition of the swap flow of a trained SlotSVO / TNSVO checkpoint (slot_svo.py --resources CKPT with RES_MODULE=res_hodge).
# For each verb v and image i, K(s, o) = R(s,v,o; i) - R(o,v,s; i) over ALL vocabulary nouns is an antisymmetric pairwise flow.
#   gradient: phi(s) - phi(o), phi(s) = mean_o K(s, o)   (transitive "agentivity potential"; = ANOVA order-1 role part)
#   curl:     K - gradient                               (cyclic / non-transitive part; = antisymmetric s x o (+ s v o) interaction)
# On the complete graph the harmonic part is zero, so K = gradient + curl exactly (HodgeRank, Jiang-Lim-Yao-Ye 2011).
# Reported per readout part (total; local = trace terms; re = amplitude term), raw and calibrated:
#   swap accuracy of the full flow, of the gradient alone, of the curl alone; curl energy share on the grid and on the test pairs.
import time, torch, numpy as np


def run(G):
    t0 = time.time(); a = G['args']; model = G['model']; sets, swaps, acc = G['sets'], G['swaps'], G['acc']
    nN = len(G['nouns']); model.eval(); torch.set_grad_enabled(False)
    u = sets['val'].pi.drop_duplicates(); href = model.image(torch.tensor(u.sample(min(1024, len(u)), random_state=0).values))
    lre = a.model != 'tn' and a.readout == 'localre'
    k_re = (2 * G['DIM'] ** 2 + ((2 ** a.verbwire) ** 2 if a.verbwire else 0)) if lre else None
    def parts(caps, h):
        out = {}
        for k in range(0, len(caps), 512):
            cc = caps[k:k + 512]; tot = model.score(cc, h).double(); out.setdefault('total', []).append(tot)
            if lre:
                t = model.rho(cc)[2]; re = torch.einsum('cx,ix->ci', t.conj(), h[:, k_re:]).real.double()
                out.setdefault('re', []).append(re); out.setdefault('local', []).append(tot - re)
        return {p: torch.cat(v) for p, v in out.items()}
    res = {'ckpt': a.resources, 'split_id': G['record']['id'], 'model': a.model, 'n_nouns': nN}
    for name in ('swap95', 'swap_full'):
        d = swaps[name]; acc_rows = {}
        for v, dv in d.groupby(d.cap.map(lambda c: c[1])):
            caps = [(s, v, o) for s in range(nN) for o in range(nN)]
            iu = np.unique(dv.pi.values); col = {x: j for j, x in enumerate(iu)}
            S = parts(caps, model.image(torch.tensor(iu))); Pm = {p: x.mean(1) for p, x in parts(caps, href).items()}
            si = torch.tensor([c[0] for c in dv.cap]); oi = torch.tensor([c[2] for c in dv.cap]); ji = torch.tensor([col[x] for x in dv.pi.values])
            for p in S:
                X = S[p].reshape(nN, nN, -1); Pr = Pm[p].reshape(nN, nN, 1)
                for cal in (False, True):
                    Y = X - Pr if cal else X
                    K = Y - Y.transpose(0, 1); phi = K.mean(1); Gd = phi[:, None, :] - phi[None, :, :]; C = K - Gd
                    key = p + ('_cal' if cal else '')
                    r = acc_rows.setdefault(key, {'full': [], 'grad': [], 'curl': [], 'grid_curl_share': [], 'pair_curl_share_num': [], 'pair_den': []})
                    r['full'].append(K[si, oi, ji].cpu()); r['grad'].append(Gd[si, oi, ji].cpu()); r['curl'].append(C[si, oi, ji].cpu())
                    r['grid_curl_share'].append(((C ** 2).sum((0, 1)) / (K ** 2).sum((0, 1)).clamp_min(1e-30)).cpu())
                    r['pair_curl_share_num'].append((C[si, oi, ji] ** 2).cpu()); r['pair_den'].append((K[si, oi, ji] ** 2).cpu())
        out = {}
        for key, r in acc_rows.items():
            f, g_, c_ = torch.cat(r['full']), torch.cat(r['grad']), torch.cat(r['curl']); z = torch.zeros_like(f)
            out[key] = {'acc_full': acc(f, z), 'acc_grad': acc(g_, z), 'acc_curl': acc(c_, z),
                        'grid_curl_share': torch.cat(r['grid_curl_share']).mean().item(),
                        'pair_curl_share': (torch.cat(r['pair_curl_share_num']).sum() / torch.cat(r['pair_den']).sum()).item(),
                        'flip_frac': (torch.sign(f) != torch.sign(g_)).float().mean().item(), 'n': len(f)}
        res[name] = out
    res['seconds'] = time.time() - t0
    return res
