# Quantum-resource diagnostics of a trained SlotSVO checkpoint (slot_svo.py --resources CKPT|init).
# Score (readout localre): R(c,i) = tr(rho_A H_A) + tr(rho_B H_B) [+ tr(rho_V H_V)] + Re<t_c|g_i>, H and g linear in the image feature.
#  R1 terms:        accuracy with each readout term removed / alone; share of each term in the decision contrasts.
#  R2 Pauli:        Pauli-weight (qubit Fourier) profiles of caption states and image observables; accuracy when the local
#                   terms keep only Pauli strings of weight <= w (classical low-weight surrogate of the readout).
#  R3 ent/magic:    Renyi-2 entropies of the slots, I2(A:B), stabilizer Renyi entropy M2 of caption / noun / image states vs Haar.
#  R4 dephasing:    local terms with states and observables dephased in a basis (any dephased fragment is a classical model):
#                   accuracy lost = what coherence in that basis buys (necessary condition for contextuality to matter).
#  R5 POM:          parity-oblivious multiplexing on noun pairs (a v a, b v b, a v b, b v a): parity leakage delta and the
#                   optimal decoding success of "which noun is the subject / object" (noncontextual bound 3/4 at delta = 0).
#  R6 ANOVA:        Fourier (ANOVA) decomposition over the words (s, v, o) on a factorial grid: interaction orders of the
#                   image-driven score, the caption prior and the swap contrast. Also run for the classical TN control.
import json, math, time, itertools, torch, numpy as np, torch.nn.functional as F


def run(G):
    t0 = time.time(); a = G['args']; model = G['model']; dev = G['dev']; sets, swaps = G['sets'], G['swaps']; acc = G['acc']
    nouns, verbs, NN_, NV_ = G['nouns'], G['verbs'], G['NN_'], G['NV_']
    model.eval(); out = {'ckpt': a.resources, 'split_id': G['record']['id'], 'model': a.model}
    torch.set_grad_enabled(False)
    gen = torch.Generator().manual_seed(0)
    u = sets['val'].pi.drop_duplicates(); ref_idx = torch.tensor(u.sample(min(1024, len(u)), random_state=0).values)
    if a.model == 'tn':
        out['anova'] = anova(G, model, gen); out['seconds'] = time.time() - t0; return out
    D = G['DIM']; NQ = G['NQ']; VW = a.verbwire; DV = 2 ** VW
    CD = torch.complex128

    # ---------- states and observables
    def states(caps):
        R_ = model.rho(caps); rA, rB, t = R_[0].to(CD), R_[1].to(CD), R_[2].to(CD)
        rV = R_[3].to(CD) if VW else None
        return rA, rB, rV, F.normalize(t, dim=-1)
    def obs(idx):
        h = model.image(torch.as_tensor(idx)).to(CD); k = 2 * D * D
        H = h[:, :k].reshape(len(h), 2, D, D); HV = None
        if VW: HV = h[:, k:k + DV * DV].reshape(len(h), DV, DV); k += DV * DV
        g = h[:, k:] if a.readout == 'localre' else None
        return H[:, 0], H[:, 1], HV, g

    # ---------- Pauli bases
    P1 = torch.stack([torch.eye(2), torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0, -1j], [1j, 0]]), torch.tensor([[1, 0], [0, -1]])]).to(CD)
    def pbasis(n):
        B = torch.ones(1, 1, 1, dtype=CD); wt = torch.zeros(1, dtype=torch.long)
        for _ in range(n):
            B = torch.einsum('pij,qkl->pqikjl', B, P1).reshape(B.shape[0] * 4, B.shape[1] * 2, B.shape[2] * 2)
            wt = (wt[:, None] + torch.tensor([0, 1, 1, 1])[None]).reshape(-1)
        return B.to(dev), wt.to(dev)
    PB = {NQ: pbasis(NQ)}
    if VW: PB[VW] = pbasis(VW)
    pc = lambda M, n: torch.einsum('pij,bji->bp', PB[n][0], M).real   # tr(P M) for Hermitian M
    # sanity: tr(rho H) = (1/d) sum_P tr(rho P) tr(H P)
    caps0 = list(sets['test'].cap.iloc[:8]); rA, _, _, _ = states(caps0); HA, _, _, _ = obs(sets['test'].pi.values[:8])
    chk = (torch.einsum('cad,cda->c', rA, HA).real - (pc(rA, NQ) * pc(HA, NQ)).sum(-1) / D).abs().max().item()
    out['pauli_identity_check'] = chk; assert chk < 1e-6, chk

    # ---------- bases for dephasing (eigh on CPU: CUDA eigh is broken in this env)
    trc = list(sets['train'].cap.drop_duplicates().iloc[:2048])
    mA = sum(states(trc[k:k + 256])[0].sum(0) for k in range(0, len(trc), 256)); mB = sum(states(trc[k:k + 256])[1].sum(0) for k in range(0, len(trc), 256))
    HAr, HBr, HVr, gr = obs(ref_idx)
    eig = lambda M: torch.linalg.eigh(M.cpu())[1].to(dev)
    bases = {'computational': (torch.eye(D, dtype=CD, device=dev),) * 2,
             'mean_state': (eig(mA), eig(mB)),                     # eigenbasis of the average caption slot state
             'mean_obs': (eig(HAr.mean(0)), eig(HBr.mean(0)))}     # eigenbasis of the average image observable
    if VW:
        mV = sum(states(trc[k:k + 256])[2].sum(0) for k in range(0, len(trc), 256))
        bV = {'computational': torch.eye(DV, dtype=CD, device=dev), 'mean_state': eig(mV), 'mean_obs': eig(HVr.mean(0))}
    dd = lambda U, M: torch.einsum('ka,bkl,la->ba', U.conj(), M, U).real   # diagonal of U^† M U

    # ---------- components of a paired score: Pauli-weight-resolved local terms, dephased local terms, RE
    WA = PB[NQ][1]; WV = PB[VW][1] if VW else None
    def comps(caps, Hs):
        rA, rB, rV, t = states(caps); HA, HB, HV, g = Hs
        c = {}
        pa, pb = pc(rA, NQ) * pc(HA, NQ) / D, pc(rB, NQ) * pc(HB, NQ) / D
        for w_ in range(NQ + 1): c[f'A{w_}'] = pa[:, WA == w_].sum(-1); c[f'B{w_}'] = pb[:, WA == w_].sum(-1)
        if VW:
            pv = pc(rV, VW) * pc(HV, VW) / DV
            for w_ in range(VW + 1): c[f'V{w_}'] = pv[:, WV == w_].sum(-1)
        for bn, (UA, UB) in bases.items():
            c[f'dA_{bn}'] = (dd(UA, rA) * dd(UA, HA)).sum(-1); c[f'dB_{bn}'] = (dd(UB, rB) * dd(UB, HB)).sum(-1)
            if VW: c[f'dV_{bn}'] = (dd(bV[bn], rV) * dd(bV[bn], HV)).sum(-1)
        if g is not None: c['RE'] = (t.conj() * g).sum(-1).real
        return c
    def Hsel(Hs, idx): return tuple(None if x is None else x[idx] for x in Hs)
    Hmean = tuple(None if x is None else x.mean(0, keepdim=True) for x in (HAr, HBr, HVr, gr))
    def batched(caps, img=None, mean=False):
        res = {}
        for k in range(0, len(caps), 256):
            cc = caps[k:k + 256]
            Hs = tuple(None if x is None else x.expand(len(cc), *x.shape[1:]) for x in Hmean) if mean else obs(img[k:k + 256])
            for kk, v in comps(cc, Hs).items(): res.setdefault(kk, []).append(v)
        return {k: torch.cat(v) for k, v in res.items()}

    # decisions: (pos components, neg components, optional calibration components)
    dec = {}
    d = sets['test']; caps = list(d.cap)
    dec['std'] = (batched(caps, d.pi.values), batched(caps, d.ni.values), None, None)
    for name in ('swap95', 'swap_full'):
        d = swaps[name]; cp, cn = list(d.cap), list(d.swp)
        dec[name] = (batched(cp, d.pi.values), batched(cn, d.pi.values), batched(cp, mean=True), batched(cn, mean=True))
    kA = [f'A{w_}' for w_ in range(NQ + 1)]; kB = [f'B{w_}' for w_ in range(NQ + 1)]; kV = [f'V{w_}' for w_ in range(VW + 1)] if VW else []
    has_re = 'RE' in dec['std'][0]
    S = lambda c, keys: sum(c[k] for k in keys) if keys else torch.zeros_like(c['A0'])
    def variant(keys):
        r = {}
        for name, (p, n, mp, mn) in dec.items():
            sp, sn = S(p, keys), S(n, keys); r[name] = acc(sp, sn)
            if mp is not None: r[name + '_cal'] = acc(sp - S(mp, keys), sn - S(mn, keys))
        return r
    full = kA + kB + kV + (['RE'] if has_re else [])
    V_ = {'full': variant(full), 'local_only': variant(kA + kB + kV)}
    if has_re: V_['re_only'] = variant(['RE'])
    for nm, ks in (('A', kA), ('B', kB), ('V', kV)):
        if ks: V_[f'drop_{nm}'] = variant([k for k in full if k not in ks]); V_[f'only_{nm}'] = variant(ks)
    for w_ in range(NQ + 1):
        ks = [k for k in kA + kB + kV if int(k[1:]) <= w_]
        V_[f'pauli_le{w_}'] = variant(ks + (['RE'] if has_re else [])); V_[f'pauli_le{w_}_local_only'] = variant(ks)
    for bn in bases:
        ks = [f'dA_{bn}', f'dB_{bn}'] + ([f'dV_{bn}'] if VW else [])
        V_[f'dephase_{bn}'] = variant(ks + (['RE'] if has_re else [])); V_[f'dephase_{bn}_local_only'] = variant(ks)
    out['accuracy'] = V_
    # share of each term / Pauli weight in the decision contrast: cov(delta_k, delta) / var(delta) (sums to 1)
    shares = {}
    for name, (p, n, mp, mn) in dec.items():
        dl = {k: (p[k] - n[k]) - ((mp[k] - mn[k]) if mp is not None else 0) for k in full}
        tot = sum(dl.values()); v = tot.var().item(); shares[name + ('_cal' if mp is not None else '')] = {k: ((dl[k] - dl[k].mean()) * (tot - tot.mean())).mean().item() / v for k in full}
    out['contrast_share'] = shares

    # ---------- Pauli-weight profiles of states and observables (normalised to sum 1)
    def wprof(M, n, wt):
        c2 = pc(M, n) ** 2; return torch.stack([c2[:, wt == w_].sum(-1) for w_ in range(n + 1)], -1) / c2.sum(-1, keepdim=True)
    capsU = list(swaps['swap_full'].cap.drop_duplicates().iloc[:512]); rA, rB, rV, T_ = states(capsU)
    HA, HB, HV, g = obs(sets['test'].pi.drop_duplicates().values[:512])
    prof = {'state_A': wprof(rA, NQ, WA).mean(0).tolist(), 'state_B': wprof(rB, NQ, WA).mean(0).tolist(),
            'obs_A': wprof(HA, NQ, WA).mean(0).tolist(), 'obs_B': wprof(HB, NQ, WA).mean(0).tolist()}
    # Haar reference: reduced state of a Haar state on the full caption register
    N = T_.shape[1]; hz = F.normalize(torch.randn(256, N, dtype=CD, generator=gen).to(dev), dim=-1); hz3 = hz.reshape(256, D, -1)
    rAh = torch.einsum('cax,cdx->cad', hz3, hz3.conj()); prof['state_A_haar'] = wprof(rAh, NQ, WA).mean(0).tolist()
    # traceless part only (identity weight 0 dominates states): profile of rho - I/d
    prof['state_A_traceless'] = wprof(rA - torch.eye(D, device=dev) / D, NQ, WA)[:, 1:].mean(0).tolist()
    prof['state_A_haar_traceless'] = wprof(rAh - torch.eye(D, device=dev) / D, NQ, WA)[:, 1:].mean(0).tolist()
    if VW: prof['state_V'] = wprof(rV, VW, WV).mean(0).tolist(); prof['obs_V'] = wprof(HV, VW, WV).mean(0).tolist()
    out['pauli_profile'] = prof

    # ---------- entanglement and magic
    S2 = lambda r: -torch.log2(torch.einsum('cad,cda->c', r, r).real)
    ent = {'S2_A': S2(rA).mean().item(), 'S2_B': S2(rB).mean().item(), 'S2_A_haar': S2(rAh).mean().item(), 'max_bits': NQ}
    if VW: sv = S2(rV); ent['S2_V'] = sv.mean().item(); ent['I2_AB'] = (S2(rA) + S2(rB) - sv).mean().item()
    else: ent['I2_AB'] = (S2(rA) + S2(rB)).mean().item()   # pure state on A B: S2(AB) = 0
    nq_full = int(round(math.log2(N)))
    ent['M2_caption'] = float(np.mean([sre2(T_[j], nq_full) for j in range(min(64, len(T_)))]))
    ent['M2_haar'] = float(np.mean([sre2(hz[j], nq_full) for j in range(8)])); ent['M2_haar_formula'] = math.log2((N + 3) / 4)
    ent['n_qubits_caption'] = nq_full
    if g is not None: ent['M2_image_g'] = float(np.mean([sre2(F.normalize(g[j], dim=0), nq_full) for j in range(32)]))
    ns = model.nstate(model.gather([(k, 0, k) for k in range(min(len(nouns), 256))])[0]).to(CD)
    ent['M2_noun'] = float(np.mean([sre2(F.normalize(ns[j], dim=0), NQ) for j in range(len(ns))]))
    ent['M2_noun_haar'] = float(np.mean([sre2(F.normalize(torch.randn(D, dtype=CD, generator=gen).to(dev), dim=0), NQ) for _ in range(64)]))
    out['entanglement_magic'] = ent

    # ---------- POM (parity-oblivious multiplexing) on noun pairs
    out['pom'] = pom(G, model, states)
    # ---------- ANOVA over words
    out['anova'] = anova(G, model, gen)
    out['seconds'] = time.time() - t0
    return out


def fwht(x):                                                     # Walsh-Hadamard transform along the last dim (Sylvester order)
    B, N = x.shape; h = 1
    while h < N:
        x = x.reshape(B, N // (2 * h), 2, h); x = torch.stack([x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]], 2); h *= 2
    return x.reshape(B, N)

def sre2(psi, n, chunk=512):                                     # stabilizer Renyi entropy M2 = -log2( sum_P <P>^4 / 2^n ) of a unit pure state
    N = 2 ** n; idx = torch.arange(N, device=psi.device); tot = 0.0; psi = psi.to(torch.complex128)
    for a0 in range(0, N, chunk):
        av = idx[a0:a0 + chunk]
        v = psi.conj()[None, :] * psi[idx[None, :] ^ av[:, None]]
        tot += fwht(v).abs().pow(4).sum().item()
    return -math.log2(tot / N)


def pom(G, model, states, KN=12, KV=8):
    sets, nouns, verbs, NN_, NV_ = G['sets'], G['nouns'], G['verbs'], G['NN_'], G['NV_']
    tn = torch.argsort(NN_, descending=True)[:KN].tolist(); tv = torch.argsort(NV_, descending=True)[:KV].tolist()
    inv_n = {v: k for k, v in nouns.items()}; inv_v = {v: k for k, v in verbs.items()}
    rows = []
    def tn1(M): return torch.linalg.eigvalsh(M).abs().sum().item()
    for v in tv:
        for a_, b_ in itertools.combinations(tn, 2):
            caps = [(a_, v, a_), (b_, v, b_), (a_, v, b_), (b_, v, a_)]   # x = (subject bit, object bit): 00, 11, 01, 10
            t = states(caps)[3]
            Q, R = torch.linalg.qr(t.T.cpu())                             # coordinates in the 4-dim span
            c = R.T                                                       # [4 states, 4 coords]
            rho = torch.einsum('sa,sb->sab', c, c.conj())
            aa, bb, ab, ba = rho
            delta = 0.5 * tn1(0.5 * (aa + bb) - 0.5 * (ab + ba))          # parity leakage (trace distance of the parity mixtures)
            p_subj = 0.5 + 0.25 * tn1(0.5 * (aa + ab) - 0.5 * (bb + ba))  # Helstrom: subject = a vs b
            p_obj = 0.5 + 0.25 * tn1(0.5 * (aa + ba) - 0.5 * (bb + ab))   # object = a vs b
            rows.append({'v': inv_v[v], 'a': inv_n[a_], 'b': inv_n[b_], 'delta': delta, 'p_subj': p_subj, 'p_obj': p_obj, 'p': 0.5 * (p_subj + p_obj)})
    p = np.array([r['p'] for r in rows]); dl = np.array([r['delta'] for r in rows])
    return {'n': len(rows), 'p_mean': float(p.mean()), 'p_max': float(p.max()), 'delta_mean': float(dl.mean()), 'delta_min': float(dl.min()),
            'n_p_gt_3/4+delta': int((p > 0.75 + dl).sum()), 'n_delta_lt_.05': int((dl < 0.05).sum()),
            'best_by_margin': sorted(rows, key=lambda r: -(r['p'] - 0.75 - r['delta']))[:5], 'rows': rows}


def anova(G, model, gen, KN=20, KV=12, NI=400):
    sets, NN_, NV_ = G['sets'], G['NN_'], G['NV_']
    tn = torch.argsort(NN_, descending=True)[:KN].tolist(); tv = torch.argsort(NV_, descending=True)[:KV].tolist()
    caps = [(s, v, o) for s in tn for v in tv for o in tn]
    img = torch.tensor(sets['test'].pi.drop_duplicates().values[:NI])
    h = model.image(img)
    R = torch.cat([model.score(caps[k:k + 256], h).double() for k in range(0, len(caps), 256)]).reshape(KN, KV, KN, -1)   # [s, v, o, i]
    prior = R.mean(-1)                                              # caption prior m(c) (over these images)
    Rt = R - prior[..., None]                                       # image-driven part
    def parts(X):                                                   # orthogonal ANOVA parts over axes (0 s, 1 v, 2 o); X [..] with extra trailing dims
        m = X.mean((0, 1, 2), keepdim=True)
        ms, mv, mo = X.mean((1, 2), keepdim=True) - m, X.mean((0, 2), keepdim=True) - m, X.mean((0, 1), keepdim=True) - m
        msv = X.mean(2, keepdim=True) - m - ms - mv; mso = X.mean(1, keepdim=True) - m - ms - mo; mvo = X.mean(0, keepdim=True) - m - mv - mo
        msvo = X - m - ms - mv - mo - msv - mso - mvo
        return {'s': ms, 'v': mv, 'o': mo, 'sv': msv, 'so': mso, 'vo': mvo, 'svo': msvo}
    def shares(X):
        P = parts(X); tot = sum((p.expand_as(X) ** 2).sum((0, 1, 2)) for p in P.values())
        return {k: ((p.expand_as(X) ** 2).sum((0, 1, 2)) / tot).mean().item() for k, p in P.items()}
    out = {'grid': [KN, KV, KN], 'n_images': len(img), 'image_driven': shares(Rt), 'prior': shares(prior[..., None])}
    # swap contrast Delta(s,v,o) = R(s,v,o) - R(o,v,s): its parts by interaction order (swap preserves the order subspaces)
    for nm, X in (('swap_image_driven', Rt), ('swap_prior', prior[..., None])):
        P = parts(X); sw = lambda Y: Y.expand_as(X) - Y.expand_as(X).transpose(0, 2)
        o1 = sw(P['s']) + sw(P['o']); o2 = sw(P['sv']) + sw(P['vo']) + sw(P['so']); o3 = sw(P['svo'])
        e = [(Z ** 2).sum((0, 1, 2)) for Z in (o1, o2, o3)]; tot = sum(e)
        out[nm] = {'order1_role_main_effects': (e[0] / tot).mean().item(), 'order2': (e[1] / tot).mean().item(), 'order3': (e[2] / tot).mean().item(),
                   'order2_so_only': ((sw(P['so']) ** 2).sum((0, 1, 2)) / tot).mean().item()}
    return out
