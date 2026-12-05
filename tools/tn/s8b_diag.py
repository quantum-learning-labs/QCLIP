"""Step 8B-1 diagnosis: does the cavity model use the image? Image-embedding spread (mean cosine to the mean direction, effective
rank), cos(mean image, null image), and per-word log P(w | rest, I) for the paired image vs a random image vs the null image
on test captions.  PYTHONPATH=. python tools/tn/s8b_diag.py <ckpt.pt> [n_captions]"""
import sys, torch, numpy as np, pandas as pd, torch.nn.functional as F
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
ck = sys.argv[1]; NC = int(sys.argv[2]) if len(sys.argv) > 2 else 300
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV); tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
CheckpointManager.load_model(ck, im, tm, DEV); tm.to(DEV).eval(); im.to(DEV).eval(); st = getattr(im, 'struct', None)
te = de.compile_text('coco_psg'); tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
mapper = load_obj(config['dataset']['eval_mapper']); caps, imgs, io = [], [], []; gi = 0
for batch in de.get_loader(te, split='coco_psg'):
    ib, tb = mapper(batch); imgs.append(ib)
    for cs in tb:
        if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
        for c in cs: caps.append((c[0], c[1])); io.append(gi)
        gi += 1
X_ = torch.cat(imgs).to(DEV)
with torch.no_grad():
    V = torch.cat([F.normalize(im(X_[j:j + 128]), dim=-1).double() for j in range(0, len(X_), 128)]); m = V.mean(0); md = m / m.norm()
    cosm = (V @ md); s = torch.linalg.svdvals(V.cpu() - V.cpu().mean(0)); p = s ** 2 / (s ** 2).sum(); erank = float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))
    print(f'images {len(V)}: |mean of unit vectors| {float(m.norm()):.4f}; cos to mean dir: mean {float(cosm.mean()):.4f} min {float(cosm.min()):.4f}; '
          f'centred effective rank {erank:.1f}; cos(mean, null) {float(md @ F.normalize(st.v_null, dim=0).double()) if st is not None else float("nan"):.4f}; log_scale {float(st.log_scale) if st is not None else float("nan"):.3f}')
    # encoder cosine retrieval (independent of the readout): text->image R@10 with the pooled sentence vectors
    T = torch.cat([F.normalize(tm(caps[j:j + 96]), dim=-1).double() for j in range(0, len(caps), 96)])
    sim = T @ V.T; gold = sim[torch.arange(len(caps)), torch.tensor(io)]
    rank = (sim > gold[:, None]).sum(1); print(f'cosine t2i R@1 {float((rank < 1).double().mean()):.4f} R@10 {float((rank < 10).double().mean()):.4f} over {len(caps)} captions', flush=True)
    from tools.tn.s5e_gap_breakdown_lib import encode
    from modules.models.fusion.engine import MMEvaluator
    I2, C2, io2, _ = encode(MMEvaluator(im, tm, DEV), de.get_loader(te, split='coco_psg'), mapper)
    sim2 = F.normalize(C2, dim=-1) @ F.normalize(I2, dim=-1).T; g2 = sim2[torch.arange(len(io2)), torch.from_numpy(io2).to(DEV)]
    print(f'cosine(encode) t2i R@10 {float(((sim2 > g2[:, None]).sum(1) < 10).double().mean()):.4f}; io equal {bool((np.array(io) == io2).all()) if len(io) == len(io2) else "len differs"}; '
          f'|V - I2| {float((V - F.normalize(I2, dim=-1).double()).abs().max()):.2e}; |T - C2| {float((T - F.normalize(C2, dim=-1).double()).abs().max()):.2e}', flush=True)
    if st is None: sys.exit(0)
    rng = np.random.default_rng(0); sel = rng.choice(len(caps), NC, replace=False)
    import os
    if os.environ.get('CTXFREE') == '1':   # all word leaves neutral: log P(w | image, tree position) for paired / random / null image
        st._mask_bank(); SC = (1, 2, 4, 8, 16, 32); acc = {(k, sc): [] for k in 'prn' for sc in SC}
        for i in sel:
            e, s_ = caps[i]; el = st._eligible(e, s_)
            if not el: continue
            ep = {p for p, _, _ in el}; rest = [p for p, d in enumerate(s_) if d['name'][:2] == 'w:' and p not in ep]
            a = st._masked(s_, [p for p, _, _ in el] + rest, list(range(len(el) + len(rest))))
            with torch.enable_grad():
                Z = tm.extra['word_base'].detach().expand(len(el) + len(rest), st.D).clone().requires_grad_(True)
                tm.data_fn = lambda kind, rows: Z.index_select(0, rows); tm.detach_norms = True
                sl = tm([(e, a)])[0]; tm.detach_norms = False; st._forget([a])
                r = int(rng.integers(len(V)))
                for v, key in ((V[io[i]], 'p'), (V[r], 'r'), (F.normalize(st.v_null, dim=0).double(), 'n')):
                    cav, = torch.autograd.grad((sl.double() * v).sum(), Z, retain_graph=True); cav = F.normalize(cav.double(), dim=1)
                    for k, (p, c, t) in enumerate(el):
                        U = st._word_vecs(st.vocab[c]).double(); bb = st.b[st._off[c]:st._off[c] + len(U)].double()
                        for sc in SC:
                            lg = sc * U @ cav[k] + bb; acc[(key, sc)].append(float(lg[t] - torch.logsumexp(lg, 0)))
        for sc in SC:
            a_ = {k: np.array(acc[(k, sc)]) for k in 'prn'}
            print(f'ctxfree scale={sc} words {len(a_["p"])}: log P paired {a_["p"].mean():.4f} random {a_["r"].mean():.4f} null {a_["n"].mean():.4f}; '
                  f'paired-null {a_["p"].mean() - a_["n"].mean():+.4f}; paired>random {np.mean(a_["p"] > a_["r"]):.3f}', flush=True)
    lp_p, lp_r, lp_n, nw = [], [], [], 0
    for i in sel:
        e, s_ = caps[i]; el = st._eligible(e, s_)
        if not el: continue
        J, b0, n1, sd, n2, _ = st.linear_maps([(e, s_, p) for p, _, _ in el])
        r = int(rng.integers(len(V)))
        for k, (p, c, t) in enumerate(el):
            U = st._word_vecs(st.vocab[c]); S = st._s_lin(U, J[k], b0[k], n1[k], sd[k], n2[k]); bb = st.b[st._off[c]:st._off[c] + len(U)].double()
            for v, acc in ((V[io[i]], lp_p), (V[r], lp_r), (F.normalize(st.v_null, dim=0).double(), lp_n)):
                lg = st.log_scale.exp().double() * S @ v + bb; acc.append(float(lg[t] - torch.logsumexp(lg, 0)))
            nw += 1
    lp_p, lp_r, lp_n = map(np.array, (lp_p, lp_r, lp_n))
    # scale / centring sweep (no training): mean log P(w | rest, I) with logits s * <u, c(v)> + b, for the paired image, a random
    # image and the null image; centred: v - mean(V) (null = mean image -> the prior)
    Vc = V - V.mean(0); rows = []
    import os
    for cen in ((False, True) if os.environ.get('SWEEP', '1') == '1' else ()):
        for sc in (0.25, 0.5, 1, 2, 4, 10):
            acc = {'p': [], 'r': [], 'n': []}
            for i in sel[:150]:
                e, s_ = caps[i]; el = st._eligible(e, s_)
                if not el: continue
                J, b0, n1, sd, n2, _ = st.linear_maps([(e, s_, p) for p, _, _ in el]); r = int(rng.integers(len(V)))
                for k, (p, c, t) in enumerate(el):
                    U = st._word_vecs(st.vocab[c]); S = st._s_lin(U, J[k], b0[k], n1[k], sd[k], n2[k]); bb = st.b[st._off[c]:st._off[c] + len(U)].double()
                    S0 = S @ V.mean(0) if cen else 0.0
                    vs = ((Vc if cen else V)[io[i]], (Vc if cen else V)[r], None)
                    for v, key in zip(vs, 'prn'):
                        lg = bb + (sc * (S @ v) if v is not None else (0.0 if cen else sc * (S @ F.normalize(st.v_null, dim=0).double())))
                        acc[key].append(float(lg[t] - torch.logsumexp(lg, 0)))
            a = {k: np.array(v) for k, v in acc.items()}
            print(f'sweep centred={cen} scale={sc}: log P paired {a["p"].mean():.4f} random {a["r"].mean():.4f} null {a["n"].mean():.4f}; '
                  f'paired-null {a["p"].mean() - a["n"].mean():+.4f}; paired>random {np.mean(a["p"] > a["r"]):.3f}', flush=True)
    print(f'words {nw}: mean log P paired {lp_p.mean():.4f} random {lp_r.mean():.4f} null {lp_n.mean():.4f}; '
          f'paired > random for {np.mean(lp_p > lp_r):.3f} of words; mean |paired - random| {np.abs(lp_p - lp_r).mean():.2e}')
