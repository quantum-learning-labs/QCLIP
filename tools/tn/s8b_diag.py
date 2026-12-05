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
CheckpointManager.load_model(ck, im, tm, DEV); tm.to(DEV).eval(); im.to(DEV).eval(); st = im.struct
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
    V = F.normalize(im(X_), dim=-1).double(); m = V.mean(0); md = m / m.norm()
    cosm = (V @ md); s = torch.linalg.svdvals(V.cpu() - V.cpu().mean(0)); p = s ** 2 / (s ** 2).sum(); erank = float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))
    print(f'images {len(V)}: |mean of unit vectors| {float(m.norm()):.4f}; cos to mean dir: mean {float(cosm.mean()):.4f} min {float(cosm.min()):.4f}; '
          f'centred effective rank {erank:.1f}; cos(mean, null) {float(md @ F.normalize(st.v_null, dim=0).double()):.4f}; log_scale {float(st.log_scale):.3f}')
    rng = np.random.default_rng(0); sel = rng.choice(len(caps), NC, replace=False)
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
    print(f'words {nw}: mean log P paired {lp_p.mean():.4f} random {lp_r.mean():.4f} null {lp_n.mean():.4f}; '
          f'paired > random for {np.mean(lp_p > lp_r):.3f} of words; mean |paired - random| {np.abs(lp_p - lp_r).mean():.2e}')
