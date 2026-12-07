"""Step 8C-0: zero-shot generative (cavity) readout on the choice benchmarks (SugarCrepe++, ARO/SVO text and image choice, Winoground).
For each caption word slot i the cavity is G_i^T v (G_i = d s_lin / d z_i under detached normalisations; exact):
  ctx  = in-context: only slot i masked, the rest of the caption is read (pseudo-likelihood, as CavityReadout.pmi_matrix)
  free = context-free: every word slot masked, the word is predicted from image + tree position (8B-2 top-down)
log P(w | I) = log_softmax_{same-class vocab}(exp(log_scale) <u_w, cav> + b_w)[w]; cavity raw or unit-normalised (free: unit only).
Scores per (caption, image): ll = sum_w log P(w|I); pmi_null = ll - sum log P(w|v_null); pmi_mean = ll - sum log P(w|mean image of
the split) (empirical prior); blind = sum log P(w|mean image) (no image: language-prior baseline); cos = the model's own pooled score
(MMEvaluator._score, reproduces benchmark.py); combo_* = z(cos) + z(pmi_*) over the split's scored pairs (fixed rule, no tuning).
Works on any decoupled + centred levelwise TN checkpoint; a checkpoint without a readout gets an untrained CavityReadout via --set.
  PYTHONPATH=. python tools/tn/s8c_gen_bench.py <ckpt.pt> <out.json> [--tests cfg.yaml] [--only a,b] [--limit N] [--set k=v ...]"""
import json, argparse, time, yaml, torch, numpy as np, pandas as pd, torch.nn.functional as F
from collections import defaultdict
from pathlib import Path
from modules.utils.factory import build_experiment
from modules.utils.general import setup_exp, CheckpointManager
from modules.models.fusion.engine import MMEvaluator
from modules.data_pipeline.engine import DataEngine

ap = argparse.ArgumentParser()
ap.add_argument('ckpt'); ap.add_argument('out')
ap.add_argument('--tests', default=None, help='YAML whose dataset.test block replaces the checkpoint config one')
ap.add_argument('--only', default=None); ap.add_argument('--limit', type=int, default=None, help='batches per split (smoke)')
ap.add_argument('--set', action='append', default=[])
ap.add_argument('--max_items', type=int, default=None, help='random subset (seed 0) of each split')
a = ap.parse_args()
if Path(a.out).exists(): raise FileExistsError(a.out)
config, DEV, SEED = setup_exp(str(Path(a.ckpt).parent / 'config.yaml'), overrides=a.set)
if a.tests: config['dataset']['test'] = yaml.safe_load(open(a.tests))['dataset']['test']
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV); tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
ck = CheckpointManager.load_model(a.ckpt, im, tm, DEV); tm.to(DEV).eval(); im.to(DEV).eval(); st = im.struct
if not st.vocab: st.build_vocab(tr)
st._mask_bank(); sc = float(st.log_scale.detach().exp()); OUT = None
ev = MMEvaluator(im, tm, DEV)
ev._score = lambda x, y: torch.sum(x.conj() * y, dim=1).real   # pooled score as benchmark.py without the readout gate (MMEvaluator._readout zeroes it for prediction-only readouts)
print(f'ckpt {a.ckpt} epoch {ck.get("epoch")} | log_scale {st.log_scale.item():.3f} | |b| {st.b.detach().abs().max().item():.3g} | vocab classes {len(st.vocab)}', flush=True)
Ucache = {}
def word_U(c):
    if c not in Ucache:
        with torch.no_grad(): Ucache[c] = st._word_vecs(st.vocab[c]).detach().double()
    return Ucache[c], st.b[st._off[c]:st._off[c] + len(st.vocab[c])].detach().double()

def jac(batch, q, och=32):
    # G [OUT, q, D]: d s_lin[:, o] / d Z (rows = masked slots), all output dims by batched vector-Jacobian products
    Z = tm.extra['word_base'].detach().expand(q, st.D).clone().requires_grad_(True)
    tm.data_fn = lambda kind, rows: Z.index_select(0, rows); tm.detach_norms = True
    try:
        with torch.enable_grad():
            sl = tm(batch)
            O = sl.shape[1]; eye = torch.eye(O, device=DEV, dtype=sl.dtype).unsqueeze(1).expand(O, sl.shape[0], O); Gs = []
            for d0 in range(0, O, och):
                g_, = torch.autograd.grad(sl, Z, grad_outputs=eye[d0:d0 + och], is_grads_batched=True, retain_graph=d0 + och < O); Gs.append(g_.detach().double())
    finally:
        tm.detach_norms = False; st._forget([x for _, x in batch])
    return torch.cat(Gs)

MODES = [('ctx', 'raw'), ('ctx', 'unit'), ('free', 'unit')]
def gen_scores(caps, Vs, vmean, CH={'ctx': 2, 'free': 16}):
    """caps: [(einsum, symbols)], Vs: [m_i, OUT] unit image vectors per caption -> {key: [tensor m_i]} for every mode/score."""
    vn = F.normalize(st.v_null.detach(), dim=0).double(); out = defaultdict(lambda: [None] * len(caps)); nw = [0] * len(caps)
    for mode in ('ctx', 'free'):
        for j0 in range(0, len(caps), CH[mode]):
            idx = list(range(j0, min(j0 + CH[mode], len(caps))))
            batch, words, q = [], [], 0      # words: (caption index, Z row, class, target)
            for ci in idx:
                e, s_ = caps[ci]; el = st._eligible(e, s_)
                if mode == 'ctx':
                    for p, c, t in el:
                        batch.append((e, st._masked(s_, [p], [q]))); words.append((ci, q, c, t)); q += 1
                elif el:
                    ep = {p for p, _, _ in el}; rest = [p for p, d in enumerate(s_) if d['name'][:2] == 'w:' and p not in ep]
                    rows = list(range(q, q + len(el) + len(rest))); q += len(rows)
                    batch.append((e, st._masked(s_, [p for p, _, _ in el] + rest, rows))); words += [(ci, rows[k], c, t) for k, (p, c, t) in enumerate(el)]
            acc = {}
            for ci in idx:
                m = len(Vs[ci])
                for nm in ('raw', 'unit'):
                    acc[(ci, nm)] = [torch.zeros(m, dtype=torch.float64, device=DEV), torch.zeros((), dtype=torch.float64, device=DEV), torch.zeros((), dtype=torch.float64, device=DEV)]
            if q:
                G = jac(batch, q, 16 if mode == 'ctx' else 32)
                with torch.no_grad():
                    for ci, r, c, t in words:
                        Gr = G[:, r, :]; U, bb = word_U(c)
                        C = torch.cat([Vs[ci].double(), vn.view(1, -1), vmean.view(1, -1)]) @ Gr          # [m+2, D]
                        for nm in (('raw', 'unit') if mode == 'ctx' else ('unit',)):
                            Cx = F.normalize(C, dim=1) if nm == 'unit' else C
                            lg = sc * Cx @ U.T + bb; lp = lg[:, t] - torch.logsumexp(lg, 1)
                            A = acc[(ci, nm)]; A[0] += lp[:-2]; A[1] += lp[-2]; A[2] += lp[-1]
                        if mode == 'ctx': nw[ci] += 1
            for ci in idx:
                for nm in (('raw', 'unit') if mode == 'ctx' else ('unit',)):
                    ll, ln, lm = acc[(ci, nm)]; k = f'{mode}_{nm}'
                    out[f'{k}_ll'][ci] = ll; out[f'{k}_pmi_null'][ci] = ll - ln; out[f'{k}_pmi_mean'][ci] = ll - lm
                    out[f'{k}_blind'][ci] = lm.expand_as(ll)
    return out, nw

def cap_list(x):
    return [(c[0], c[1]) for c in x]

def img_vec(x):
    return F.normalize(im(x.to(DEV)).flatten(1), dim=-1).double()

TASKS = ('evaluate_sugarcrepe_pp', 'evaluate_text_choice', 'evaluate_image_choice', 'evaluate_winoground')
tests = config['dataset']['test']
if a.only: tests = {k: v for k, v in tests.items() if k in a.only.split(',')}
res = {'ckpt': a.ckpt, 'epoch': ck.get('epoch'), 'set': a.set, 'tests_cfg': a.tests, 'log_scale': st.log_scale.item(), 'splits': {}}
for name, info in tests.items():
    task = info['task']
    if task not in TASKS: print(f'skip {name} ({task})'); continue
    t0 = time.time(); df = de.compile_text(name)
    tm.extend_symbols([v for c in df.columns if c.endswith('_symbols') for v in df[c].tolist() if not isinstance(v, float)], seed=SEED)
    de.precompute_paths(tm, df); loader = de.get_loader(df, split=name)
    # pass 1: images and captions of every item; pair list (caption, image) with its role
    items = []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if a.limit is not None and bi >= a.limit: break
            if task == 'evaluate_sugarcrepe_pp':
                I = img_vec(batch['image']); C = {k: cap_list(batch[k]) for k in ('pos_caption1', 'pos_caption2', 'neg_caption')}
                cs = {k: ev._score(ev._encode_img(batch['image']), ev._encode_txt(batch[k])) for k in C}
                for i in range(len(I)): items.append({'imgs': [I[i]], 'caps': {k: C[k][i] for k in C}, 'cos': {k: (cs[k][i], ) for k in C}})
            elif task == 'evaluate_text_choice':
                I = img_vec(batch['image']); C = {k: cap_list(batch[k]) for k in ('pos_caption', 'neg_caption')}
                cs = {k: ev._score(ev._encode_img(batch['image']), ev._encode_txt(batch[k])) for k in C}
                for i in range(len(I)): items.append({'imgs': [I[i]], 'caps': {k: C[k][i] for k in C}, 'cos': {k: (cs[k][i], ) for k in C}})
            elif task == 'evaluate_image_choice':
                Ip, In = img_vec(batch['pos_image']), img_vec(batch['neg_image']); C = cap_list(batch['caption']); t_ = ev._encode_txt(batch['caption'])
                sp, sn = ev._score(t_, ev._encode_img(batch['pos_image'])), ev._score(t_, ev._encode_img(batch['neg_image']))
                for i in range(len(C)): items.append({'imgs': [Ip[i], In[i]], 'caps': {'caption': C[i]}, 'cos': {'caption': (sp[i], sn[i])}})
            else:
                I0, I1 = img_vec(batch['image_0']), img_vec(batch['image_1']); C = {k: cap_list(batch[k]) for k in ('caption_0', 'caption_1')}
                e0, e1 = ev._encode_img(batch['image_0']), ev._encode_img(batch['image_1'])
                cs = {k: (ev._score(e0, ev._encode_txt(batch[k])), ev._score(e1, ev._encode_txt(batch[k]))) for k in C}
                for i in range(len(I0)): items.append({'imgs': [I0[i], I1[i]], 'caps': {k: C[k][i] for k in C}, 'cos': {k: (cs[k][0][i], cs[k][1][i]) for k in C}})
    n_total = len(items)
    if a.max_items and len(items) > a.max_items:
        import random; items = [items[i] for i in sorted(random.Random(0).sample(range(len(items)), a.max_items))]
    allimg = torch.stack([v for it in items for v in it['imgs']]); vmean = F.normalize(allimg.mean(0), dim=0)
    # pass 2: generative scores; every caption against the item's images (image choice / winoground: both images)
    flat = [(n, k) for n, it in enumerate(items) for k in it['caps']]
    caps = [items[n]['caps'][k] for n, k in flat]; Vs = [torch.stack(items[n]['imgs']) for n, k in flat]
    G, nw = gen_scores(caps, Vs, vmean)
    keys = ['cos'] + sorted(G)
    S = {key: {} for key in keys}       # S[key][(n, cap)] = tensor over the item's images
    for f, (n, k) in enumerate(flat):
        S['cos'][(n, k)] = torch.tensor([float(x) for x in items[n]['cos'][k]], dtype=torch.float64)
        for key in G: S[key][(n, k)] = G[key][f].cpu()
    for key in [k for k in keys if '_pmi_' in k]:          # combo: z-scored over the split's scored pairs
        zc = torch.cat(list(S['cos'].values())); zp = torch.cat(list(S[key].values()))
        S['combo_' + key] = {nk: (S['cos'][nk] - zc.mean()) / zc.std() + (S[key][nk] - zp.mean()) / zp.std() for nk in S['cos']}
    r = {'n': len(items), 'n_total': n_total, 'words_per_caption': float(np.mean(nw)), 'no_word_frac': float(np.mean(np.array(nw) == 0)), 'eval_s': None}
    for key, sk in S.items():
        if task in ('evaluate_sugarcrepe_pp',):
            p1 = np.mean([float(sk[(n, 'pos_caption1')][0] > sk[(n, 'neg_caption')][0]) for n in range(len(items))])
            p2 = np.mean([float(sk[(n, 'pos_caption2')][0] > sk[(n, 'neg_caption')][0]) for n in range(len(items))])
            ac = np.mean([float(sk[(n, 'pos_caption1')][0] > sk[(n, 'neg_caption')][0] and sk[(n, 'pos_caption2')][0] > sk[(n, 'neg_caption')][0]) for n in range(len(items))])
            r[key] = {'acc': ac, 'acc_pos1': p1, 'acc_pos2': p2}
        elif task == 'evaluate_text_choice':
            r[key] = {'hard_neg_acc': np.mean([float(sk[(n, 'pos_caption')][0] > sk[(n, 'neg_caption')][0]) for n in range(len(items))])}
        elif task == 'evaluate_image_choice':
            r[key] = {'hard_neg_acc': np.mean([float(sk[(n, 'caption')][0] > sk[(n, 'caption')][1]) for n in range(len(items))])}
        else:
            t_ = [float(sk[(n, 'caption_0')][0] > sk[(n, 'caption_1')][0] and sk[(n, 'caption_1')][1] > sk[(n, 'caption_0')][1]) for n in range(len(items))]
            i_ = [float(sk[(n, 'caption_0')][0] > sk[(n, 'caption_0')][1] and sk[(n, 'caption_1')][1] > sk[(n, 'caption_1')][0]) for n in range(len(items))]
            r[key] = {'txt_score': np.mean(t_), 'img_score': np.mean(i_), 'grp_score': np.mean([x * y for x, y in zip(t_, i_)])}
    r['eval_s'] = time.time() - t0; res['splits'][name] = r
    head = list(r['cos'])[0]
    print(f'== {name} ({task}, n {len(items)}, {r["eval_s"]:.0f}s, words/cap {r["words_per_caption"]:.2f}) {head}: ' +
          ' | '.join(f'{k} {r[k][head]:.3f}' for k in S), flush=True)
    json.dump(res, open(a.out + '.partial', 'w'), indent=1, default=float)
json.dump(res, open(a.out, 'x'), indent=1, default=float)
print('wrote', a.out)
