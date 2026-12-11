"""Step 12 pre-test: does parse quality explain retrieval loss? Per-caption parse features from the raw pregroup diagram
(list of (word, wire indices, types); output wire = index 0) vs per-caption t2i R@k.
  coco: join the step-5e D3 per-caption JSONs (s5e_gap_breakdown.py: COCO5k, same caption order) of TN and BoW checkpoints:
        PYTHONPATH=. python tools/tn/s15_parse_breakdown.py coco <out.json> <train.pkl> <test.pkl> tn=<json>[,<json>] bow=<json>[,<json>]
  psg:  struct-readout checkpoint (G1SP) on coco_psg: per-caption R@k of the full score, pooled cosine and structural term alone:
        PYTHONPATH=. python tools/tn/s15_parse_breakdown.py psg <out.json> <ckpt.pt>
Features: root type (type on wire 0), depth (word tensors on the longest path from the root holder), reach (share of words
connected to the root), dangling wires (non-output index used once), max order, #p-typed words, train frequency of the raw
diagram shape (types + wiring pattern, word identity ignored), min train word frequency, OOV, #words; psg also #caption triples.
Answers: TN-BoW R@10 deficit by bucket (bootstrap 95% CI), OLS of the deficit on all features (bootstrap SE), and the share of
the total deficit carried by 'bad parse' captions (unseen shape or dangling/unreached wires or a rare root type)."""
import sys, json, pickle
import numpy as np
from collections import Counter, defaultdict

def shape_key(tn):
    rel, out = {0: 0}, []
    for _, idx, ty in tn:
        out.append(tuple((rel.setdefault(i, len(rel)), t) for i, t in zip(idx, ty)))
    return tuple(out)

def feats(tn):
    occ = defaultdict(list)
    for t, (_, idx, ty) in enumerate(tn):
        for i, ty_ in zip(idx, ty): occ[i].append((t, ty_))
    root = occ.get(0, [])
    adj = defaultdict(set)
    for i, v in occ.items():
        for a, _ in v:
            for b, _ in v:
                if a != b: adj[a].add(b)
    dist = {}
    front = [t for t, _ in root]
    for t in front: dist[t] = 1
    while front:
        nxt = []
        for a in front:
            for b in adj[a]:
                if b not in dist: dist[b] = dist[a] + 1; nxt.append(b)
        front = nxt
    n = len(tn)
    return {'root': root[0][1] if len(root) == 1 else ('none' if not root else 'multi'),
            'depth': max(dist.values()) if dist else 0, 'reach': len(dist) / max(n, 1),
            'dangling': sum(1 for i, v in occ.items() if i != 0 and len(v) == 1),
            'max_order': max((len(idx) for _, idx, _ in tn), default=0),
            'n_p': sum(1 for _, _, ty in tn if 'p' in ty), 'n_words': n,
            'root_sig': '@'.join(next((ty for t, (_, _, ty) in enumerate(tn) if t == root[0][0]), [])) if root else ''}

def diagrams(df):
    out = []
    for row in df['captions_diagram']:
        out += row if (row and isinstance(row[0], list) and row and isinstance(row[0][0], (list, tuple)) and
                       not isinstance(row[0][0], str)) else [row]
    return out

def train_counts(path):
    df = pickle.load(open(path, 'rb')); wf, sf = Counter(), Counter()
    for tn in diagrams(df):
        wf.update(w.lower() for w, _, _ in tn); sf[shape_key(tn)] += 1
    return wf, sf

def table(F, wf, sf):
    rows = [feats(tn) for tn in F]
    for r, tn in zip(rows, F):
        w = [wf.get(x.lower(), 0) for x, _, _ in tn] or [0]
        r['w_min'] = min(w); r['oov'] = int(min(w) == 0); r['shape'] = sf.get(shape_key(tn), 0)
    return rows

rng = np.random.default_rng(0)
def ci(x, B=1000):
    x = np.asarray(x, float)
    if len(x) < 2: return [float('nan')] * 2
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

BINS = {'depth': [0, 3, 5, 7, 9], 'n_words': [0, 9, 11, 13, 16], 'shape': [0, 1, 10, 100, 1000], 'w_min': [0, 1, 10, 100, 1000],
        'dangling': [0, 1, 2], 'max_order': [0, 2, 3, 4, 5], 'n_p': [0, 1, 2, 3], 'reach': [0, 0.999]}
def keyed(rows, k):
    if k in ('root', 'root_sig', 'oov'):
        v = [str(r[k]) for r in rows]; c = Counter(v); top = {x for x, _ in c.most_common(6)}
        return np.array([x if x in top else 'other' for x in v])
    ed = BINS[k]; x = np.array([r[k] for r in rows], float); b = np.digitize(x, ed[1:])
    return np.array([f'>={ed[i]}' + (f'<{ed[i+1]}' if i + 1 < len(ed) else '') for i in b])

def bucket_tables(rows, models, diff=None):
    out = {}
    for k in list(BINS) + ['root', 'root_sig', 'oov']:
        key = keyed(rows, k); tab = []
        for g in sorted(set(key), key=lambda s: (len(s), s)):
            m = key == g; e = {'bucket': g, 'n': int(m.sum())}
            for name, R in models.items(): e[name] = float(R[m].mean())
            if diff is not None: e['diff'] = float(diff[m].mean()); e['diff_ci'] = ci(diff[m])
            tab.append(e)
        out[k] = tab
    return out

def design(rows):
    cols = {'depth': [r['depth'] for r in rows], 'n_words': [r['n_words'] for r in rows],
            'log_wmin': [np.log1p(r['w_min']) for r in rows], 'oov': [r['oov'] for r in rows],
            'log_shape': [np.log1p(r['shape']) for r in rows], 'dangling>0': [float(r['dangling'] > 0) for r in rows],
            'unreached': [float(r['reach'] < 1) for r in rows], 'max_order': [r['max_order'] for r in rows], 'n_p': [r['n_p'] for r in rows]}
    common = Counter(r['root'] for r in rows).most_common(1)[0][0]
    cols['root!=' + common] = [float(r['root'] != common) for r in rows]
    names = list(cols); X = np.array([cols[c] for c in names], float).T
    sd = X.std(0); sd[sd == 0] = 1; X = (X - X.mean(0)) / sd   # standardised: coef = change per 1 SD (binary: per SD too)
    return names, np.c_[np.ones(len(X)), X], common

def ols(rows, y, B=300):
    names, X, common = design(rows)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); bs.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    se = np.std(bs, 0); r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {'common_root': common, 'r2': float(r2), 'coef': {n: [float(b), float(s)] for n, b, s in zip(['const'] + names, beta, se)}}

def bad_mask(rows):
    rc = Counter(r['root'] for r in rows); rare = {k for k, v in rc.items() if v / len(rows) < 0.02}
    return np.array([r['shape'] == 0 or r['dangling'] > 0 or r['reach'] < 1 or r['root'] in rare for r in rows])

def summary_share(rows, diff):
    bad = bad_mask(rows); tot = diff.sum()
    return {'bad_frac_captions': float(bad.mean()), 'bad_frac_deficit': float(diff[bad].sum() / tot) if tot else None,
            'diff_bad': float(diff[bad].mean()), 'diff_good': float(diff[~bad].mean()),
            'diff_bad_ci': ci(diff[bad]), 'diff_good_ci': ci(diff[~bad]), 'diff_all': float(diff.mean())}

def show(res):
    for k, tab in res['buckets'].items():
        print(' ', k, [(e['bucket'], e['n'], *[round(e[m], 3) for m in res['models']], *([round(e['diff'], 3)] if 'diff' in e else []))
                        for e in tab], flush=True)
    if 'ols' in res: print('  OLS', res['ols'], flush=True)
    if 'share' in res: print('  share', res['share'], flush=True)

mode, outp = sys.argv[1], sys.argv[2]
if mode == 'coco':
    trp, tep = sys.argv[3], sys.argv[4]; specs = dict(a.split('=', 1) for a in sys.argv[5:])
    wf, sf = train_counts(trp); F = diagrams(pickle.load(open(tep, 'rb'))); rows = table(F, wf, sf)
    models, res = {}, {'mode': mode, 'train': trp, 'test': tep, 'n_cap': len(rows)}
    for name, paths in specs.items():
        Rs = []
        for p in paths.split(','):
            d = json.load(open(p))['test5k']['per_caption']
            assert len(d['R10']) == len(rows), (p, len(d['R10']), len(rows))
            agree = np.mean(np.array(d['n_words']) == np.array([r['n_words'] for r in rows]))
            print(p, 'n_words agreement', round(float(agree), 4), flush=True); res[f'agree_{p}'] = float(agree)
            Rs.append(np.array(d['R10']))
        models[name] = np.mean(Rs, 0)
    diff = models['tn'] - models['bow']
    res.update(models=list(models), means={k: float(v.mean()) for k, v in models.items()},
               buckets=bucket_tables(rows, models, diff), ols=ols(rows, diff), share=summary_share(rows, diff),
               ols_tn=ols(rows, models['tn']), ols_bow=ols(rows, models['bow']),
               per_caption={**{k: v.tolist() for k, v in models.items()}, 'feats': rows})
    print('means', res['means'], flush=True); show(res)
    print('  OLS tn', res['ols_tn'], '\n  OLS bow', res['ols_bow'], flush=True)
else:
    import torch
    from pathlib import Path
    from modules.utils.factory import build_experiment, load_obj
    from modules.utils.general import setup_exp, CheckpointManager
    from modules.data_pipeline.engine import DataEngine
    from modules.models.fusion.engine import MMEvaluator
    from modules.models.fusion.caption_graph import REGISTRY
    sys.path.insert(0, str(Path(__file__).parent))
    from s5e_gap_breakdown_lib import encode
    ck = sys.argv[3]
    config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
    ansatz, image_model, text_model, _ = build_experiment(config, DEV)
    de = DataEngine(config, ansatz, DEV)
    tr, va = de.compile_text('train'), de.compile_text('val')
    de.text_init(text_model, __import__('pandas').concat([tr, va], ignore_index=True))
    CheckpointManager.load_model(ck, image_model, text_model, DEV)
    text_model.to(DEV).eval(); image_model.to(DEV).eval(); st = image_model.struct
    te = de.compile_text('coco_psg')
    text_model.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
    G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
    row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
    X = torch.tensor([[float(row_of[int(Path(str(f)).stem)])] for f in te['file_name']], device=DEV)
    caps = [(e, s) for es, ss in zip(te['captions_einsum'], te['captions_symbols']) for e, s in zip(es, ss)]
    img_of = np.array([i for i, ss in enumerate(te['captions_symbols']) for _ in ss])
    F = [d for ds in te['captions_diagram'] for d in ds]; assert len(F) == len(caps)
    ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
    with torch.no_grad():
        I, C, io, _ = encode(ev, de.get_loader(te, split='coco_psg'), mapper)
        assert (io == img_of).all()
        sim = C @ I.T; fn = getattr(st, 'eval_logits', st.logits)
        S = torch.cat([fn(caps[j:j + 64], X) for j in range(0, len(caps), 64)])
    def rk(L, k=10):
        io_ = torch.from_numpy(img_of).to(L.device); pos = L.gather(1, io_.view(-1, 1))
        neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io_] = False
        g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
        return ((k - g) / (t + 1)).clamp(0, 1).cpu().numpy()
    wf, sf = train_counts(config['dataset']['train']['text_path']); rows = table(F, wf, sf)
    for r, (_, s) in zip(rows, caps): r['n_triples'] = len(REGISTRY.get(id(s), ([], []))[1])
    BINS['n_triples'] = [0, 1, 2, 3]
    models = {'full': rk(sim + S), 'pooled': rk(sim), 'struct': rk(S)}
    res = {'mode': mode, 'ckpt': ck, 'n_cap': len(rows), 'models': list(models), 'means': {k: float(v.mean()) for k, v in models.items()},
           'full_R1': float(rk(sim + S, 1).mean()), 'full_R5': float(rk(sim + S, 5).mean()),
           'buckets': bucket_tables(rows, models), 'ols_full': ols(rows, models['full']), 'ols_struct': ols(rows, models['struct']),
           'bad': {'frac': float(bad_mask(rows).mean()), 'full_bad': float(models['full'][bad_mask(rows)].mean()),
                   'full_good': float(models['full'][~bad_mask(rows)].mean()), 'full_bad_ci': ci(models['full'][bad_mask(rows)]),
                   'full_good_ci': ci(models['full'][~bad_mask(rows)])},
           'per_caption': {**{k: v.tolist() for k, v in models.items()}, 'feats': rows}}
    print('means', res['means'], 'R1/R5', res['full_R1'], res['full_R5'], flush=True); show(res)
    print('  OLS full', res['ols_full'], '\n  OLS struct', res['ols_struct'], '\n  bad', res['bad'], flush=True)
json.dump(res, open(outp, 'x'))
