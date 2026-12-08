# Blind (no image, no model) baselines for the SVO swap tests: pick the word order seen more in the TRAIN captions of the same split.
# Counts are over unique (caption, positive image) pairs. Ties = 0.5. usage: PYTHONPATH=. python experiments/slot/blind_swap.py
import yaml, numpy as np, pandas as pd, collections as C, json
from modules.data_pipeline.datasets import build_swap_set, build_swap95
from modules.data_pipeline.splits import assign
pool = pd.read_pickle('data/svo-probes/processed/all.pkl'); w = lambda x: str(x).strip().lower() if isinstance(x, str) and x.strip() else '<none>'
res = C.defaultdict(list)
for k in range(5):
    spec = yaml.safe_load(open('configs/data/svo-probes.yaml'))['split']; spec['seed'] = k
    lab, _ = assign(pool, spec); p = pool.assign(split=lab)
    tr = p[p.split == 'train'].drop_duplicates(['subj', 'verb', 'obj', 'pos_image_id'])
    tri, sub, obj, sv, vo = C.Counter(), C.Counter(), C.Counter(), C.Counter(), C.Counter()
    for r in tr.itertuples():
        s, v, o = w(r.subj), w(r.verb), w(r.obj); tri[s, v, o] += 1; sub[s] += 1; obj[o] += 1; sv[s, v] += 1; vo[v, o] += 1
    preds = {'triple': lambda s, v, o: tri[s, v, o],
             'roles': lambda s, v, o: np.log(sub[s] + 1) - np.log(obj[s] + 1) + np.log(obj[o] + 1) - np.log(sub[o] + 1),
             'verb_roles': lambda s, v, o: np.log(sv[s, v] + 1) + np.log(vo[v, o] + 1)}
    for name, df in {'swap95': build_swap95(p[p.split == 'test']), 'swap_full': build_swap_set(p[p.split == 'test'])}.items():
        for pn, f in preds.items():
            a = [0.5 if (x := f(w(r.subj), w(r.verb), w(r.obj))) == (y := f(w(r.obj), w(r.verb), w(r.subj))) else float(x > y) for r in df.itertuples()]
            res[name, pn].append(np.mean(a))
            if pn == 'triple': res[name, 'triple_ties'].append(np.mean([tri[w(r.subj), w(r.verb), w(r.obj)] == tri[w(r.obj), w(r.verb), w(r.subj)] for r in df.itertuples()]))
for (n, pn), v in sorted(res.items()): print(f'{n:9s} {pn:12s} mean {np.mean(v):.3f} sd {np.std(v):.3f}  per split {np.round(v, 3).tolist()}')
