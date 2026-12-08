# How many swap items are counter-prior or balanced? per split: verb_roles prediction on each test swap item; and items whose reversed triple
# is itself a caption of some image in the whole pool (both orders exist = image-necessary pairs).
import yaml, numpy as np, pandas as pd, collections as C
from modules.data_pipeline.datasets import build_swap_set, build_swap95
from modules.data_pipeline.splits import assign
pool = pd.read_pickle('data/svo-probes/processed/all.pkl'); w = lambda x: str(x).strip().lower() if isinstance(x, str) and x.strip() else '<none>'
alltri = set((w(r.subj), w(r.verb), w(r.obj)) for r in pool.itertuples())
for k in range(5):
    spec = yaml.safe_load(open('configs/data/svo-probes.yaml'))['split']; spec['seed'] = k
    lab, _ = assign(pool, spec); p = pool.assign(split=lab)
    tr = p[p.split == 'train'].drop_duplicates(['subj', 'verb', 'obj', 'pos_image_id']); sv, vo = C.Counter(), C.Counter()
    for r in tr.itertuples(): sv[w(r.subj), w(r.verb)] += 1; vo[w(r.verb), w(r.obj)] += 1
    f = lambda s, v, o: np.log(sv[s, v] + 1) + np.log(vo[v, o] + 1)
    for name, df in {'swap95': build_swap95(p[p.split == 'test']), 'swap_full': build_swap_set(p[p.split == 'test'])}.items():
        T = [(w(r.subj), w(r.verb), w(r.obj)) for r in df.itertuples()]
        d = np.array([np.sign(f(*t) - f(t[2], t[1], t[0])) for t in T]); both = np.array([(t[2], t[1], t[0]) in alltri for t in T])
        print(k, name, len(T), 'prior-right', int((d > 0).sum()), 'tie', int((d == 0).sum()), 'counter-prior', int((d < 0).sum()), '| reversed caption exists', int(both.sum()))
