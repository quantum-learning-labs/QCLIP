# Blind (no image, no model) baselines for ARO VG-Attribution / VG-Relation on our splits: choose the caption whose parts are more frequent in
# TRAIN true captions. att: sum log(1+count(adj, noun)); rel: triple count, and verb-conditioned roles log(1+c(x as subj of r)) + log(1+c(y as obj of r)).
# Also counts test items whose false caption occurs as a TRUE caption anywhere in ARO. usage: PYTHONPATH=. python experiments/slot/blind_aro.py
import re, yaml, numpy as np, pandas as pd, collections as C
from modules.data_pipeline.splits import assign
d = pd.read_pickle('data/aro/processed/all.pkl')
def parse(c, subset):
    if subset == 'att':
        m = re.match(r'^the (.+) and the (.+)$', c)
        if not m: return None
        out = []
        for part in m.groups():
            w = part.split()
            if len(w) < 2: return None
            out.append((' '.join(w[:-1]), w[-1]))
        return tuple(out)
    m = re.match(r'^the (.+?) (is|are) (.+?) the (.+)$', c)
    return (m.group(1), m.group(3), m.group(4)) if m else None
for col in ['true_caption', 'false_caption']: d[col + '_p'] = [parse(c, s) for c, s in zip(d[col], d.subset)]
d = d[d.true_caption_p.notna() & d.false_caption_p.notna()].reset_index(drop=True)
alltrue = set(d.true_caption_p)
res = C.defaultdict(list)
for k in range(5):
    spec = yaml.safe_load(open('configs/data/aro.yaml'))['split']; spec['seed'] = k
    sp = assign(d, spec)[0]; tr, te = d[sp == 'train'], d[sp == 'test']
    an, tri, sv, vo = C.Counter(), C.Counter(), C.Counter(), C.Counter()
    for s_, p in zip(tr.subset, tr.true_caption_p):
        if s_ == 'att': an[p[0]] += 1; an[p[1]] += 1
        else: x, r, y = p; tri[p] += 1; sv[x, r] += 1; vo[r, y] += 1
    L = lambda c: np.log1p(c)
    f = {'att': {'adj_noun': lambda p: L(an[p[0]]) + L(an[p[1]])},
         'rel': {'triple': lambda p: tri[p], 'verb_roles': lambda p: L(sv[p[0], p[1]]) + L(vo[p[1], p[2]])}}
    for sub in ['att', 'rel']:
        t = te[te.subset == sub]
        for name, g in f[sub].items():
            a = [0.5 if g(tp) == g(fp) else float(g(tp) > g(fp)) for tp, fp in zip(t.true_caption_p, t.false_caption_p)]
            res[sub, name].append(np.mean(a)); res[sub, name + '_ties'].append(np.mean([g(tp) == g(fp) for tp, fp in zip(t.true_caption_p, t.false_caption_p)]))
        if sub == 'rel':
            g = f['rel']['verb_roles']; m_ = np.array([fp in alltrue for fp in t.false_caption_p])
            a = np.array([0.5 if g(tp) == g(fp) else float(g(tp) > g(fp)) for tp, fp in zip(t.true_caption_p, t.false_caption_p)])
            res[sub, 'verb_roles_on_attested'].append(a[m_].mean()); res[sub, 'verb_roles_on_unattested'].append(a[~m_].mean())
            tc = np.array([0.5 if tri[tp] == tri[fp] else float(tri[tp] > tri[fp]) for tp, fp in zip(t.true_caption_p, t.false_caption_p)])
            res[sub, 'triple_on_attested'].append(tc[m_].mean())
        res[sub, 'false_is_real_caption'].append(np.mean([fp in alltrue for fp in t.false_caption_p])); res[sub, 'n_test'].append(len(t))
for (s_, n), v in sorted(res.items()): print(f'{s_} {n:22s} mean {np.mean(v):.3f}  per split {np.round(v, 3).tolist()}')
