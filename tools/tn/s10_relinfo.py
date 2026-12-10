"""Diagnosis E3: how much of the relation (label and direction) is predictable from the two nouns alone, in the training data.
Any objective (contrastive or likelihood) can only ground in the image what the nouns do not already determine.
Image side: PSG ground-truth edges (subject class, object class, predicate) [+ coarse box geometry]; train = train_negs_psg images,
test = validation_psg (coco_psg) images. Caption side: caption_graph triples (subject noun, relation word, object noun).
Reports top-1 predicate accuracy and cross-entropy (nats) for: global prior, class/noun pair, pair + geometry (image side);
direction accuracy: P(train count(s,o,r) > count(o,s,r)) on test edges with s != o (ties = .5).
  PYTHONPATH=. python tools/tn/s10_relinfo.py <out.json>"""
import sys, json, math, collections
from pathlib import Path
import torch
from modules.utils.general import load_pkl
from modules.models.fusion.caption_graph import caption_graph

G = torch.load('data/psg/graphs.pt')
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
start = G['obj_start'].tolist(); cls = G['obj_cls'].tolist(); box = G['obj_box'].tolist(); P = G['predicate_names']
tr = load_pkl('data/psg/splits/train_negs_psg.pkl'); te = load_pkl('data/psg/splits/validation_psg.pkl')
def rows(df): return sorted({row_of[int(Path(str(f)).stem)] for f in df['file_name'] if int(Path(str(f)).stem) in row_of})
Rtr, Rte = rows(tr), rows(te); assert not set(Rtr) & set(Rte)

def geom(a, b):   # coarse relative geometry of subject box a vs object box b
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2; bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w = max(a[2] - a[0], b[2] - b[0], 1); h = max(a[3] - a[1], b[3] - b[1], 1)
    sx = 0 if abs(ax - bx) < .25 * w else (1 if ax > bx else -1); sy = 0 if abs(ay - by) < .25 * h else (1 if ay > by else -1)
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    A = max((a[2] - a[0]) * (a[3] - a[1]), 1); B = max((b[2] - b[0]) * (b[3] - b[1]), 1)
    inside = 2 if ix > .9 * min(A, B) else (1 if ix > 0 else 0); ra = round(max(-2, min(2, math.log(A / B) / math.log(4))))
    return (sx, sy, inside, ra)
def edges(R):
    for r in R:
        o = start[r]
        for s, t, p in G['rel'][r]:
            s, t, p = int(s), int(t), int(p)
            yield cls[o + s], cls[o + t], p, geom(box[o + s], box[o + t])

def evaluate(train, test, ctx_fns, nlab):
    """train/test: lists of (ctx_tuple_full, label). ctx_fns: name -> fn(item) giving a context key. Backoff to global prior."""
    glob = collections.Counter(l for _, l in train); n = sum(glob.values())
    q = lambda l: (glob[l] + .5) / (n + .5 * nlab)
    out = {}
    for name, f in ctx_fns.items():
        C = collections.defaultdict(collections.Counter)
        for x, l in train: C[f(x)][l] += 1
        acc = ce = 0.0
        for x, l in test:
            c = C.get(f(x)) if f(x) is not None else None
            if c: tot = sum(c.values()); pred = c.most_common(1)[0][0]; p = (c[l] + q(l)) / (tot + 1)   # Dirichlet backoff to the smoothed prior, weight 1
            else: pred = glob.most_common(1)[0][0]; p = q(l)
            acc += pred == l; ce -= math.log(p)
        out[name] = {'top1': acc / len(test), 'ce_nats': ce / len(test)}
    return out
def direction(train, test, key, flip):
    C = collections.Counter(key(x) for x in train); a = m = 0
    for x in test:
        k, kr = key(x), key(flip(x))
        if k == kr: continue
        m += 1; a += 1.0 if C[k] > C[kr] else (.5 if C[k] == C[kr] else 0.0)
    return {'acc': a / max(m, 1), 'n': m}

res = {}
Etr, Ete = list(edges(Rtr)), list(edges(Rte))
tri = lambda E: [((s, o, g), p) for s, o, p, g in E]
res['image'] = {'n_train_edges': len(Etr), 'n_test_edges': len(Ete), 'n_pred': len(P),
  'predicate': evaluate(tri(Etr), tri(Ete), {'prior': lambda x: None, 'class_pair': lambda x: x[:2], 'geometry_only': lambda x: x[2],
                                             'class_pair+geometry': lambda x: x}, len(P))}
fl = lambda g: (-g[0], -g[1], g[2], -g[3])
res['image']['direction'] = {
  'class_pair+pred': direction(Etr, Ete, lambda e: (e[0], e[1], e[2]), lambda e: (e[1], e[0], e[2], fl(e[3]))),
  'class_pair+pred+geometry': direction(Etr, Ete, lambda e: (e[0], e[1], e[2], e[3]), lambda e: (e[1], e[0], e[2], fl(e[3])))}
# predicate share explained: top predicates
cnt = collections.Counter(p for _, _, p, _ in Ete); res['image']['top_predicates'] = [(P[p], c / len(Ete)) for p, c in cnt.most_common(8)]

def ctriples(df):
    out = []
    for ds in df['captions_diagram']:
        for d in (ds if isinstance(ds, (list, tuple)) and ds and isinstance(ds[0], (list, tuple)) and ds[0] and isinstance(ds[0][0], (list, tuple)) else [ds]):
            nouns, trip = caption_graph(d)
            for a, w, b in trip: out.append((nouns[a][1].lower(), nouns[b][1].lower(), w.lower()))
    return out
Ctr, Cte = ctriples(tr), ctriples(te)
labs = {w for _, _, w in Ctr + Cte}
res['caption'] = {'n_train_triples': len(Ctr), 'n_test_triples': len(Cte), 'n_rel_words': len(labs),
  'relation_word': evaluate([((s, o), w) for s, o, w in Ctr], [((s, o), w) for s, o, w in Cte],
                            {'prior': lambda x: None, 'noun_pair': lambda x: x}, len(labs)),
  'direction': direction(Ctr, Cte, lambda t: t, lambda t: (t[1], t[0], t[2])),
  'test_pairs_seen_in_train': (lambda S: sum((s, o) in S for s, o, _ in Cte) / max(len(Cte), 1))({(a, b) for a, b, _ in Ctr})}
cnt = collections.Counter(w for _, _, w in Cte); res['caption']['top_relation_words'] = [(w, c / len(Cte)) for w, c in cnt.most_common(10)]
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
