"""Step 7D: print caption graphs (modules/models/fusion/caption_graph.py) for some captions and report coverage.
  PYTHONPATH=. python tools/tn/s7d_caption_graph.py <pkl with captions_diagram> [n_print]"""
import sys, pickle, collections
from modules.models.fusion.caption_graph import caption_graph
df = pickle.load(open(sys.argv[1], 'rb')); npr = int(sys.argv[2]) if len(sys.argv) > 2 else 20
caps = [(c, d) for cs, ds in zip(df['captions'], df['captions_diagram']) for c, d in zip(cs, ds)]
k = 0; ntr = collections.Counter(); nno = collections.Counter(); rel = collections.Counter()
for c, d in caps:
    nouns, tr = caption_graph(d); ntr[min(len(tr), 4)] += 1; nno[min(len(nouns), 6)] += 1; rel.update(w for _, w, _ in tr)
    if k < npr: print(repr(c), '->', [w for _, w in nouns], [(nouns[s][1], r, nouns[o][1]) for s, r, o in tr]); k += 1
n = len(caps)
print(f'captions {n}; triples per caption {dict(sorted(ntr.items()))}; >=1 triple {1 - ntr[0] / n:.3f}; nouns {dict(sorted(nno.items()))}')
print('top relation words', rel.most_common(30))
