"""Step 7B: treewidth-1 versions of the REACT++ graph files: per graph, a maximum-score spanning forest of its object pairs
(Kruskal on the best relation score per pair; every relation on a kept pair stays, parallel edges keep treewidth 1). Objects,
their order and the crops are unchanged.   PYTHONPATH=. python tools/tn/s7_forest.py data/react/graphs_train.pt data/react/graphs_train_tw1.pt"""
import sys, torch
G = torch.load(sys.argv[1]); os_, rs_ = G['obj_start'].tolist(), G['rel_start'].tolist()
rel, sc = G['rel'], G['rel_score']; keep_idx, starts = [], [0]
for g in range(len(os_) - 1):
    a, b = rs_[g], rs_[g + 1]; parent = list(range(os_[g + 1] - os_[g]))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    best = {}
    for e in range(a, b):
        q = tuple(sorted((int(rel[e, 0]), int(rel[e, 1]))))
        if q not in best or sc[e] > sc[best[q]]: best[q] = e
    pairs = set()
    for q, e in sorted(best.items(), key=lambda t: -float(sc[t[1]])):
        x, y = find(q[0]), find(q[1])
        if x != y: parent[x] = y; pairs.add(q)
    kept = [e for e in range(a, b) if tuple(sorted((int(rel[e, 0]), int(rel[e, 1])))) in pairs]
    keep_idx += kept; starts.append(starts[-1] + len(kept))
k = torch.tensor(keep_idx, dtype=torch.long)
H = dict(G); H['rel'] = rel[k]; H['rel_score'] = sc[k]; H['rel_start'] = torch.tensor(starts); H['tw'] = (torch.diff(H['rel_start']) > 0).long()
H['capped_tw1'] = len(rel) - len(k)
torch.save(H, sys.argv[2])
import numpy as np; n = np.diff(starts)
print(f'{sys.argv[2]}: relations {len(rel)} -> {len(k)} (p50 per graph {np.median(n):.0f}, max {n.max()})')
