# How much of real scene-graph role structure is NOT a potential (curl-free)?  python scene_cycles.py <vg relationships.json> <psg.json> <out.json>
# For each image, directed relation edges (subject -> object instance). A curl-free role model decides every pair by a potential:
#   level 1: one potential per image (order-1 role effects only);  level 2: one potential per (image, predicate) (+ verb x role terms).
# Edges a potential must get wrong = minimum feedback arc set (MFAS) of the edge multiset (exact bitmask DP for SCCs <= 16 nodes,
# greedy Eades-Lin-Smyth bound above). Mutual pairs (a->b and b->a, same predicate) are reported apart: symmetric, excluded from swap probes.
import json, sys, collections, itertools

def sccs(nodes, adj):
    idx, low, st, on, out, c = {}, {}, [], set(), [], [0]
    sys.setrecursionlimit(100000)
    def dfs(v):
        idx[v] = low[v] = c[0]; c[0] += 1; st.append(v); on.add(v)
        for w in adj[v]:
            if w not in idx: dfs(w); low[v] = min(low[v], low[w])
            elif w in on: low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v: break
            out.append(comp)
    for v in nodes:
        if v not in idx: dfs(v)
    return out

def mfas_exact(nodes, W):                       # W[(u,v)] = multiplicity; min total weight of backward edges over orderings
    n = len(nodes); ix = {v: i for i, v in enumerate(nodes)}
    into = [[0] * n for _ in range(n)]
    for (u, v), m in W.items(): into[ix[v]][ix[u]] += m   # edge u->v is backward if v placed before u
    INF = 10 ** 9; dp = [INF] * (1 << n); dp[0] = 0
    for S in range(1 << n):
        if dp[S] == INF: continue
        for j in range(n):
            if S >> j & 1: continue
            # place j next: edges j->k with k already placed (k in S) become backward
            cost = sum(into[k][j] for k in range(n) if S >> k & 1)
            T = S | 1 << j
            if dp[S] + cost < dp[T]: dp[T] = dp[S] + cost
    return dp[(1 << n) - 1]

def mfas_greedy(nodes, W):                      # Eades-Lin-Smyth: upper bound
    out_w, in_w = collections.Counter(), collections.Counter()
    for (u, v), m in W.items(): out_w[u] += m; in_w[v] += m
    rem = set(nodes); s1, s2 = [], []
    while rem:
        v = max(rem, key=lambda x: out_w[x] - in_w[x]); s1.append(v); rem.discard(v)
        for (a, b), m in W.items():
            if a == v and b in rem: in_w[b] -= m
            if b == v and a in rem: out_w[a] -= m
    order = {v: i for i, v in enumerate(s1 + s2)}
    return sum(m for (u, v), m in W.items() if order[u] > order[v])

def violated(edges):                            # edges: list of (u, v), u != v; mutual pairs removed by caller
    W = collections.Counter(edges); nodes = sorted({x for e in W for x in e}, key=str)
    adj = collections.defaultdict(list)
    for (u, v) in W: adj[u].append(v)
    tot, exact = 0, True
    for comp in sccs(nodes, adj):
        if len(comp) < 2: continue
        cs = set(comp); Wc = {e: m for e, m in W.items() if e[0] in cs and e[1] in cs}
        if len(comp) <= 16: tot += mfas_exact(comp, Wc)
        else: tot += mfas_greedy(comp, Wc); exact = False
    return tot, exact

def analyse(images):                            # images: iterable of list[(subj_id, pred, obj_id)]
    S = collections.Counter(); per_pred_cyc = collections.Counter()
    for rels in images:
        rels = [(s, p.strip().lower(), o) for s, p, o in rels if s != o and p and p.strip()]
        if not rels: continue
        S['images'] += 1; S['edges'] += len(rels)
        bypred = collections.defaultdict(list)
        for s, p, o in rels: bypred[p].append((s, o))
        img_edges, any_cyc2, any_cyc = [], False, False
        for p, es in bypred.items():
            st = set(es); mutual = {e for e in st if (e[1], e[0]) in st}
            if mutual: any_cyc2 = True; S['mutual_edges'] += sum(1 for e in es if e in mutual)
            keep = [e for e in es if e not in mutual]; img_edges += keep; S['asym_edges'] += len(keep)
            v2, ex = violated(keep); S['viol_level2'] += v2; S['inexact'] += (not ex)
            if v2: any_cyc = True; per_pred_cyc[p] += 1
        # level 1: one potential per image over all asymmetric edges (a->b by one predicate, b->a by another counts as a conflict)
        st = set(img_edges); mut1 = {e for e in st if (e[1], e[0]) in st}
        S['level1_mutual_edges'] += sum(1 for e in img_edges if e in mut1)
        v1, ex = violated([e for e in img_edges if e not in mut1]); S['viol_level1_extra'] += v1
        S['img_mutual'] += any_cyc2; S['img_cycle_level2'] += any_cyc; S['img_conflict_level1'] += bool(v1 or mut1)
    S = dict(S)
    S['frac_img_cycle_level2'] = S['img_cycle_level2'] / S['images']; S['frac_edges_viol_level2'] = S['viol_level2'] / max(1, S['asym_edges'])
    S['frac_img_conflict_level1'] = S['img_conflict_level1'] / S['images']
    S['frac_edges_viol_level1'] = (S['viol_level1_extra'] + S['level1_mutual_edges'] / 2) / max(1, S['asym_edges'])
    S['frac_img_mutual'] = S['img_mutual'] / S['images']
    S['top_cyclic_predicates'] = per_pred_cyc.most_common(15)
    return S

def vg(path):
    for im in json.load(open(path)):
        yield [(r['subject']['object_id'], r['predicate'], r['object']['object_id']) for r in im.get('relationships', [])]

def psg(path):
    d = json.load(open(path)); preds = d['predicate_classes']
    for im in d['data']:
        yield [(s, preds[p], o) for s, o, p in im['relations']]

out = {'psg': analyse(psg(sys.argv[2])), 'vg': analyse(vg(sys.argv[1]))}
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out, indent=1))
