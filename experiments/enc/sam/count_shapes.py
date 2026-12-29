"""How many Visual Genome photos hold fact graphs of each shape, and in how many is the shape needed?  Counting only.  count_shapes.py"""
import os, json, collections, itertools, torch, time
os.chdir('/cs/research/pplv/comp_bridge/qclip_wt/gg'); t0 = time.time()
D = torch.load('out/gg/mask/items.pt', weights_only=False); imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}
used = set(D['train'][:9500]) | set(D['held'][:500]); [used.update(D[k]['row'].tolist()) for k in ('old', 'select', 'sealed')]
nm = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip(); bx = lambda o: (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])
def iou(a, b): w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return w / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w)
C, F = collections.Counter(), collections.Counter(); ex = collections.defaultdict(list); N = 0
for im in json.load(open('data/vg/raw/relationships.json')):
    i = int(im['image_id']); c = meta[i].get('coco_id'); r_ = imtr.get(int(c)) if c else None; N += 1
    node = []                                       # merged objects: [name, box]
    def idx(o):
        n, b = nm(o), bx(o)
        for k, (m, q) in enumerate(node):
            if m == n and iou(b, q) > .5: return k
        node.append((n, b)); return len(node) - 1
    E = {}
    for r in im['relationships']:
        if nm(r['subject']) and nm(r['object']):
            a, b = idx(r['subject']), idx(r['object'])
            if a != b: E.setdefault(frozenset((a, b)), (a, r['predicate'].lower().strip(), b))
    A = collections.defaultdict(set)
    for e in E: a, b = e; A[a].add(b); A[b].add(a)
    cnt = collections.Counter(n for n, _ in node); rep = {k for k, (n, _) in enumerate(node) if cnt[n] > 1}; S = {}
    tri = [t for a in A for b, c_ in itertools.combinations(sorted(A[a]), 2) if a < b and c_ in A[b] for t in [(a, b, c_)]]
    sq = [(a, b, c_, d) for a, c_ in itertools.combinations(sorted(A), 2) for b, d in itertools.combinations(sorted(A[a] & A[c_]), 2) if a < b]
    # degree-2 star / chain with at least two repeated names
    S['chain of 2 facts, 2 repeated names'] = any(len({a, b, c_} & rep) >= 2 for b in A for a, c_ in itertools.combinations(A[b], 2))
    S['triangle'] = bool(tri); S['triangle, 2+ repeated names'] = any(len(set(t) & rep) >= 2 for t in tri); S['triangle, all repeated'] = any(set(t) <= rep for t in tri)
    S['4-loop'] = bool(sq); S['4-loop, 2+ repeated names'] = any(len(set(t) & rep) >= 2 for t in sq); S['4-loop, all repeated'] = any(set(t) <= rep for t in sq)
    # a loop is NEEDED only if a wrong assignment satisfies every edge but not the loop: same labelled edges present elsewhere
    lab = collections.defaultdict(set); [lab[(node[a][0], p, node[b][0])].add((a, b)) for a, p, b in E.values()]
    def decoy(t):
        """an open walk with the same facts: every fact of the loop also holds of some pair, chained so that all but the closing step share instances"""
        L = [E[frozenset((t[k], t[(k + 1) % len(t)]))] for k in range(len(t))]
        for s in range(len(L)):
            P = [None]; ok = {(k,) for k in range(len(node)) if node[k][0] == node[t[s]][0]}
            for j in range(len(L)):
                a, p, b = L[(s + j) % len(L)]; fwd = a == t[(s + j) % len(L)]; pairs = lab[(node[a][0], p, node[b][0])]; ok = {w + (y,) for w in ok for x, y in ((u, v) if fwd else (v, u) for u, v in pairs) if x == w[-1]}
            if any(w[0] != w[-1] for w in ok): return True
        return False
    S['triangle with a labelled open decoy'] = any(decoy(t) for t in tri if set(t) & rep); S['4-loop with a labelled open decoy'] = any(decoy(t) for t in sq if set(t) & rep)
    for k, v in S.items():
        if v: C[k] += 1; F[k] += r_ is not None and r_ not in used; len(ex[k]) < 3 and ex[k].append(i)
print('photos with relations', N, f'{time.time() - t0:.0f}s')
for k in C: print(f'{k:45s} all photos {C[k]:6d}   unused, in COCO train {F[k]:6d}   e.g. {ex[k]}')
