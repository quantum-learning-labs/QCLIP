"""Three perfect readers on the human scene labels of Visual Genome (108,077 photos): what does it take to retrieve, once every single word is recognised without error?
 (a) one by one     every word is somewhere in the photo                     'car', 'bench', 'red', 'blue' are all there
 (b) together       SOME arrangement of the words is true of the photo       red car + blue bench, or blue car + red bench       = the best any reader can do without the caption's grammar
 (c) grammar        the caption's own arrangement is true of the photo       red car + blue bench
 (a) -> (b) is composition in reading the PHOTO;  (b) -> (c) is what the caption's grammar adds (the quantity bounded by Theorem 1).
 Ties at random; recall for random galleries in closed form (see arr_vg.py).  --check: counts and recall again by brute force on real random galleries.      arr_vg2.py -> out/gg/arr/vg2.json"""
import json, math, random, time, collections, itertools, sys
t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); D = '/cs/research/pplv/comp_bridge/qclip/data/vg/raw/'; rng = random.Random(0); R = {}
COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan', beige='tan')
A = json.load(open(D + 'attributes.json')); M = len(A); ids = [a['image_id'] for a in A]; at = {i: k for k, i in enumerate(ids)}; has = collections.defaultdict(set); photos = []
for i, a in enumerate(A):
    nc = collections.defaultdict(set)
    for o in a['attributes']:
        n = o['names'][0].lower().strip() if o.get('names') else None
        if n: nc[n] |= {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}
    photos.append(nc)
    for n, cs in nc.items():
        has['n', n].add(i)
        for c in cs: has['p', n, c].add(i); has['c', c].add(i)
del A; say('attributes', M)
A = json.load(open(D + 'relationships.json')); rel = [[] for _ in range(M)]; name = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
for a in A:
    i = at.get(a['image_id'])
    if i is None: continue
    t = {(name(r['subject']), r['predicate'].lower().strip(), name(r['object'])) for r in a['relationships']}; rel[i] = sorted(x for x in t if all(x) and x[0] != x[2])
    for s, p, o in rel[i]: has['n', s].add(i); has['n', o].add(i); has['v', p].add(i); has['t', s, p, o].add(i)
del A; say('relations')
def bits(l):
    b = bytearray(M // 8 + 1)
    for i in l: b[i >> 3] |= 1 << (i & 7)
    return int.from_bytes(b, 'little')
cache = {}; ALL = (1 << M) - 1
def B(*k):
    if k not in cache: cache[k] = bits(has.get(k, ()))
    return cache[k]
def AND(l):
    x = ALL
    for y in l: x &= y
    return x
def OR(l):
    x = 0
    for y in l: x |= y
    return x
def some_bijection(N, C):
    """photos where the nouns N hold the colours C in SOME one-to-one way (sum over subsets, the skeleton of a permanent)"""
    f = {0: ALL}
    for n in N:
        g = {}
        for used, x in f.items():
            for j, c in enumerate(C):
                if not used >> j & 1 and (y := x & B('p', n, c)): g[used | 1 << j] = g.get(used | 1 << j, 0) | y
        f = g
    return f.get((1 << len(C)) - 1, 0)
def r1(others, N): p = others / (M - 1); return 1. if p == 0 else (1 - (1 - p) ** N) / (N * p)
def r10(others, N):
    lam = others / (M - 1) * (N - 1); s, q = 0., math.exp(-lam)
    if lam > 200: return min(1., 10 / (1 + lam))
    for x in range(int(lam + 12 * math.sqrt(lam) + 40)): s += q * min(1., 10 / (1 + x)); q *= lam / (x + 1)
    return min(1., s)
def table(name, Q):
    c = [[x.bit_count() for x in q] for q in Q]; n = len(c); o = dict(n=n, bits_one_by_one=sum(math.log2(M / q[0]) for q in c) / n, bits_together=sum(math.log2(M / q[1]) for q in c) / n, bits_grammar=sum(math.log2(M / q[2]) for q in c) / n, natural_look_alike=sum(q[1] > q[2] for q in c) / n)
    for N in (1000, 5000, 25000, M): o[f'N{N}'] = {k: [sum(f(q[j] - 1, N) for q in c) / n * 100 for j in range(3)] for k, f in (('R1', r1), ('R10', r10))}
    R[name] = o; f3 = lambda v: ' / '.join(f'{x:5.1f}' for x in v); say(f'{name:44s} bits {o["bits_one_by_one"]:4.1f} / {o["bits_together"]:4.1f} / {o["bits_grammar"]:4.1f}  | R@1 of 5,000: {f3(o["N5000"]["R1"])}   R@10: {f3(o["N5000"]["R10"])}  | R@1 of {M:,}: {f3(o[f"N{M}"]["R1"])}  | a photo with the same words the other way round exists: {o["natural_look_alike"]:.2f}')
def coloured(i, m):
    l = [(n, next(iter(cs))) for n, cs in photos[i].items() if len(cs) == 1]; rng.shuffle(l); o, used = [], set()
    for n, c in l:
        if c not in used: o.append((n, c)); used.add(c)
        if len(o) == m: return o
def sample(make, n=6000):
    Q = []; order = list(range(M)); rng.shuffle(order)
    for i in order:
        if (q := make(i)) is not None: Q.append((i, q))
        if len(Q) == n: break
    return Q
def q_col(s): N, C = [n for n, _ in s], [c for _, c in s]; return AND([B('n', n) for n in N] + [B('c', c) for c in C]), some_bijection(N, C), AND([B('p', n, c) for n, c in s])
ACT = {'on', 'in', 'of', 'has', 'with', 'at', 'have', 'and', 'for', 'to', 'from', 'by', 'are', 'is', 'wearing', 'wears', 'wear', 'a', 'on a', 'in a'}
def q_rel(s, col=(), extra=()):
    """k relations, colours on some of the nouns, extra nouns; (b): every relation joins some two of the named nouns, every colour is held by some named noun"""
    N = sorted({x for a, _, b in s for x in (a, b)} | {n for n, _ in col} | set(extra)); nouns = [B('n', n) for n in N]; hold = lambda c: OR(B('p', n, c) for n in N); join = lambda p: OR(B('t', x, p, y) for x in N for y in N if x != y)
    return AND(nouns + [B('v', p) for _, p, _ in s] + [B('c', c) for _, c in col]), AND(nouns + [join(p) for _, p, _ in s] + [hold(c) for _, c in col]), AND(nouns + [B('t', *x) for x in s] + [B('p', n, c) for n, c in col])
if '--check' in sys.argv:                                       # brute force: real galleries of 5,000 photos, sets of labels, no bit tricks
    Q = sample(lambda i: coloured(i, 2), 400); rec = [0., 0., 0.]
    for i, s in Q:
        (n1, c1), (n2, c2) = s; gal = rng.sample([j for j in range(M) if j != i], 4999); fit = [0, 0, 0]
        for j in gal:
            nc = photos[j]; h = lambda n: nc.get(n, set()); inn = lambda n: j in has['n', n]; anyc = set().union(*nc.values()) if nc else set()
            fit[0] += inn(n1) and inn(n2) and c1 in anyc and c2 in anyc; a, b = c1 in h(n1) and c2 in h(n2), c2 in h(n1) and c1 in h(n2); fit[1] += a or b; fit[2] += a
        rec = [r + 100 / (1 + f) / len(Q) for r, f in zip(rec, fit)]
    say('brute force, 400 queries, 2 coloured objects, R@1 of 5,000:', ' / '.join('%.1f' % x for x in rec)); q = [q_col(s) for _, s in Q]; say('closed form on the same queries:                             ', ' / '.join('%.1f' % (sum(r1(x[k].bit_count() - 1, 5000) for x in q) / len(q) * 100) for k in range(3)))
for m in range(1, 7): table(f'{m} coloured objects', [q_col(s) for _, s in sample(lambda i: coloured(i, m), 6000 if m < 5 else 2500)])
for lab, keep in (('relation (any)', lambda p: True), ('action', lambda p: p not in ACT)):
    for k in (1, 2):
        def some_rel(i): l = [x for x in rel[i] if keep(x[1])]; return rng.sample(l, k) if len(l) >= k else None
        table(f'{k} x {lab}', [q_rel(s) for _, s in sample(some_rel)])
def coco_like(i, act):
    """as the average COCO caption: three or four nouns, one colour, one or two relations"""
    l = [x for x in rel[i] if not act or x[1] not in ACT]; c = coloured(i, 1)
    if not l or not c: return None
    s = [rng.choice(l)]; more = [x for x in rel[i] if x not in s and (x[0] in s[0] or x[2] in s[0])]
    return s + ([rng.choice(more)] if more and rng.random() < .5 else []), c
for act in (False, True): table(f'caption-like: 1-2 relations, 1 colour{" (action first)" if act else ""}', [q_rel(*s) for _, s in sample(lambda i: coco_like(i, act))])
json.dump(R, open('out/gg/arr/vg2.json', 'w'), indent=1); say('VG2 DONE')
