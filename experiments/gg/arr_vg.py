"""Model-free: retrieval by PERFECT reading, on the human scene labels of Visual Genome (108,077 photos).  When does the arrangement still matter once every word is read correctly?
 Description = m coloured objects of a photo, e.g. m = 2: 'red car, blue bench' (different nouns, different colours), or k relations 'man riding horse'.
   words only          photos whose labels contain all the nouns and all the colours, on any object      (for relations: all nouns and all predicates)
   + arrangement       photos in which every noun has its own colour                                     (for relations: the right subject and object)
 Ties are broken at random, so recall@1 = E[1 / (1 + number of other fitting photos in the gallery)]; galleries are random draws of the 108,077 photos (closed form for a binomial number of fitting photos).
 Labels are incomplete, but they are treated as the whole truth for both readers, so the comparison is fair.      arr_vg.py  -> out/gg/arr/vg.json"""
import json, math, random, time, collections, sys
t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); D = '/cs/research/pplv/comp_bridge/qclip/data/vg/raw/'; rng = random.Random(0); R = {}
COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan', beige='tan')
A = json.load(open(D + 'attributes.json')); M = len(A); say('photos', M); has = collections.defaultdict(list); photos = []
for i, a in enumerate(A):
    nc = collections.defaultdict(set)
    for o in a['attributes']:
        n = o['names'][0].lower().strip() if o.get('names') else None
        if not n: continue
        nc[n] |= {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}
    photos.append(nc)
    for n, cs in nc.items():
        has['n', n].append(i)
        for c in cs: has['p', n, c].append(i)
    for c in set().union(*nc.values()) if nc else (): has['c', c].append(i)
del A; say('indexed')
def bits(l):
    b = bytearray(M // 8 + 1)
    for i in l: b[i >> 3] |= 1 << (i & 7)
    return int.from_bytes(b, 'little')
cache = {}
def B(k):
    if k not in cache: cache[k] = bits(has.get(k, ()))
    return cache[k]
def allof(keys):
    x = B(keys[0])
    for k in keys[1:]: x &= B(k)
    return x.bit_count()
def r1(others, N):                                              # E[1 / (1 + X)], X ~ Bin(N - 1, others / (M - 1))
    p = others / (M - 1); return 1. if p == 0 else (1 - (1 - p) ** N) / (N * p)
def r10(others, N):                                             # E[min(1, 10 / (1 + X))], Poisson for X
    lam = others / (M - 1) * (N - 1); s, q, cdf = 0., math.exp(-lam), 0.
    if lam > 200: return min(1., 10 / (1 + lam))
    for x in range(int(lam + 12 * math.sqrt(lam) + 40)): s += q * min(1., 10 / (1 + x)); q *= lam / (x + 1)
    return min(1., s)
def table(name, Q, seconds=20):
    """Q: list of (count words, count words + arrangement[, count with the middle reading])"""
    o = dict(n=len(Q), open_bits=sum(math.log2(q[0] / q[1]) for q in Q) / len(Q), word_bits=sum(math.log2(M / q[0]) for q in Q) / len(Q), contested=sum(q[0] > q[1] for q in Q) / len(Q))
    for N in (5000, M): o[f'N{N}'] = {k: (sum(f(q[0] - 1, N) for q in Q) / len(Q) * 100, sum(f(q[1] - 1, N) for q in Q) / len(Q) * 100) for k, f in (('R1', r1), ('R10', r10))}
    R[name] = o; a, b = o['N5000'], o[f'N{M}']; say(f'{name:34s} n {len(Q):5d}  bits from words {o["word_bits"]:5.1f}  open bits {o["open_bits"]:.2f}  some photo fits the words only {o["contested"]:.2f} | 5,000 photos: R@1 {a["R1"][0]:.1f} -> {a["R1"][1]:.1f}  R@10 {a["R10"][0]:.1f} -> {a["R10"][1]:.1f} | {M:,} photos: R@1 {b["R1"][0]:.1f} -> {b["R1"][1]:.1f}  R@10 {b["R10"][0]:.1f} -> {b["R10"][1]:.1f}')
def pick(nc, m):
    """m different nouns with m different colours, each noun seen in one colour only"""
    l = [(n, next(iter(cs))) for n, cs in nc.items() if len(cs) == 1]; rng.shuffle(l); o, used = [], set()
    for n, c in l:
        if c not in used: o.append((n, c)); used.add(c)
        if len(o) == m: return o
for m in (1, 2, 3, 4, 5, 6):
    Q = []; order = list(range(M)); rng.shuffle(order)
    for i in order:
        s = pick(photos[i], m)
        if s: Q.append((allof([('n', n) for n, _ in s] + [('c', c) for _, c in s]), allof([('p', n, c) for n, c in s])))
        if len(Q) == 6000: break
    table(f'{m} coloured objects', Q)
json.dump(R, open('out/gg/arr/vg.json', 'w'), indent=1); photos = None; cache.clear()
A = json.load(open(D + 'relationships.json')); has = collections.defaultdict(list); rel = []; name = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
for i, a in enumerate(A):
    t = {(name(r['subject']), r['predicate'].lower().strip(), name(r['object'])) for r in a['relationships']}; t = {x for x in t if all(x) and x[0] != x[2]}; rel.append(sorted(t))
    for x in {z for s, p, o in t for z in (('n', s), ('n', o), ('v', p))}: has[x].append(i)
    for s, p, o in t: has['t', s, p, o].append(i)
    for x in {('e', p, *sorted((s, o))) for s, p, o in t}: has[x].append(i)
M = len(A); del A; say('relations indexed', M); ACT = {'on', 'in', 'of', 'has', 'with', 'at', 'have', 'and', 'for', 'to', 'from', 'by', 'are', 'is', 'wearing', 'wears', 'wear', 'a', 'on a', 'in a'}
for lab, keep in (('any relation', lambda p: True), ('actions, no on/in/has/wears', lambda p: p not in ACT)):
    for k in (1, 2, 3):
        Q, Z = [], []; order = list(range(M)); rng.shuffle(order)
        for i in order:
            l = [x for x in rel[i] if keep(x[1])]
            if len(l) < k: continue
            s = rng.sample(l, k); w = allof([z for a, p, b in s for z in (('n', a), ('n', b), ('v', p))]); e = allof([('e', p, *sorted((a, b))) for a, p, b in s]); g = allof([('t', *x) for x in s]); Q.append((w, g)); Z.append((e, g))
            if len(Q) == 6000: break
        table(f'{k} x {lab}', Q); table(f'{k} x {lab}, direction only', Z)
json.dump(R, open('out/gg/arr/vg.json', 'w'), indent=1); say('VG DONE')
