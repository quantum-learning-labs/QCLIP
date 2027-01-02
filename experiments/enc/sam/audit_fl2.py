"""Audit 3b: 30 new rule-v2 items, true grouping vs ONE admissible alternative.  No fact boxes; the instance drawn red is random; the
alternative puts its two-fact group on the same instance as the true one (2+1), so fact counts per colour cannot separate A from B.
Leak heuristics are computed on the 30 items and on 1,000 simulated ones BEFORE anything is written.
usage: python audit_fl2.py <sealed2/in> <sealed2_items_fl2.json> <key1.json> <key2.json> <key3.json (only photo ids are read)>"""
import sys, os, io, json, random, zipfile, textwrap, collections
from PIL import Image, ImageDraw, ImageFont
S2, ITF = sys.argv[1], sys.argv[2]; AU, KD = S2 + '/audit3b', S2 + '/audit3b_key'; assert not os.path.exists(AU) and not os.path.exists(KD)
SEED = 20270104; rng = random.Random(SEED)
IT = json.load(open(ITF))['items']; Z = zipfile.ZipFile(S2 + '/sealed2_photos.zip'); have = set(Z.namelist())
ids = [{x['i'] for x in json.load(open(f))['items']} for f in sys.argv[3:6]]; SEEN = set().union(*ids)
pool = [x for x in IT if f"{x['i']}.jpg" in have and x['alts_fl2'] and x['i'] not in SEEN]
stratum = lambda x: 'two-two (T1+T3)' if x['kind_fl2'] == '22' else ('T4' if x['r1'] else 'T2')
strata = [('two-two (T1+T3)', 8), ('T4', 10), ('T2', 12)]; by = {s: [x for x in pool if stratum(x) == s] for s, _ in strata}
print('excluded photos', [len(i) for i in ids], 'pool', {s: len(v) for s, v in by.items()})
def make(x, rng):
    """-> options: [true, alternative], each [facts on instance 0, facts on instance 1] (strings, sorted), and the colour of each instance"""
    q = [f"{z['p']} {z['o']}" for z in x['facts']]; true = x['true_fl2']          # groups; true[k] belongs to one instance
    inst = [z.get('inst', 0 if k < 2 else 1) for k, z in enumerate(x['facts'])]; ti = [None, None]
    for g in true: ti[inst[g[0]]] = g
    alt = rng.choice(x['alts_fl2'])
    if x['kind_fl2'] == '21': on = alt if len(alt[0]) == len(ti[0]) else alt[::-1]
    else: on = alt if rng.random() < .5 else alt[::-1]
    red = rng.randrange(2); col = {red: 'red', 1 - red: 'cyan'}
    opt = [{col[k]: sorted(q[a] for a in o[k]) for k in (0, 1)} for o in (ti, on)]; flip = rng.random() < .5
    return dict(shown={'A': opt[flip], 'B': opt[not flip]}, right='B' if flip else 'A', alt=alt, red_instance=red)
def rules(x, m):
    who = x['who']; red = m['red_instance']; left = 0 if who[0][0] + who[0][2] / 2 <= who[1][0] + who[1][2] / 2 else 1; big = 0 if who[0][2] * who[0][3] >= who[1][2] * who[1][3] else 1
    on = lambda o, k: o['red'] if k == red else o['cyan']; T = lambda l: len(', '.join(l)); allq = sorted(m['shown']['A']['red'] + m['shown']['A']['cyan'])
    pred = lambda l: len(l) - len({s.split()[0] for s in l})
    return {'i: red has two facts': lambda n, o: len(o['red']) == 2,
            'ii: groups balanced (fact count)': lambda n, o: -abs(len(o['red']) - len(o['cyan'])),
            'ii: groups balanced (text length)': lambda n, o: -abs(T(o['red']) - T(o['cyan'])),
            'ii: longer red line': lambda n, o: T(o['red']),
            'ii: longer longest line': lambda n, o: max(T(o['red']), T(o['cyan'])),
            'iii: pick A': lambda n, o: n == 'A',
            'iii: red has alphabetically first fact': lambda n, o: allq[0] in o['red'],
            'iii: red has alphabetically last fact': lambda n, o: allq[-1] in o['red'],
            'iii: two facts on left instance': lambda n, o: len(on(o, left)) == 2,
            'iii: two facts on bigger instance': lambda n, o: len(on(o, big)) == 2,
            'extra: lines repeat a first word more': lambda n, o: pred(o['red']) + pred(o['cyan'])}
def leak(pairs):
    acc = collections.Counter()
    for x, m in pairs:
        for name, f in rules(x, m).items():
            a, b = f('A', m['shown']['A']), f('B', m['shown']['B'])
            acc[name] += .5 if a == b else float(('A' if a > b else 'B') == m['right'])
    return {k: v / len(pairs) for k, v in acc.items()}
L = []
for s, n in strata: assert len(by[s]) >= n, (s, len(by[s])); L += rng.sample(by[s], n)
rng.shuffle(L); M = [make(x, rng) for x in L]
sim = random.Random(SEED + 1); SL = [sim.choice(by[s]) for s, n in strata for _ in range(round(1000 * n / 30))]
while len(SL) < 1000: SL.append(sim.choice(by['T2']))
SM = [(x, make(x, sim)) for x in SL[:1000]]
l30, l1000 = leak(list(zip(L, M))), leak(SM)
for k in l30: print('LEAK %-42s 30: %.3f   1000: %.3f' % (k, l30[k], l1000[k]))
bad = [k for k in l1000 if not k.startswith('extra') and abs(l1000[k] - .5) > .1]; assert not bad, ('leak on 1000 simulated', bad)
os.makedirs(AU); os.makedirs(KD)
import matplotlib; P = matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans.ttf'; ft, ft2 = (ImageFont.truetype(P, s) for s in (17, 14)); key = []; cut = 0
for sh in range((len(L) + 8) // 9):
    S = Image.new('RGB', (1560, 1720), 'white'); d = ImageDraw.Draw(S)
    for k in range(9):
        t = sh * 9 + k
        if t >= len(L): break
        x, m = L[t], M[t]; p = Image.open(io.BytesIO(Z.read(f"{x['i']}.jpg"))).convert('RGB'); f = min(505 / p.size[0], 420 / p.size[1])
        p = p.resize((int(p.size[0] * f), int(p.size[1] * f))); X, Y = (k % 3) * 520 + 5, (k // 3) * 570 + 5; g = ImageDraw.Draw(p); sx, sy = p.size[0] / x['size'][0], p.size[1] / x['size'][1]
        for k_ in (0, 1):   # cyan and red outlines; draw order is instance order
            b = x['who'][k_]; c = 'red' if k_ == m['red_instance'] else 'cyan'; [g.rectangle([b[0] * sx - e, b[1] * sy - e, (b[0] + b[2]) * sx + e, (b[1] + b[3]) * sy + e], outline=c) for e in range(3)]
        d.text((X, Y), f"{t + 1}: {x['noun']}", font=ft, fill='black'); yy = Y + 22
        for n_ in 'AB':
            for c, colr, pre in (('red', 'darkred', f'{n_}  red: '), ('cyan', 'teal', '     cyan: ')):
                lines = textwrap.wrap(pre + ', '.join(m['shown'][n_][c]), 64, subsequent_indent='          ', drop_whitespace=False); cut += len(lines) > 3
                for line in lines[:3]: d.text((X, yy), line, font=ft2, fill=colr); yy += 16
        S.paste(p, (X, Y + 145))
        key.append(dict(label=t + 1, sheet=sh, i=x['i'], tier=x['tier'], stratum=stratum(x), kind=x['kind_fl2'], r1=x['r1'], n_alts=len(x['alts_fl2']), **m, facts=x['facts'], who=x['who']))
    S.save(f'{AU}/sheet_{sh}.jpg', quality=90)
assert not cut, cut
with open(AU + '/README.txt', 'x') as fh: fh.write('sealed2 label audit 3b: %d new items, numbered 1-%d on the sheets. Red / cyan boxes = the two instances. No fact boxes.\n'
    'Per item answer A, B, neither (a label is wrong / not visible) or both (both groupings true). Key stored separately: do not open it before answering.\n' % (len(L), len(L)))
with open(KD + '/key.json', 'x') as fh: json.dump(dict(seed=SEED, n=len(L), items=key), fh)
with open(S2 + '/../out/audit3b_leak.json', 'x') as fh: json.dump(dict(leak30=l30, leak1000=l1000, pool={s: len(v) for s, v in by.items()}, excluded=[len(i) for i in ids]), fh)
print('AUDIT3B DONE items', len(L), 'sheets', (len(L) + 8) // 9)
