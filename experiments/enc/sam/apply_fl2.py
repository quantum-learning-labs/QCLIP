"""Rule v2: WordNet test cases, V1 / V2 on audits 1 + 2, freeze, apply to sealed2 and dev.  All outputs are new files (mode 'x').
usage: python apply_fl2.py <sealed2/in> <sealed2/out> <fresh2_items.json> <key1.json> <answers1.tsv> <key2.json> <answers2.tsv>"""
import sys, os, json, collections, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rule_fl2 import *
IN, OUT, DEVF, K1, A1, K2, A2 = sys.argv[1:8]; RF, WZ = IN + '/refs/relationships.json', IN + '/refs/wordnet.zip'
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def dump(obj, name):
    with open(f'{OUT}/{name}', 'x') as f: json.dump(obj, f)
    print('wrote', name, md5(f'{OUT}/{name}'), flush=True)
for f in ('rule_fl2_freeze.json', 'sealed2_items_fl2.json', 'fresh2_items_fl2.json', 'fl2_report.json'): assert not os.path.exists(f'{OUT}/{f}'), f
R = Rule(WZ); print('WordNet', R.wn.get_version(), md5(WZ))
rep = dict(wordnet_md5=md5(WZ), synsets={}, tests=[])
for N in 'man woman person zebra giraffe car bus boat train elephant horse'.split():
    syn, Q, living = R.noun(N); rep['synsets'][N] = dict(synsets=[x.name() for x in syn], living=living, n_parts=len(Q)); print('NOUN', N, 'living' if living else '', [x.name() for x in syn], 'parts', len(Q))
for N, o in (('man', 'hair'), ('car', 'windshield'), ('car', 'license plate'), ('bus', 'window'), ('zebra', 'stripes'), ('giraffe', 'spots')):
    h = R.part(N, o); rep['tests'].append([N, o, h]); print('TEST', N, '| has', o, '->', h or 'MISS')
# ---- items
def iou(a, b):
    x = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0])); y = max(0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1])); i = x*y; return i / max(1e-9, a[2]*a[3] + b[2]*b[3] - i)
nm = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
S = json.load(open(IN + '/sealed2_items.json')); DEV = json.load(open(DEVF)); PRI = S['items']
need = {x['i'] for x in PRI} | {x['i'] for x in DEV}; RELS = {}
assert md5(RF) == 'd4785e657572edb466a1d9fadbff4838'
for im in json.load(open(RF)):
    i = int(im['image_id'])
    if i in need: RELS[i] = [(nm(r['subject']), (r['subject']['x'], r['subject']['y'], r['subject']['w'], r['subject']['h']), key_of(dict(p=r['predicate'], o=nm(r['object'])))) for r in im['relationships'] if nm(r['object'])]
def labelled(x):
    lab = (set(), set())
    for n, b, f in RELS.get(x['i'], []):
        if n != x['noun']: continue
        for k in (0, 1):
            if iou(b, tuple(x['who'][k])) > .5: lab[k].add(f)
    return lab
LP = [labelled(x) for x in PRI]; LD = [labelled(x) for x in DEV]
found = [key_of(f) in l[k] for x, l in zip(PRI + DEV, LP + LD) for f, k in zip(x['facts'], inst_of(x))]
print('item facts found among own instance labels', sum(found), len(found)); assert sum(found) > .98 * len(found)
# ---- audits
byi = {x['i']: n for n, x in enumerate(PRI)}; assert len(byi) == len(PRI)
def read_audit(kf, af, by_label):
    K = json.load(open(kf))['items']; A = {int(l.split('\t')[0]): l.rstrip('\n').split('\t')[1] for l in open(af) if l.strip()}; assert len(A) == len(K); out = []
    for j, k in enumerate(K):
        x = PRI[byi[k['i']]]; assert [(f['p'], f['o']) for f in x['facts']] == [(f['p'], f['o']) for f in k['facts']]
        sh = k['shown']['A' if k['right'] == 'B' else 'B']; free = list(range(len(x['facts']))); groups = []
        for col in ('red', 'cyan'):
            gr = []
            for t in sh[col]:
                i = next(i for i in free if f"{x['facts'][i]['p']} {x['facts'][i]['o']}" == t); free.remove(i); gr.append(i)
            groups.append(gr)
        assert not free; ans = A[k['label'] if by_label else j]
        out.append(dict(n=byi[k['i']], alt=groups, ans=ans, agree=ans == k['right'], row=k['label'] if by_label else j, tier=x['tier'][:2]))
    return out
AU = {'audit1': read_audit(K1, A1, False), 'audit2': read_audit(K2, A2, True)}; assert len(AU['audit1']) == 60 and len(AU['audit2']) == 30
part = lambda g, keep: frozenset(frozenset(i for i in t if i in keep) for t in g)
def score(res, U):
    sel = []
    for u in U:
        r = res[u['n']]; keep = {i for t in r['true_fl2'] for i in t}
        if part(u['alt'], keep) in [part(a, keep) for a in r['alts_fl2']]: sel.append(u)
    c = collections.Counter('agree' if u['agree'] else u['ans'] if u['ans'] in ('both', 'neither', 'unknown') else 'opposite' for u in sel)
    return dict(n=len(sel), of=len(U), agree=c['agree'], agreement=c['agree'] / len(sel) if sel else 0., counts=dict(c), disagree_rows=[[u['row'], u['ans']] for u in sel if not u['agree']])
groups_of = lambda t: 'T1+T3' if t[:2] in ('T1', 'T3') else t[:2]
var = {}; RES = {}
for v, g in (('V1', False), ('V2', True)):
    RES[v] = [R.apply(x, l, g) for x, l in zip(PRI, LP)]
    tot, kept = collections.Counter(), collections.Counter()
    for x, r in zip(PRI, RES[v]):
        for t in (x['tier'][:2], groups_of(x['tier']), 'all'): tot[t] += 1; kept[t] += bool(r['alts_fl2'])
    sc = {k: score(RES[v], U) for k, U in AU.items()}; sc['pooled'] = score(RES[v], AU['audit1'] + [dict(u, row=f"a2:{u['row']}") for u in AU['audit2']])
    var[v] = dict(scores=sc, kept={t: [kept[t], tot[t], kept[t] / tot[t]] for t in sorted(tot)}, feasible=kept['T1+T3'] >= .7 * tot['T1+T3'] and kept['T4'] >= .7 * tot['T4'])
    print(v, 'feasible', var[v]['feasible'], 'kept', {t: round(k[2], 3) for t, k in var[v]['kept'].items()}, {k: f"{s['agree']}/{s['n']} (of {s['of']}) {s['counts']}" for k, s in sc.items()}, flush=True)
feas = [v for v in ('V1', 'V2') if var[v]['feasible']]; assert feas, 'no feasible variant'
CH = max(feas, key=lambda v: (var[v]['scores']['pooled']['agreement'], v == 'V1')); rep.update(variants=var, chosen=CH)
dump(dict(chosen=CH, garments=CH == 'V2', rule='max pooled audit-1+2 agreement s.t. kept >= .70 on T1+T3 and T4; tie: V1', frozen=time.strftime('%Y-%m-%dT%H:%M:%S'),
          rule_md5=md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_fl2.py')), wordnet_md5=md5(WZ), relationships_md5=md5(RF), variants=var,
          inputs={f: md5(f) for f in (K1, A1, K2, A2)}), 'rule_fl2_freeze.json')
G = CH == 'V2'; print('CHOSEN', CH)
# ---- apply
def counts(items, tier):
    c = collections.defaultdict(collections.Counter)
    for x in items:
        for t in (tier(x), 'all'):
            c[t]['before'] += 1; c[t]['after'] += bool(x['alts_fl2']); c[t][f"{len(x['alts_fl2'])}alt"] += 1; c[t]['merged'] += bool(x['merged_fl2']); c[t][f"kept_as_{x['kind_fl2']}"] += bool(x['alts_fl2'])
    return {t: dict(v) for t, v in sorted(c.items())}
for x, r in zip(PRI, RES[CH]): x.update(r)
for x in PRI:
    if 'alt_r1_22' in x:
        y = dict(x['alt_r1_22'], i=x['i'], noun=x['noun'], who=x['alt_r1_22'].get('who', x['who']))
        x['alt_r1_22'].update(R.apply(y, labelled(y), G))
for x, l in zip(DEV, LD): x.update(R.apply(x, l, G))
cs = counts(PRI, lambda x: x['tier'][:2]); ca = counts([x['alt_r1_22'] for x in PRI if 'alt_r1_22' in x], lambda x: 'alt_r1_22'); cd = counts(DEV, lambda x: 'dev')
dump(dict(S, items=PRI, fact_level2=dict(variant=CH, counts=cs, counts_alt_r1_22=ca, source_md5=md5(IN + '/sealed2_items.json'))), 'sealed2_items_fl2.json')
dump(DEV, 'fresh2_items_fl2.json')
# which facts the rule marks: per letter, and the most frequent (noun, object head) hit through the meronym route (to spot false positives)
why = collections.Counter(w for x in PRI for w in x['why_fl2'])
mer = collections.Counter((x['noun'], words(f['o'])[-1]) for x in PRI for f, w in zip(x['facts'], x['why_fl2']) if 'P' in w and (R.part(x['noun'], f['o']) or '').startswith('meronym'))
rep.update(counts_sealed2=cs, counts_alt_r1_22=ca, counts_dev=cd, why=dict(why), meronym_top=[[n, h, c, R.part(n, h)] for (n, h), c in mer.most_common(40)],
           own_label_found=sum(found) / len(found), dev_source_md5=md5(DEVF),
           having=sum(pn(f['p']) not in POSS and pn(f['p']).split()[:1] in (['has'], ['have'], ['having'], ['with']) for x in PRI for f in x['facts']))
dump(rep, 'fl2_report.json')
print('counts sealed2', json.dumps(cs)); print('counts alt', json.dumps(ca)); print('counts dev', json.dumps(cd)); print('why', dict(why))
for r in rep['meronym_top']: print('MER', r)
print('APPLY DONE')
