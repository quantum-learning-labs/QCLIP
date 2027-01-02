"""Genericity table g(noun, fact) from unused VG photos, tau chosen on audit 1, fact-level restriction of sealed2 and dev (fresh2).
usage: python genericity.py <sealed2/in dir> <out dir> <relationships.json> <fresh2_items.json> <audit1 key.json> <audit1 answers.tsv> <rule.py>
All outputs are new files (mode 'x'): g_table.json, tau_freeze.json, sealed2_items_fl.json, fresh2_items_fl.json, fl_report.json"""
import sys, os, json, itertools, collections, hashlib, time, importlib.util
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from regroup_fl import ALTS, admissible, kind_of, inst_of
t0 = time.time(); IN, OUT, RF, DEVF, KEYF, ANSF, RULEF = sys.argv[1:8]; os.makedirs(OUT, exist_ok=True); A_ = 10.
def log(*a): print('[%5.0fs]' % (time.time() - t0), *a, flush=True)
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def dump(obj, name):
    with open(f'{OUT}/{name}', 'x') as f: json.dump(obj, f)
    log('wrote', name, md5(f'{OUT}/{name}'))
for f in ('g_table.json', 'tau_freeze.json', 'sealed2_items_fl.json', 'fresh2_items_fl.json', 'fl_report.json'): assert not os.path.exists(f'{OUT}/{f}'), f
# ---- builder's normalisation, verbatim (sealed2_items.py)
def iou(a,b):
    x=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0])); y=max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1])); i=x*y; return i/max(1e-9,a[2]*a[3]+b[2]*b[3]-i)
nm=lambda o:(o.get('name') or (o.get('names') or [''])[0]).lower().strip(); bx=lambda s:(s['x'],s['y'],s['w'],s['h'])
def put(L,b,q=None):
    for z in L:
        if iou(z[0],b)>.5:
            if q: z[1].append(q)
            return
    L.append([b,[q] if q else []])
def pn(p):
    w = p.lower().strip().split()
    while w and w[-1] in ('a', 'an', 'the'): w = w[:-1]
    return ' '.join(w)
def head(o):
    w = o.lower().strip().split(); return w[-1] if w else ''
key_of = lambda f: pn(f['p']) + '|' + head(f['o'])
# ---- inputs
S = json.load(open(IN + '/sealed2_items.json')); EX = json.load(open(IN + '/../out/sealed2_excluded.json')); EXC = json.load(open(IN + '/sealed2_excluded_candidate.json')); DEV = json.load(open(DEVF))
DUPS = {int(a) for a, _ in EX['within_pool_flickr_duplicates_dropped']}
EXCL = {int(i) for i in EX['vg_ids']} | {int(i) for i in EXC['vg_ids']} | DUPS | {x['i'] for x in S['items']} | {x['i'] for x in DEV}
log('excluded from the table', len(EXCL), '| relationships md5', md5(RF))
assert md5(RF) == 'd4785e657572edb466a1d9fadbff4838'
R = json.load(open(RF))
need = {x['i'] for x in S['items']} | {x['i'] for x in DEV}; RELS = {}
NF = collections.defaultdict(lambda: [0, 0]); used = 0; npairs = 0
for im in R:
    i = int(im['image_id'])
    if i in need: RELS[i] = [(nm(r['subject']), bx(r['subject']), pn(r['predicate']) + '|' + head(nm(r['object']))) for r in im['relationships'] if nm(r['object'])]
    if i in EXCL: continue
    used += 1; inst = collections.defaultdict(list)
    for r in im['relationships']:
        n, m, p = nm(r['subject']), nm(r['object']), pn(r['predicate'])
        if n and m and n != m: put(inst[n], bx(r['subject']), p + '|' + head(m))
    for n, v in inst.items():
        for (b1, q1), (b2, q2) in itertools.combinations(v, 2):
            if iou(b1, b2) >= .3: continue
            npairs += 1; s1, s2 = set(q1), set(q2)
            for f in s1 | s2:
                z = NF[n, f]; z[0] += 1; z[1] += f in s1 and f in s2
del R
Fc = collections.defaultdict(lambda: [0, 0])
for (n, f), (c, b) in NF.items(): Fc[f][0] += c; Fc[f][1] += b
G = sum(b for _, b in Fc.values()) / sum(c for c, _ in Fc.values())
M = {f: (b + A_ * G) / (c + A_) for f, (c, b) in Fc.items()}
def g_of(n, f):
    c, b = NF.get((n, f), (0, 0)); return (b + A_ * M.get(f, G)) / (c + A_)
cnts = np.array([c for c, _ in NF.values()])
stats = dict(table_photos=used, instance_pairs=npairs, entries_noun_fact=len(NF), facts=len(Fc), global_rate=G,
             n_quantiles={str(q): float(np.quantile(cnts, q)) for q in (.5, .9, .99, 1.)}, entries_n_ge_5=int((cnts >= 5).sum()), entries_n_ge_20=int((cnts >= 20).sum()))
log('table', json.dumps(stats))
dump(dict(meta=dict(a=A_, global_rate=G, relationships_md5=md5(RF), stats=stats, key='noun|predicate|object head', cols_f=['n', 'both', 'm_f'], cols_nf=['n', 'both', 'g']),
          f={f: [c, b, M[f]] for f, (c, b) in Fc.items()}, nf={n + '|' + f: [c, b, g_of(n, f)] for (n, f), (c, b) in NF.items()}), 'g_table.json')
top = {}
for noun in ('person', 'man', 'woman', 'zebra', 'giraffe'):
    top[noun] = sorted(((f, c, b, round(g_of(noun, f), 3)) for (n, f), (c, b) in NF.items() if n == noun and c >= 5), key=lambda r: -r[3])[:30]
# ---- per item: fact keys, labelled sets of the two instances, g
def prep(x):
    keys = [key_of(f) for f in x['facts']]; lab = (set(), set())
    for n, b, f in RELS.get(x['i'], []):
        if n != x['noun']: continue
        for k in (0, 1):
            if iou(b, tuple(x['who'][k])) > .5: lab[k].add(f)
    return keys, lab, inst_of(x), [g_of(x['noun'], k) for k in keys]
def adm(x, pr, gen):
    keys, lab, inst, _ = pr; return [a for a in ALTS[kind_of(x)] if admissible(a, inst, lab, keys, gen)]
PRI = S['items']; ALT = [x['alt_r1_22'] | {'i': x['i']} for x in PRI if 'alt_r1_22' in x]
PP = [prep(x) for x in PRI]; PDEV = [prep(x) for x in DEV]
# own labels must be found (check of the box matching)
found = [k in lab[i] for x, (keys, lab, inst, _) in zip(PRI + DEV, PP + PDEV) for k, i in zip(keys, inst)]
log('item facts found among their own instance labels', sum(found), 'of', len(found)); assert np.mean(found) > .98
spec = importlib.util.spec_from_file_location('rule', RULEF); rule = importlib.util.module_from_spec(spec); spec.loader.exec_module(rule)
# ---- audit 1
KEY = json.load(open(KEYF))['items']; ANS = {int(l.split('\t')[0]): l.rstrip('\n').split('\t')[1] for l in open(ANSF) if l.strip()}
assert len(ANS) == len(KEY) == 60
byi = {x['i']: n for n, x in enumerate(PRI)}; AU = []
for j, k in enumerate(KEY):
    n = byi[k['i']]; x, pr = PRI[n], PP[n]
    assert [(f['p'], f['o']) for f in x['facts']] == [(f['p'], f['o']) for f in k['facts']], j
    sh = k['shown']['A' if k['right'] == 'B' else 'B']; free = list(range(len(x['facts']))); groups = []
    for col in ('red', 'cyan'):
        gr = []
        for s in sh[col]:
            i = next(i for i in free if f"{x['facts'][i]['p']} {x['facts'][i]['o']}" == s); free.remove(i); gr.append(i)
        groups.append(sorted(gr))
    assert not free; groups.sort(key=lambda g: (-len(g), g[0]))
    assert groups in ALTS[kind_of(x)], (j, groups)
    AU.append(dict(n=n, alt=groups, agree=ANS[j] == k['right'], ans=ANS[j]))
groups_of = lambda t: ('22' if t[:2] in ('T1', 'T3') else t[:2])
def evaluate(genf):
    """genf(x, pr) -> generic flag per fact"""
    alts = [adm(x, pr, genf(x, pr)) for x, pr in zip(PRI, PP)]
    kept = collections.Counter(); tot = collections.Counter()
    for x, a in zip(PRI, alts):
        for t in {x['tier'][:2], groups_of(x['tier']), 'all'}: tot[t] += 1; kept[t] += bool(a)
    sel = [u for u in AU if u['alt'] in adm(PRI[u['n']], PP[u['n']], genf(PRI[u['n']], PP[u['n']]))]
    c = collections.Counter('agree' if u['agree'] else u['ans'] if u['ans'] in ('both', 'neither', 'unknown') else 'wrong' for u in sel)
    return dict(audit_n=len(sel), audit_agree=c['agree'], agreement=c['agree'] / len(sel) if sel else 0., audit_counts=dict(c),
                kept={t: round(kept[t] / tot[t], 4) for t in sorted(tot)}, kept_n={t: kept[t] for t in sorted(tot)}, total={t: tot[t] for t in sorted(tot)})
allg = np.array([g for pr in PP for g in pr[3]])
qs = [i / 50 for i in range(51)]; grid = []; seen = set()
for q in qs:
    tau = float(np.quantile(allg, q, method='higher'))
    if tau in seen: continue
    seen.add(tau); grid.append((q, tau))
grid.append((None, 2.))   # tau above every g: the labelled-there rule alone
curve = [dict(q=q, tau=tau, **evaluate(lambda x, pr, t=tau: [g >= t for g in pr[3]])) for q, tau in grid]
for r in curve: r['feasible'] = r['kept']['22'] >= .7 and r['kept']['T4'] >= .7
base_rule = evaluate(lambda x, pr: [bool(rule.tags(f)) for f in x['facts']])
none_rule = dict(audit_n=60, audit_agree=sum(u['agree'] for u in AU), agreement=sum(u['agree'] for u in AU) / 60)
for r in curve: log('q %s tau %.4f audit %d/%d = %.3f kept 22 %.3f T4 %.3f T2 %.3f all %.3f %s' % (r['q'], r['tau'], r['audit_agree'], r['audit_n'], r['agreement'], r['kept']['22'], r['kept']['T4'], r['kept']['T2'], r['kept']['all'], 'feasible' if r['feasible'] else ''))
log('word list R_all3 at fact level', json.dumps(base_rule))
feas = [r for r in curve if r['feasible']]; assert feas, 'no tau keeps >= 70% of both'
best = max(feas, key=lambda r: (r['agreement'], r['kept']['all'])); TAU = best['tau']
dump(dict(tau=TAU, q=best['q'], rule='fact generic iff g >= tau; grid = quantiles of g over sealed2 item facts; max audit-1 agreement s.t. kept >= .70 on 2+2 (T1+T3) and T4; tie: most kept',
          chosen=best, g_table_md5=md5(f'{OUT}/g_table.json'), audit1_key_md5=md5(KEYF), audit1_answers_md5=md5(ANSF), frozen=time.strftime('%Y-%m-%dT%H:%M:%S')), 'tau_freeze.json')
# ---- apply
def apply(x, pr):
    x['alts_fl'] = adm(x, pr, [g >= TAU for g in pr[3]]); x['g_fl'] = [round(g, 4) for g in pr[3]]; return x
def counts(items, tier):
    c = collections.defaultdict(collections.Counter)
    for x in items:
        for t in (tier(x), 'all'): c[t]['before'] += 1; c[t]['after'] += bool(x['alts_fl']); c[t][f"{len(x['alts_fl'])}alt"] += 1
    return {t: dict(v) for t, v in sorted(c.items())}
for x, pr in zip(PRI, PP): apply(x, pr)
for x in PRI:
    if 'alt_r1_22' in x: x['alt_r1_22'] = apply(x['alt_r1_22'], prep(x['alt_r1_22'] | {'i': x['i']}))
for x, pr in zip(DEV, PDEV): apply(x, pr)
cs, cd = counts(PRI, lambda x: x['tier'][:2]), counts(DEV, lambda x: '22'); ca = counts([x['alt_r1_22'] for x in PRI if 'alt_r1_22' in x], lambda x: 'alt_r1_22')
meta = dict(tau=TAU, tau_freeze_md5=md5(f'{OUT}/tau_freeze.json'), source_md5=md5(IN + '/sealed2_items.json'))
dump(dict(S, items=PRI, fact_level=dict(meta, counts=cs, counts_alt_r1_22=ca)), 'sealed2_items_fl.json')
dump(DEV, 'fresh2_items_fl.json')
rep = dict(stats=stats, top30=top, curve=curve, word_list=base_rule, no_restriction=none_rule, tau=TAU, q=best['q'], counts_sealed2=cs, counts_alt_r1_22=ca, counts_dev=cd,
           dev_source_md5=md5(DEVF), own_label_found=float(np.mean(found)),
           leak_audit1=dict(n21=sum(k['kind'] == '21' for k in KEY), wrong_option_red_has_one=sum(k['kind'] == '21' and len(k['shown']['A' if k['right'] == 'B' else 'B']['red']) == 1 for k in KEY)))
dump(rep, 'fl_report.json')
log('counts sealed2', json.dumps(cs)); log('counts dev', json.dumps(cd)); log('GENERICITY DONE tau', TAU)
