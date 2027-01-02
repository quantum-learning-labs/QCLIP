# content shortcut on 2+1 items: "choose the option whose lone fact is NOT rule-marked" (ties .5), exact average over admissible alternatives; no key read
import sys, json, collections
IT = [x for x in json.load(open(sys.argv[1]))['items'] if x['alts_fl2']]
acc = collections.defaultdict(list)
for x in IT:
    if x['kind_fl2'] != '21': continue
    g = [bool(w) for w in x['why_fl2']]; t = g[x['true_fl2'][1][0]]
    v = sum((.5 if t == g[a[1][0]] else float(g[a[1][0]])) for a in x['alts_fl2']) / len(x['alts_fl2'])
    for k in ('T4' if x['r1'] else 'T2', 'all21'): acc[k].append(v)
for k, v in sorted(acc.items()): print('LONE', k, len(v), round(sum(v) / len(v), 3))
print('LONE items 2+1 with a marked fact', sum(any(x['why_fl2']) for x in IT if x['kind_fl2'] == '21'))
