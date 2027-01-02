# distinct (noun, object head) marked by rule P, by route; prints those whose head is not an obvious part (hand-reading list)
import sys, json, collections; sys.path.insert(0, sys.argv[1]); from rule_fl2 import *
R = Rule(sys.argv[3]); c = collections.Counter(); route = {}
for x in json.load(open(sys.argv[2]))['items']:
    for f, w in zip(x['facts'], x['why_fl2']):
        if 'P' in w: k = (x['noun'], words(f['o'])[-1]); c[k] += 1; route[k] = R.part(x['noun'], f['o'])
h = collections.Counter(); ex = {}
for (n, o), m in c.items(): h[o] += m; ex[o] = (n, route[n, o])
print('facts marked P', sum(c.values()), 'distinct heads', len(h))
for o, m in h.most_common(): print(o, m, ex[o][0], '|', ex[o][1].split(': ', 1)[1], '|', ex[o][1].split(':')[0])
