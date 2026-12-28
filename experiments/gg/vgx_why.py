"""Post hoc: why are the controls lower than in the first test, does anybody use the size shortcut, how do the readers do on the two retrieval forms, and how much hangs on the wording of a direction?"""
import json, sys, torch, numpy as np; sys.path.insert(0, 'experiments/gg'); import vgx_report as V; from statistics import NormalDist as N
O = 'out/gg/vgx/'; I = json.load(open(O + 'items.json')); D = json.load(open(O + 'drop.json')); AX = json.load(open(O + 'aux.json')); gone = set(map(int, D['near_coco'])); C = {n: [torch.load(f'{O}cells/{f}.pt') for f in fs] for n, fs in V.RD.items()}; f3, d3 = V.f3, V.d3; S = ['C256', 'sentence encoder, fair control', 'sentence encoder + crops', 'CLIP B/32, best crop per phrase', 'who-does-what units, same training', 'CLIP B/32', 'BLIP (pre-trained on VG text)']; R = {}
def say(k, v): R[k] = v; print(k, (d3 if 'minus' in k else f3)(v))
BODY = set('man woman boy girl person people guy lady child kid baby toddler player skier surfer snowboarder skateboarder rider batter catcher pitcher umpire crowd family couple human skin face hand arm leg body foot head finger neck'.split())
old = json.load(open('out/gg/arr/pairs_items.json'))['swap']; [x.update(np=' '.join(x['n'])) for x in old]; tr = {int(k) for k in torch.load('data/react/img_coco_train2017.pt', weights_only=False)}; meta = {m['image_id']: m['coco_id'] for m in json.load(open('data/vg/raw/image_data.json'))}; T = V.Test(old); person = np.array([bool(set(x['n']) & BODY) for x in old]); free = np.array([meta[x['a']] is None and meta[x['b']] is None for x in old]); print('first test: pairs', len(old), 'with a person or body part', person.sum(), 'without any COCO photo', free.sum())
b = lambda n, t, w=0: np.stack([V.both(c[t][w]) for c in C[n]])
for lab, m in (('person or body part', person), ('objects only', ~person), ('objects only, no COCO photo', ~person & free), ('no COCO photo', free)):
    if m.sum() > 15: print(f'  first test, {lab} ({m.sum()}):', '  '.join(f'{n[:24]} {T.est(b(n, "old_colour"), m)[0]:.3f}' for n in S), '| C256 minus control', d3(T.est(b('C256', 'old_colour'), m, b(S[1], 'old_colour'))))
q = I['colour']; use = np.array([x['a'] not in gone and x['b'] not in gone and not x['mix'] for x in q]); T = V.Test(q, use); sc = np.array(AX['shortcut']); print('\nfull test, attributes, split by what the size shortcut says:')
for n in S: print(f'  {n:36s} shortcut right {T.est(b(n, "new_colour"), sc == 1)[0]:.3f}  shortcut wrong {T.est(b(n, "new_colour"), sc == 0)[0]:.3f}')
say('C256 minus control where the shortcut is wrong', T.est(b('C256', 'new_colour'), sc == 0, b(S[1], 'new_colour')))
for n in (S[1], S[2], S[5]): say(f'best crop per phrase minus {n}', T.est(b(S[3], 'new_colour'), None, b(n, 'new_colour')))
w = lambda u, v: ((u > v).float() + .5 * (u == v).float()).numpy().astype(float)
for t, Tt in (('new_colour', T), ('new_direction', V.Test(I['direction'], np.array([x['a'] not in gone and x['b'] not in gone for x in I['direction']])))):
    print('\n', t, 'the two retrieval forms')
    for n in S:
        if 'best' in n and 'dir' in t: continue
        c = [x[t][0] for x in C[n]]; print(f'  {n:36s} photo for caption {f3(Tt.est(np.stack([(w(z[:, 0], z[:, 2]) + w(z[:, 3], z[:, 1])) / 2 for z in c])))}  caption for photo {f3(Tt.est(np.stack([(w(z[:, 0], z[:, 1]) + w(z[:, 3], z[:, 2])) / 2 for z in c])))}')
    if 'dir' in t:
        for n in S[1:2] + S[4:6]: say(f'direction, converse wording: C256 minus {n}', Tt.est(b('C256', t, 1), None, b(n, t, 1))); av = lambda m: np.stack([V.both((c[t][0] + c[t][1]) / 2) for c in C[m]]); say(f'direction, both wordings averaged: C256 minus {n}', Tt.est(av('C256'), None, av(n)))
        say('direction, both wordings averaged: C256', Tt.est(av('C256'))); pp = np.array([x['p'] for x in I['direction']]); [say(f'direction, converse wording, C256, {p}', Tt.est(b('C256', t, 1), pp == p)) for p in ('behind', 'under')]
r = json.load(open(O + 'report.json')); z = lambda k, s: N().inv_cdf(r[f'colour | {k}'][s][0]); print('\nbox contrast on the probit scale: C256 minus control, none %.2f, two or more %.2f' % tuple(z('C256', s) - z(S[1], s) for s in ('no object boxed', 'two or more')), '| control none against two or more %.3f %.3f' % tuple(r[f'colour | {S[1]}'][s][0] for s in ('no object boxed', 'two or more')))
json.dump(R, open(O + 'why.json', 'w'), indent=1); print('WHY DONE')
