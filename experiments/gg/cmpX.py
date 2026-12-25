"""Words-first plan (reports/2026-12-25_gg_words_first_plan.md): paired, image-clustered intervals of 3-seed means.  CPU.   cmpX.py <W prefix wc|wd>"""
import json, torch, os, sys, collections
O = 'out/gg/board/'; PR = 'out/gg/probe/'; w = sys.argv[1]; base = 'gc' if w == 'wc' else 'gd'; NM = ['g2', 'gd', 'gc', w]; win = lambda d: (d > 0).float() + .5 * (d == 0).float(); R = lambda p: [f'{p}_e30d64_s{s}' for s in range(3)]
def boot(x, cl, q=.025, n=4000):
    u, inv = torch.unique(cl, return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); g = torch.Generator().manual_seed(0); b = torch.cat([(lambda r: s[r].sum(1) / c[r].sum(1))(torch.randint(len(u), (200, len(u)), generator=g)) for _ in range(n // 200)]); return x.mean().item(), b.quantile(q).item(), b.quantile(1 - q).item()
f = lambda t: '%+.3f [%+.3f, %+.3f]' % t; PAIRS = [(w, base), ('gc', 'gd'), ('gc', 'g2'), ('gd', 'g2')]
def show(name, t, cl): print(f'\n{name}  n={len(cl)}\n   ' + ' | '.join('%s %.3f (%s)' % (k, v.mean(), ' '.join('%.3f' % x for x in v.mean(1))) for k, v in t.items()) + '\n   ' + ' | '.join(f'{a}-{b} {f(boot(t[a].mean(0) - t[b].mean(0), cl))}' for a, b in PAIRS if a in t and b in t), flush=True)
A = json.load(open(PR + 'whole_gg_e30d64_s0.json')); W, Q = dict(A['W']), dict(A['Q'])
for p in ('gd', 'gc', w): B = json.load(open(f'{PR}whole_{p}_e30d64_s0.json')); assert B['img'] == A['img'] and B['pred'] == A['pred']; W.update(B['W']); Q.update(B['Q'])
P = torch.load(PR + 'data.pt', weights_only=False); art = lambda p: ' '.join(x for x in p.split() if x not in ('the', 'a', 'an')); N = collections.Counter(); key = collections.defaultdict(list)
for a, b, p, s, o, i in P['rel']: N[(art(p), s, o)] += 1; key[(i, art(p))].append((s, o))
r = torch.tensor([max(min(N[(p, s, o)], N[(p, o, s)]) / max(N[(p, s, o)], N[(p, o, s)]) for s, o in key[(i, p)]) for i, p in zip(A['img'], A['pred'])]); m = (r >= .3) & torch.tensor([p != 'on' for p in A['pred']]); cl = torch.tensor(A['img']); G = lambda k, mk: {p: torch.stack([torch.tensor(W[f'{q}|{k if p != w or k != "full" else "free_full"}'.replace('|full', '|free')])[mk] for q in R(p)]) for p in NM}
show('PRIMARY 1a direction, whole photo, reliable items (words-first: photo part)', G('free', m), cl[m]); d1 = boot(G('free', m)[w].mean(0) - G('free', m)[base].mean(0), cl[m], .0125); show('   words-first: full score', G('full', m), cl[m]); show('   true boxes, reliable', G('true', m), cl[m]); show('   whole photo, all items', G('free', m | True), cl)
print('pointer', {p: {k: round(sum(Q[q][k] for q in R(p)) / 3, 3) for k in ('p_right', 'null', 'whole')} for p in NM})
T = {q: torch.load(f'{O}text2_{q}.pt', weights_only=False) for p in NM for q in R(p)}; C = torch.load(O + 'clip16.pt', weights_only=False); ctl = lambda x: win(x['true'][None] - x['other']).mean(0); D = {}
for k in C:
    im = C[k]['img']; t = {p: torch.stack([ctl(T[q][k]) for q in R(p)]) for p in NM}; D[k] = (t, im); show(k + '  right photo beats a wrong photo', t, im); print(f'   CLIP B/16 {ctl(C[k]).mean():.3f} | ' + ' | '.join(f'{p} - CLIP {f(boot(t[p].mean(0) - ctl(C[k]), im))}' for p in NM)); show(k + '  raw', {p: torch.stack([win(T[q][k]['true']) for q in R(p)]) for p in NM}, im); print(f'   CLIP B/16 {win(C[k]["true"]).mean():.3f}')
def both(p, b, q=.025):   # mean of the two attribute controls; independent photo sets, resampled separately
    o = []
    for k in ('aro_att', 'sc_swap_atribute'):
        t, im = D[k]; x = t[p].mean(0) - t[b].mean(0); u, inv = torch.unique(im, return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); g = torch.Generator().manual_seed(1 + len(o)); j = torch.randint(len(u), (4000, len(u)), generator=g); o.append((x.mean().item(), s[j].sum(1) / c[j].sum(1)))
    z = (o[0][1] + o[1][1]) / 2; return (o[0][0] + o[1][0]) / 2, z.quantile(q).item(), z.quantile(1 - q).item()
co = {}
for p in NM:
    for q in R(p):
        for h in (f'coco_{q}', f'coco_{p}_e30d64_s0', 'coco_g1_e30d64_s0'):
            if os.path.exists(f'{O}{h}.json') and q in (j := json.load(open(f'{O}{h}.json'))): co[q] = (j[q]['alone']['rsum'], j[q]['fused']['rsum'], j[q]['w']); break
av = {p: [sum(co[q][i] for q in R(p) if q in co) / max(1, sum(q in co for q in R(p))) for i in (0, 1)] for p in NM}; print('\nCOCO5k rsum alone / with CLIP B/32', {p: [round(x, 1) for x in v] for p, v in av.items()}, co)
print('\nVERDICT words first,', w, '-', base, ': direction', f(d1), '(97.5%) | attributes', f(both(w, base, .0125)), '(97.5%) | retrieval guard', round(av[w][1] - av[base][1], 1) if av[base][1] > 0 else 'BASE NOT SCORED', '>= -2'); print('attributes mean control: gd-g2', f(both('gd', 'g2')), '| gc-g2', f(both('gc', 'g2')), '| gc-gd', f(both('gc', 'gd'))); print('CMPX DONE')
