"""Who reads the arrangement better on the same questions and the same photos: BLIP base (cross-encoder fine-tuned on COCO, 224 M parameters) or our C256 (256 numbers per region)?
Questions = the one-step rearrangements of arr_blip.py (4,000 captions), photos = the right one and the other 31 candidates that fit the words best.
 right photo   share of questions where the real caption is preferred on the right photo
 other photos  the same on the other candidates (a reader that only knows language scores the same on both)
 beats         the preference is stronger on the right photo than on another candidate (.5 = nothing read from the photo)
CONTROL.  On a photo that does not match at all, BLIP prefers the odd-sounding rearranged caption, so its preference also encodes "does this photo match", which is word evidence.
 matched       the same 'beats', only against candidates whose WORD fit (BLIP's best score over all arrangements) is within 1 logit of the right photo's
  arr_who.py <seed>   -> out/gg/arr/who_s<seed>.json"""
import os, sys, json, copy, random, re, math, torch
seed = int(sys.argv[1]); sys.argv = ['dials.py', 'none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dials as X, structure as ST, arr_blip as AB
EMPTY = AB.EMPTY; G, dev = X.G, X.dev; torch.set_grad_enabled(False)


def rearrange_info(text, s, lem, rng, cap=5):
    """captions with the same words in another arrangement, one step away from the real one"""
    w = re.findall(r"[a-z0-9']+", text.lower()); pos, p = [], -1
    for x in s['nouns']:
        q = next((i for i in range(p + 1, len(w)) if lem(w[i]) == x or w[i] == x), None)
        if q is None: return []
        pos.append(q); p = q
    span, held = [], []
    for k, (q, ms) in enumerate(zip(pos, s['mods'])):
        lo = pos[k - 1] + 1 if k else 0; at = {m: next((i for i in range(q - 1, lo - 1, -1) if lem(w[i]) == m or w[i] == m), None) for m in ms}; a = q
        while a - 1 >= lo and (a - 1) in at.values(): a -= 1
        span.append((a, q)); held += [(k, m, i) for m, i in at.items() if i is not None and a <= i < q]
    fix = lambda t: ' '.join(('an' if t[i + 1][0] in 'aeiou' else 'a') if x in ('a', 'an') and i + 1 < len(t) else x for i, x in enumerate(t)); ok = lambda k: s['nouns'][k] not in EMPTY; out = []
    for k, m, i in held:
        for l in range(len(pos)):
            if l != k and ok(l) and ok(k) and s['nouns'][l] != s['nouns'][k] and m not in s['mods'][l]: t = [(x if j != i else None) for j, x in enumerate(w)]; a = span[l][0]; t = t[:a] + [w[i]] + t[a:]; out.append(('holder', fix([x for x in t if x is not None]), (k, m, l)))
    for a, pr, b in s['frames']:
        if a != b and ok(a) and ok(b) and s['nouns'][a] != s['nouns'][b] and span[a][1] < span[b][0]: (a0, a1), (b0, b1) = span[a], span[b]; out.append(('direction', fix(w[:a0] + w[b0:b1 + 1] + w[a1 + 1:b0] + w[a0:a1 + 1] + w[b1 + 1:]), (a, b)))
    seen = {fix(w)}; out = [o for o in out if not (o[1] in seen or seen.add(o[1]))]; rng.shuffle(out); return [('real', fix(w), None)] + out[:cap] if out else []


data = X.Data(['c256']); rd = data.reader('c256', seed).set(tau=.1); V = data.V; S = data.S['test']['c256']; rows, caps, texts = data.sets['test'][1:4]; ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); lem = lambda w: ST.lem(w, 'n'); rng = random.Random(0); A = [rearrange_info(t, s, lem, rng) for s, t in zip(caps, texts)]
D = torch.load('out/gg/arr/blip.pt', weights_only=False); assert all([k for k, *_ in A[c]] == D['kinds'][n] for n, c in enumerate(D['qc'].tolist())), 'other alternatives than BLIP saw'
P, N, I, B, at = [], [], [], [], []; own = D['photos'] == D['own'][:, None]; pick = torch.Generator().manual_seed(0)
for n, c in enumerate(D['qc'].tolist()):
    s = caps[c]; K = len(s['nouns'][:G.K])
    if not own[n].any(): continue
    r = int(own[n].nonzero()); fit = D['s1'][n].nan_to_num(-1e9).max(-1).values; dist = (fit - fit[r]).abs(); dist[r] = 1e9; near = dist.argsort()[:4].tolist(); oth = [j for j in torch.randperm(AB.K, generator=pick).tolist() if j != r][:4] + near
    for g, (kind, _, info) in enumerate(A[c][1:]):
        t = copy.deepcopy(s)
        if kind == 'holder':
            k, m, l = info
            if max(k, l) >= K or m not in s['mods'][k][:G.MM] or len(s['mods'][l]) >= G.MM or not V['m'](m): continue
            t['mods'][k].remove(m); t['mods'][l].append(m)
        else:
            f = next((f for f, (a, p, b) in enumerate(s['frames'][:G.FF]) if (a, b) == info), None)
            if f is None or max(info) >= K: continue
            t['frames'][f] = (info[1], s['frames'][f][1], info[0])
        for j in [r] + oth: P.append(s); N.append(t); I.append(int(D['photos'][n, j])); B.append((D['s1'][n, j, 0] - D['s1'][n, j, g + 1]).item()); at.append((float(fit[j] - fit[r]), kind == 'holder'))
m = X.margin(rd, S, G.encode_all(P, V), G.encode_all(N, V), rows[torch.tensor(I)]).view(-1, 9); b = torch.tensor(B).view(-1, 9); h = torch.tensor([x[1] for x in at]).view(-1, 9)[:, 0]; df = torch.tensor([x[0] for x in at]).view(-1, 9); torch.save(dict(c256=m, blip=b, holder=h, dfit=df), f'out/gg/arr/who_s{seed}.pt'); w = lambda x: (x > 0).float() + .5 * (x == 0).float(); R = {}; g_ = torch.Generator().manual_seed(1)
for kind, sel in (('holder', h), ('direction', ~h)):
    print(f'{kind}: {int(sel.sum())} questions'); q = {}
    for name, x in (('BLIP', b[sel]), ('C256', m[sel])):
        be = w(x[:, :1] - x[:, 1:5]).mean(1); ok = df[sel][:, 5:].abs() < 1; mt = w(x[:, :1] - x[:, 5:]); q[name] = mt[ok]; R[f'{kind}, {name}'] = dict(right_photo=w(x[:, 0]).mean().item(), other_photos=w(x[:, 1:5]).mean().item(), beats=be.mean().item(), matched_other_photos=w(x[:, 5:])[ok].mean().item(), matched_beats=mt[ok].mean().item()); print(f'   {name:5s} prefers the real caption: right photo %.3f, other candidates %.3f | right photo beats another candidate %.3f | MATCHED on word fit: prefers it on the other photo %.3f, right photo beats it %.3f' % tuple(R[f'{kind}, {name}'].values()))
    d = q['BLIP'] - q['C256']; bs = torch.stack([d[torch.randint(len(d), (len(d),), generator=g_)].mean() for _ in range(2000)]); R[f'{kind}, BLIP - C256'] = [d.mean().item(), bs.quantile(.025).item(), bs.quantile(.975).item()]; print('   matched pairs', int(ok.sum()), 'mean fit difference %+.2f' % df[sel][:, 5:][ok].mean().item(), '| matched, BLIP - C256: %+.3f [%+.3f, %+.3f]' % tuple(R[f'{kind}, BLIP - C256'])); R[f'{kind}, n'] = int(sel.sum())
json.dump(R, open(f'out/gg/arr/who_s{seed}.json', 'w'), indent=1); print('WHO DONE')
