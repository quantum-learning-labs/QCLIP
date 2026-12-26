"""The natural-pairs test for DIRECTION: photo A shows 'man behind horse', photo B shows 'horse behind man' (Visual Genome labels, photos of the ARO set, no written negatives).  Words alone give exactly 1/2.
 'in front of' is turned into 'behind', and above / over / on top of into 'under', so both labels of the same fact count.  A photo that also shows the opposite is not used.
   arr_pairs_rel.py make | model | blip      -> out/gg/arr/pairs_rel_{items,model,blip}.json"""
import collections, itertools, json, math, os, pickle, random, sys, time, zipfile
MODE = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); OUT = 'out/gg/arr/'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); D = '/cs/research/pplv/comp_bridge/qclip/data/'; ZIP = D + 'aro/raw/images.zip'
FLIP = {'in front of': 'behind', 'above': 'under', 'over': 'under', 'on top of': 'under'}; SAME = {'behind': 'behind', 'under': 'under', 'below': 'under', 'beneath': 'under', 'underneath': 'under'}
ACT = {k: v for v, ks in {'looking at': ('looking at', 'watching', 'look at', 'looks at', 'staring at'), 'holding': ('holding', 'holds', 'carrying'), 'following': ('following', 'chasing'), 'facing': ('facing',), 'pulling': ('pulling',), 'pushing': ('pushing',), 'hitting': ('hitting',), 'covering': ('covering', 'covers')}.items() for k in ks}
if MODE == 'make':
    import torch, structure as ST; st = pickle.load(open('out/gg/struct.pkl', 'rb')); cn = collections.Counter(w for ss in st['train'] for s in ss for w in s['nouns']); nouns = {w for w, k in cn.most_common(2500) if k >= 20}; ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
    have = {int(k) for k in torch.load(D + 'react/img_aro.pt', weights_only=False)}; names = {int(x.split('/')[-1][:-4]): x for x in zipfile.ZipFile(ZIP).namelist() if x.lower().endswith('.jpg') and '__MACOSX' not in x}; ok = have & set(names); nm = lambda o: ST.lem((o.get('name') or (o.get('names') or [''])[0]).lower().strip(), 'n'); fact = collections.defaultdict(set); every = collections.defaultdict(set)
    for a in json.load(open(D + 'vg/raw/relationships.json')):
        i = a['image_id']
        for r in a['relationships']:
            p, x, y = r['predicate'].lower().strip(), nm(r['subject']), nm(r['object']); q = SAME.get(p) or ACT.get(p)
            if p in FLIP: x, y, q = y, x, FLIP[p]
            if q and x != y and x in nouns and y in nouns and ' ' not in x + y: every[x, q, y].add(i); i in ok and fact[x, q, y].add(i)
    for lab, f in (('all of Visual Genome', every), ('photos on disk', fact)): k = [t for t in f if (t[2], t[1], t[0]) in f and t[0] < t[2]]; print(lab, ': facts that occur both ways round', len(k), collections.Counter(t[1] for t in k).most_common(12), 'photo pairs', sum(len(f[t] - f[t[::-1]]) * len(f[t[::-1]] - f[t]) for t in k))
    rng = random.Random(0); items = []
    for t in sorted(fact):
        if t[0] < t[2] and t[::-1] in fact:
            u, v = sorted(fact[t] - fact[t[::-1]]), sorted(fact[t[::-1]] - fact[t])
            if u and v: items += [dict(g=' '.join(t), n=[t[0], t[2]], p=t[1], kind='place' if t[1] in ('behind', 'under') else 'action', a=a, b=b) for a, b in itertools.product(rng.sample(u, min(3, len(u))), rng.sample(v, min(3, len(v))))]
    json.dump(dict(items=items, names={str(i): names[i] for x in items for i in (x['a'], x['b'])}), open(OUT + 'pairs_rel_items.json', 'w')); say('items', len(items), 'descriptions', len({x['g'] for x in items}), collections.Counter(x['p'] for x in items)); [print('  ', x) for x in rng.sample(items, 8)]; sys.exit()
import torch, torch.nn.functional as F; I = json.load(open(OUT + 'pairs_rel_items.json')); J = I['items']; dev = 'cuda'; torch.set_grad_enabled(False); photos = sorted({x[k] for x in J for k in 'ab'}); row = {i: k for k, i in enumerate(photos)}; caps, at = [], {}
def cap(s, p, o):
    if (s, p, o) not in at: at[s, p, o] = len(caps); caps.append((s, p, o))
    return at[s, p, o]
sw = torch.tensor([[row[x['a']], row[x['b']], cap(x['n'][0], x['p'], x['n'][1]), cap(x['n'][1], x['p'], x['n'][0])] for x in J]); text = [f'a {s} {p} a {o}' for s, p, o in caps]; gs = sorted({x['g'] for x in J}); gi = torch.tensor([gs.index(x['g']) for x in J]); kind = {k: torch.tensor([x['kind'] == k for x in J]) for k in ('place', 'action')}; say('photos', len(photos), 'captions', len(caps), 'items', len(J), {k: int(v.sum()) for k, v in kind.items()}); a, b, x, y = sw.T
win = lambda a, b: (a > b).float() + .5 * (a == b).float(); f3 = lambda t: '%.3f [%.3f, %.3f]' % tuple(t)
def ci95(v, m, n=2000): _, g = torch.unique(gi[m], return_inverse=True); v = torch.zeros(int(g.max()) + 1).index_add_(0, g, v[m]) / torch.bincount(g); q = v[torch.randint(len(v), (n, len(v)), generator=torch.Generator().manual_seed(0))].mean(1); return [v.mean().item(), q.quantile(.025).item(), q.quantile(.975).item()]
sig = lambda P: ((P[a, x] - P[a, y]) + (P[b, y] - P[b, x])) / 2; good = lambda P: win(sig(P), torch.zeros(len(a))); t2i = lambda P: (win(P[a, x], P[b, x]) + win(P[b, y], P[a, y])) / 2; al = torch.ones(len(J), dtype=torch.bool); R = {}
def note(n, u, v=None): R[n] = {k: ci95(u, m) for k, m in (('all', al), *kind.items()) if m.any()}; R[n]['photo for caption'] = ci95(v, al) if v is not None else None; say(f'{n:32s} both ways: ' + '  '.join(f'{k} {f3(z)}' for k, z in R[n].items() if z))
if MODE == 'model':
    import structure as ST; ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); sc = open(os.path.join(here, 'arr_score.py')).read(); u, v = 0., 0.; bits, gap = [], []
    for seed in (0, 1, 2):
        E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', str(seed)]; exec(compile(sc[:sc.index('n, md, _, tok, _ = data.enc')], 'score_prefix', 'exec'), E); X, G, data, rd = E['X'], E['G'], E['data'], E['rd']; aro = X.Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos])
        C = G.encode_all([dict(nouns=[s, o], mods=[[], []], frames=[(0, ' '.join(ST.lem(w, 'p') for w in p.split()), 1)]) for s, p, o in caps], data.V); assert (C[0][:, :2] > 0).all() and (C[3][:, 0, 0] > 0).all(), 'unknown word'; P = (X.cross(rd, data.S['test']['c256'], rows, C) / math.log(2)).cpu(); note(f'C256 s{seed}', good(P), t2i(P)); u, v = u + good(P) / 3, v + t2i(P) / 3; bits.append(sig(P).mean().item()); gap.append(((P[a, x] - P[b, x] + P[a, y] - P[b, y]) / 2).abs().mean().item())
    note('C256, mean of 3 seeds', u, v); T = X.Bo.clip_text(text); P = (100 / math.log(2) * F.normalize(data.glob['test'][rows].float().to(X.dev), dim=-1) @ T.t()).cpu(); note('CLIP B/32', good(P), t2i(P)); R['C256 - CLIP'] = {k: ci95(u - good(P), m) for k, m in (('all', al), *kind.items()) if m.any()}; say('C256 - CLIP: ' + '  '.join(f'{k} %+.3f [%+.3f, %+.3f]' % tuple(z) for k, z in R['C256 - CLIP'].items())); R['bits'] = [sum(bits) / 3, sum(gap) / 3]; say('C256 bits: right direction favoured by %.2f, typical gap between two photos that both contain the words %.2f' % tuple(R['bits']))
if __name__ == '__main__':
    if MODE == 'blip':
        import multiprocessing as mp; from arr_blip import load_photo; from transformers import BlipForImageTextRetrieval, AutoTokenizer; hub = '/cs/research/pplv/comp_bridge/qclip_wt/.hf/hub/models--Salesforce--blip-itm-base-coco/snapshots/'; path = hub + os.listdir(hub)[0]; m = BlipForImageTextRetrieval.from_pretrained(path).to(dev).half().eval(); tk = AutoTokenizer.from_pretrained(path); V = torch.empty(len(photos), 577, 768, dtype=torch.half, device=dev)
        with mp.get_context('spawn').Pool(7) as pool:
            buf, k = [], 0
            for z in pool.imap(load_photo, [(ZIP, I['names'][str(i)]) for i in photos], chunksize=16):
                buf.append(torch.from_numpy(z))
                if len(buf) == 64 or k + len(buf) == len(photos): V[k:k + len(buf)] = m.vision_model(pixel_values=torch.stack(buf).to(dev)).last_hidden_state; k += len(buf); buf = []
        e = tk(text, padding=True, return_tensors='pt'); ids, am = e.input_ids.to(dev), e.attention_mask.to(dev); need = torch.unique(torch.cat([sw[:, [0, 2]], sw[:, [0, 3]], sw[:, [1, 2]], sw[:, [1, 3]]]), dim=0); P = torch.zeros(len(photos), len(caps))
        for r in need.split(512): p, c = r[:, 0].to(dev), r[:, 1].to(dev); h = m.text_encoder(input_ids=ids[c], attention_mask=am[c], encoder_hidden_states=V[p], encoder_attention_mask=torch.ones(len(r), 577, dtype=torch.long, device=dev), return_dict=True).last_hidden_state[:, 0]; z = m.itm_head(h).float(); P[r[:, 0], r[:, 1]] = (z[:, 1] - z[:, 0]).cpu()
        note('BLIP (COCO)', good(P), t2i(P))
    json.dump(R, open(f'{OUT}pairs_rel_{MODE}.json', 'w'), indent=1); print('PAIRS REL DONE')
