"""Same-encoder controls for the natural pairs.  C256 reads two photo encoders (B/32 crops + B/16 photo pass) and was trained on COCO captions; plain CLIP B/32 has neither.  Is its lead over CLIP structure, or those two advantages?
 Written down before the run: I expect CLIP B/16 near .67 on colours and .52 on direction, and C256's lead to shrink but stay.  If the lead over the best control is gone on both tests, "structure beats CLIP on natural pairs" is withdrawn.
   zero                    C256 seeds 0-2, CLIP B/32, CLIP B/16, both CLIPs added
   ladder <unit:reader>    readers of arr_ladder.py (whole-photo vectors of BOTH encoders, COCO captions, contrastive), 3 seeds: caption = frozen CLIP sentence encoder + trained maps, phrases / triples = sums of phrase vectors
   ladder <unit:reader> regions   the same, trained on COCO captions AND the 545,706 Visual Genome region phrases (38,997 COCO train photos) that C256 was trained on, both losses with weight 1 as in gg.py.
                           Added after the first controls, when I noticed that C256 had this text and they had not.  Expected: sentence encoder .60 -> about .65, triples .61 -> about .68, C256's lead about +.05.
   ft                      CLIP's text encoder fine-tuned on COCO captions (arr_ft.py, B/32 photo vector), seed 0
   report                  table with paired differences to C256
  -> out/gg/arr/ctl/<name>.pt (scores [photos, captions]), out/gg/arr/ctl/report.json"""
import collections, io, json, math, os, pickle, sys, time, zipfile, torch, torch.nn.functional as F
MODE, REST = sys.argv[1], sys.argv[2:]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); OUT, D = 'out/gg/arr/', '/cs/research/pplv/comp_bridge/qclip/data/'; CT = OUT + 'ctl/'; os.makedirs(CT, exist_ok=True); t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True)
import structure as ST; ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
IA, IB = json.load(open(OUT + 'pairs_items.json')), json.load(open(OUT + 'pairs_rel_items.json')); names = {**IA['names'], **IB['names']}; TESTS = {'colour': IA['swap'], 'direction': IB['items']}; photos = sorted({x[k] for q in TESTS.values() for x in q for k in 'ab'}); row = {i: k for k, i in enumerate(photos)}; caps, at = [], {}
def cap(kind, x, flip):
    if kind == 'colour': n, c = x['n'], x['c'][::-1] if flip else x['c']; t, s = f'a {c[0]} {n[0]} and a {c[1]} {n[1]}', dict(nouns=list(n), mods=[[c[0]], [c[1]]], frames=[])
    else: n, p = x['n'][::-1] if flip else x['n'], x['p']; t, s = f'a {n[0]} {p} a {n[1]}', dict(nouns=list(n), mods=[[], []], frames=[(0, ' '.join(ST.lem(w, 'p') for w in p.split()), 1)])
    if t not in at: at[t] = len(caps); caps.append((t, s))
    return at[t]
SW = {k: torch.tensor([[row[x['a']], row[x['b']], cap(k, x, False), cap(k, x, True)] for x in q]) for k, q in TESTS.items()}; text, stru = [t for t, _ in caps], [s for _, s in caps]; tell('photos', len(photos), 'captions', len(caps), {k: len(v) for k, v in SW.items()}); dev = 'cuda'
keep = lambda name, P: (torch.save(P.float().cpu(), f'{CT}{name}.pt'), tell('saved', name, tuple(P.shape)))
if MODE == 'zero':
    torch.set_grad_enabled(False); sc = open(os.path.join(here, 'arr_score.py')).read()
    for seed in (0, 1, 2):
        E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', str(seed)]; exec(compile(sc[:sc.index('n, md, _, tok, _ = data.enc')], 'score_prefix', 'exec'), E); X, G, data, rd = E['X'], E['G'], E['data'], E['rd']; aro = X.Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos]); C = G.encode_all(stru, data.V); assert (C[0][:, :2] > 0).all(), 'unknown noun'; keep(f'c256_s{seed}', X.cross(rd, data.S['test']['c256'], rows, C))
    g = F.normalize(data.glob['test'][rows].float().to(dev), dim=-1); torch.save(g.cpu(), CT + 'photo_b32.pt'); P32 = 100 * g @ X.Bo.clip_text(text).t(); keep('clip_b32', P32)
    import clip, threading; from PIL import Image; from concurrent.futures import ThreadPoolExecutor; m, pp = clip.load('ViT-B/16', device=dev); m.eval(); loc = threading.local()
    def work(i):
        if not hasattr(loc, 'z'): loc.z = zipfile.ZipFile(D + 'aro/raw/images.zip')
        return pp(Image.open(io.BytesIO(loc.z.read(names[str(i)]))))
    with ThreadPoolExecutor(8) as ex: x = list(ex.map(work, photos))
    tell('photos read', len(x)); v = torch.cat([F.normalize(m.encode_image(torch.stack(x[k:k + 256]).to(dev).half()).float(), dim=-1) for k in range(0, len(x), 256)]); t = torch.cat([F.normalize(m.encode_text(clip.tokenize(text[k:k + 512]).to(dev)).float(), dim=-1) for k in range(0, len(text), 512)]); P16 = 100 * v @ t.t(); keep('clip_b16', P16); keep('clip_b32_b16', P32 + P16)
if MODE == 'ladder':
    unit, reader = REST[0].split(':'); reg = 'regions' in REST[1:]; tag = '_reg' if reg else ''; src = open(os.path.join(here, 'arr_ladder.py')).read(); src = src[:src.index('last = None')]; old = "norm=best[1], step=best[3])"; assert src.count(old) == 1; src = src.replace(old, "norm=best[1], step=best[3], model=m)"); sys.argv = ['arr_ladder.py', '0,1,2', REST[0]]; E = {'__name__': 'ladder', '__file__': os.path.join(here, 'arr_ladder.py')}
    if reg:
        rg, sm = pickle.load(open('out/gg/reg/regions.pkl', 'rb')), iter(pickle.load(open('out/gg/reg/sample.pkl', 'rb'))); rt = []
        for i, _, b in rg:                                                                          # regions.pkl keeps the parsed phrases of sample.pkl in the same order: recover the wording
            j, p, c = next(sm)
            while (j, c) != (i, b): j, p, c = next(sm)
            rt.append(p)
        o = sorted(range(len(rg)), key=lambda k: rg[k][0]); E['RS'], E['RT'] = [rg[k][1] for k in o], [rt[k] for k in o]; ph = torch.tensor([rg[k][0] for k in o]); rim, num = torch.unique_consecutive(ph, return_counts=True); off = torch.cat([torch.zeros(1, dtype=torch.long), num.cumsum(0)[:-1]]); rim, num, off = rim.to(dev), num.to(dev), off.to(dev); tell('region phrases', len(rt), 'photos', len(rim), E['RT'][:3], E['RS'][:1])
        def region_loss(m, Z, U, lab, BS):
            r = torch.randperm(len(rim), device=dev)[:BS]; j = off[r] + (torch.rand(BS, device=dev) * num[r]).long()
            with torch.autocast('cuda', dtype=torch.bfloat16): v, t = m.img(E['GL'][rim[r]]), m.txt(Z, U['reg'][j])
            P = m.ls.exp().clamp(max=100) * v.float() @ t.float().t(); return (F.cross_entropy(P, lab) + F.cross_entropy(P.t(), lab)) / 2
        E['region_loss'] = region_loss; a, b = "(('train', trS, trT), *", "opt.zero_grad(); l.backward(); opt.step(); sch.step()"; assert src.count(a) == 1 and src.count(b) == 1; src = src.replace(a, "(('train', trS, trT), ('reg', RS, RT), *").replace(b, "l = l + region_loss(m, Z, U, lab, BS); " + b)
    exec(compile(src, 'ladder_prefix', 'exec'), E)
    aro = E['X'].Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos]); clean = E['clean']; U = [[clean(u) for u in E['units'](s, t, unit)] for t, s in caps]; voc = {}; [voc.setdefault(u, len(voc)) for us in U for u in us]; ix = torch.full((len(U), max(map(len, U))), -1, dtype=torch.int32); [ix.__setitem__((k, slice(0, len(us))), torch.tensor([voc[u] for u in us], dtype=torch.int32)) for k, us in enumerate(U)]; ix = ix.to(dev); Zc = E['ctext'](list(voc)); tell('units of the first captions', U[0], U[-1]); Z, Utr = E['build'](unit); score = []
    for s in (0, 1, 2):
        r = E['train'](Z, Utr, reader, s); m = r.pop('model'); score.append(r['rsum'])
        with torch.no_grad(): keep(f'{unit}_{reader}{tag}_s{s}', m.ls.exp().clamp(max=100) * m.img(E['inp']('test', rows)) @ m.txt(Zc, ix).t())
        tell(unit, reader, tag, 'seed', s, 'COCO5k rsum %.1f' % r['rsum'])
if MODE == 'ft':
    src = open(os.path.join(here, 'arr_ft.py')).read(); a, b = "OUT = 'out/gg/arr/'", "del m, opt, best; torch.cuda.empty_cache()"; assert src.count(a) == 1 and src.count(b) == 1; src = src.replace(a, f"OUT = '{CT}'").replace(b, "KEEP = m; del opt, best; torch.cuda.empty_cache()"); sys.argv = ['arr_ft.py', '0', 'normal']; E = {'__name__': 'ft', '__file__': os.path.join(here, 'arr_ft.py')}; exec(compile(src, 'ft_all', 'exec'), E); m = E['KEEP']; tab = E['table'](text)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): T = m.txt(E['tokens'](tab, torch.arange(len(text), device=dev), 'normal')).float(); I = m.img(torch.load(CT + 'photo_b32.pt').to(dev)).float()
    keep('finetuned_s0', 100 * I @ T.t())
if MODE == 'report':
    meta = {m['image_id']: m.get('coco_id') for m in json.load(open(D + 'vg/raw/image_data.json'))}; tr = {int(k) for k in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False)}; seen = torch.tensor([bool(meta.get(i)) and meta[i] in tr for i in photos]); win = lambda a, b: (a > b).float() + .5 * (a == b).float(); f3 = lambda t: '%.3f [%.3f, %.3f]' % tuple(t); d3 = lambda t: '%+.3f [%+.3f, %+.3f]' % tuple(t); R = {}
    M = {'C256': [f'c256_s{s}' for s in range(3)], 'CLIP B/32': ['clip_b32'], 'CLIP B/16': ['clip_b16'], 'CLIP B/32 + B/16': ['clip_b32_b16'], 'sentence encoder + maps, both encoders': [f'caption_sum_s{s}' for s in range(3)], 'phrase sum, both encoders': [f'phrases_sum_s{s}' for s in range(3)], 'triples sum, both encoders': [f'triples_sum_s{s}' for s in range(3)], 'fine-tuned sentence encoder, B/32': ['finetuned_s0'], 'sentence encoder + maps, + region text': [f'caption_sum_reg_s{s}' for s in range(3)], 'triples sum, + region text': [f'triples_sum_reg_s{s}' for s in range(3)]}
    for test, q in TESTS.items():
        a, b, x, y = SW[test].T; gs = sorted({z['g'] for z in q}); gi = torch.tensor([gs.index(z['g']) for z in q]); subsets = {'all': torch.ones(len(q), dtype=torch.bool), 'without COCO train2017': ~(seen[a] | seen[b])}; subsets['no tested fact in the training text'] = ~torch.tensor(json.load(open(OUT + 'leak.json'))[test]['items'])
        if test == 'direction': subsets.update({p: torch.tensor([z['p'] == p for z in q]) for p in ('behind', 'under')})
        def ci95(v, m, n=4000): _, g = torch.unique(gi[m], return_inverse=True); v = torch.zeros(int(g.max()) + 1).index_add_(0, g, v[m]) / torch.bincount(g); z = v[torch.randint(len(v), (n, len(v)), generator=torch.Generator().manual_seed(0))].mean(1); return [v.mean().item(), z.quantile(.025).item(), z.quantile(.975).item()]
        both = lambda P: win(P[a, x] + P[b, y], P[a, y] + P[b, x]); t2i = lambda P: (win(P[a, x], P[b, x]) + win(P[b, y], P[a, y])) / 2; V = {}
        for n, fs in M.items():
            if all(os.path.exists(f'{CT}{f}.pt') for f in fs): Ps = [torch.load(f'{CT}{f}.pt') for f in fs]; V[n] = (sum(map(both, Ps)) / len(Ps), sum(map(t2i, Ps)) / len(Ps), [ci95(both(P), subsets['all'])[0] for P in Ps])
        print(f'\n== {test}: ' + ', '.join(f'{k} {int(m.sum())}' for k, m in subsets.items()))
        for n, (u, w, each) in V.items(): R[f'{test} | {n}'] = o = dict(seeds=each, photo_for_caption=ci95(w, subsets['all']), **{f'both ways, {k}': ci95(u, m) for k, m in subsets.items()}, **{f'C256 minus this, {k}': ci95(V['C256'][0] - u, m) for k, m in subsets.items() if n != 'C256'}); print(f'{n:40s} both ways {f3(o["both ways, all"])} seeds {" ".join("%.3f" % e for e in each)} | photo for caption {o["photo_for_caption"][0]:.3f}' + ''.join(f' | {k} {f3(o["both ways, " + k])}' for k in subsets if k != 'all') + ('' if n == 'C256' else ' || C256 minus this ' + d3(o['C256 minus this, all']) + ''.join(f', {k} {d3(o["C256 minus this, " + k])}' for k in subsets if k != 'all')))
    json.dump(R, open(CT + f'report{"_" + REST[0] if REST else ""}.json', 'w'), indent=1)
print('CTL DONE', MODE, *REST)
