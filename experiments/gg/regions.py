"""Visual Genome region descriptions as positive region captions for GG.
  regions.py sample           data/vg/raw/region_descriptions.json.zip -> out/gg/reg/sample.pkl (up to 14 phrases per image) + phrases.pkl (unique normalised phrases)
  regions.py parse <k> <n>    Bobcat parse of shard k of n through modules/symbolic/text_processor.py -> out/gg/reg/diag_<k>of<n>.pkl (GPU)
  regions.py build <n>        structures -> out/gg/reg/regions.pkl: list of (REACT image row, struct, region box (x0, y0, x1, y1) as image fractions)
Images: COCO train2017 images of Visual Genome with REACT sites.  Excluded: ARO test images + COCO twins (aro_overlap_coco_ids), and every image behind the word-free
direction test (balanced.py, same split).  Phrases: 2-14 words, distinct within an image, picked at random (no filter on content)."""
import sys, os, json, pickle, random, re, collections, zipfile, time, torch
sys.path.insert(0, os.path.dirname(__file__)); D = 'data/'; O = 'out/gg/reg/'; os.makedirs(O, exist_ok=True); part = sys.argv[1]
norm = lambda s: re.sub(r'\s+', ' ', re.sub(r"[^a-z0-9' -]", ' ', s.lower())).strip()
if part == 'sample':
    meta = {int(r['image_id']): r for r in json.load(open(D + 'vg/raw/image_data.json'))}; excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json')))
    imtr = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
    rel = torch.load('out/gg/probe/data.pt', weights_only=False)['rel']; im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); ho = set(im[:len(im) // 2]); hoc = {int(meta[i]['coco_id']) for i in ho if i in meta and meta[i].get('coco_id')}     # VG holds some COCO photos twice: exclude by COCO id too
    aro = {int(i) for f in ('test_rel', 'test_att') for i in pickle.load(open(D + f'aro/processed/{f}.pkl', 'rb'))['image_id']}
    z = zipfile.ZipFile(D + 'vg/raw/region_descriptions.json.zip'); R = json.load(z.open(z.namelist()[0])); out, c, rng = [], collections.Counter(), random.Random(0)
    for r in R:
        i = int(r.get('id', r['regions'][0]['image_id'] if r['regions'] else -1)); m = meta.get(i); co = m and m.get('coco_id')
        if not co or int(co) not in imtr: c['not a COCO train image'] += 1; continue
        if i in aro or int(co) in excl: c['ARO'] += 1; continue
        if int(co) in hoc: c['direction test (COCO id)'] += 1; continue
        if i in ho: c['direction test'] += 1; continue
        c['used'] += 1; seen = {}
        for q in r['regions']:
            p = norm(q['phrase'])
            if 2 <= len(p.split()) <= 14 and q['width'] > 3 and q['height'] > 3: seen.setdefault(p, q)
        ks = sorted(seen); rng.shuffle(ks)
        for p in ks[:14]:
            q = seen[p]; W, H = m['width'], m['height']; b = [q['x'] / W, q['y'] / H, (q['x'] + q['width']) / W, (q['y'] + q['height']) / H]; out.append((imtr[int(co)], p, [min(max(v, 0.), 1.) for v in b]))
    ph = sorted({p for _, p, _ in out}); random.Random(1).shuffle(ph); pickle.dump(out, open(O + 'sample.pkl', 'wb')); pickle.dump(ph, open(O + 'phrases.pkl', 'wb'))
    print(dict(c), 'phrases', len(out), 'unique', len(ph), ph[:12])
if part == 'parse':
    from modules.symbolic.text_processor import TextProcessor; from modules.symbolic.grammar import strip_sent; from modules.symbolic.functor import tree2einsum, unify_codomain
    k, n = int(sys.argv[2]), int(sys.argv[3]); ph = pickle.load(open(O + 'phrases.pkl', 'rb'))[k::n]; lim = int(sys.argv[4]) if len(sys.argv) > 4 else len(ph); ph = ph[:lim]
    tp = TextProcessor(os.environ['BOBCAT_PATH'], 48, 'cuda'); out = {}; t0 = time.time(); bad = 0
    for i in range(0, len(ph), 2048):
        b = ph[i:i + 2048]
        for p, t in zip(b, tp.parser.sentences2trees([strip_sent(p) for p in b], suppress_exceptions=True)):
            try: out[p] = unify_codomain(tree2einsum(t._resolved().collapse_noun_phrases(), simplify=False))
            except Exception: bad += 1
        print(f'{i + len(b)}/{len(ph)} failed {bad} {time.time() - t0:.0f}s', flush=True)
    pickle.dump(out, open(O + (f'diag_{k}of{n}.pkl' if len(sys.argv) <= 4 else 'diag_smoke.pkl'), 'wb')); print('PARSE DONE', k)
if part == 'size':     # pixel size of every COCO train image, by REACT row
    z = zipfile.ZipFile(D + 'mscoco/panoptic/panoptic_annotations_trainval2017.zip') if os.path.exists(D + 'mscoco/panoptic/panoptic_annotations_trainval2017.zip') else None
    nm = [x for x in z.namelist() if x.endswith('panoptic_train2017.json')][0]; sz = {int(x['id']): (x['width'], x['height']) for x in json.load(z.open(nm))['images']}
    im = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}; n = len(torch.load(D + 'react/graphs_train.pt', weights_only=False)['obj_start']) - 1
    W = torch.ones(n, 2); miss = 0
    for c, r in im.items():
        if c in sz: W[r] = torch.tensor(sz[c], dtype=torch.float)
        else: miss += 1
    torch.save(W, O + 'imsize.pt'); print('sizes', len(im), 'missing', miss)
if part == 'build':
    import structure as S, spacy
    n = int(sys.argv[2]); dg = {}
    for k in range(n): dg.update({p: S.forward(d, p) for p, d in pickle.load(open(O + f'diag_{k}of{n}.pkl', 'rb')).items()})
    lm = json.load(open('out/gg/lemmas.json')); S.set_lemmas({}); new = {'n': set(), 'p': set()}; bad = 0
    for d in dg.values():
        try: s = S.struct(d)
        except Exception: bad += 1; continue
        new['n'].update(s['nouns']); new['n'].update(m for ms in s['mods'] for m in ms); [new['p'].update(p.split()) for _, p, _ in s['frames']]
    ad = S.build_lemmas({r: {w for w in new[r] if w not in lm[r]} for r in new}, spacy.load('en_core_web_sm', disable=['parser', 'ner'])); lm = {r: {**ad[r], **lm[r]} for r in lm}
    if S.KEEP_REL_MODS: lm['p']['left'] = 'left'
    v2 = '2' if S.KEEP_REL_MODS else ''; json.dump(lm, open(O + f'lemmas_plus{v2}.json', 'w')); S.set_lemmas(lm); st = {}
    for p, d in dg.items():
        try: s = S.struct(d)
        except Exception: continue
        if s['nouns']: st[p] = s
    out = [(i, st[p], b) for i, p, b in pickle.load(open(O + 'sample.pkl', 'rb')) if p in st]; pickle.dump(out, open(O + f'regions{v2}.pkl', 'wb'))
    fr = [f for _, s, _ in out for f in s['frames']]; print('region captions', len(out), 'images', len({x[0] for x in out}), 'struct errors', bad, 'with a frame', sum(bool(s['frames']) for _, s, _ in out), 'with a modifier', sum(any(s['mods']) for _, s, _ in out))
    def before(p, s, f):      # subject word really precedes the object word in the phrase
        w = p.split(); inv = lambda l: [i for i, x in enumerate(w) if S.lem(x) == l]; a, c = inv(s['nouns'][f[0]]), inv(s['nouns'][f[2]]); return None if len(a) != 1 or len(c) != 1 else a[0] < c[0]
    ck = [z for p, s in list(st.items())[:60000] for f in s['frames'] for z in [before(p, s, f)] if z is not None]; print('frames checked', len(ck), 'subject before object', sum(ck) / len(ck)); assert sum(ck) / len(ck) > .99
    print(collections.Counter(p for _, p, _ in fr).most_common(25)); print([(p, st[p]) for p in list(st)[:6]])
