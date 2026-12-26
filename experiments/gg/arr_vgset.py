"""How large a look-alike test can be made from Visual Genome labels alone, with no written negatives?  Two coloured objects ('red car, blue bench').
 For every description: photos with the same four words that show NEITHER pairing (every noun is labelled with another colour), and photos that show them the other way round.    CPU only; prints"""
import json, zipfile, collections, itertools, random, time, sys
t0 = time.time(); D = '/cs/research/pplv/comp_bridge/qclip/data/'; COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan', beige='tan')
A = json.load(open(D + 'vg/raw/attributes.json')); aro = {int(x.split('/')[-1][:-4]) for x in zipfile.ZipFile(D + 'aro/raw/images.zip').namelist() if x.lower().endswith('.jpg') and '__MACOSX' not in x and x.split('/')[-1][:-4].isdigit()}; meta = {x['image_id']: x.get('coco_id') for x in json.load(open(D + 'vg/raw/image_data.json'))}; print('photos', len(A), 'on disk (ARO)', len(aro & set(meta)), 'also a COCO photo', sum(v is not None for v in meta.values()), flush=True)
def test(name, keep):
    one = {}                                                    # photo -> {noun: its only colour}
    for a in A:
        if not keep(a['image_id']): continue
        nc = collections.defaultdict(set); cnt = collections.Counter()
        for o in a['attributes']:
            n = o['names'][0].lower().strip() if o.get('names') else None
            if n: cnt[n] += 1; nc[n] |= {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}
        one[a['image_id']] = {n: next(iter(c)) for n, c in nc.items() if len(c) == 1 and cnt[n] == 1}
    pairs = collections.defaultdict(lambda: collections.defaultdict(list))      # (noun, noun) -> (colour, colour) -> photos
    for i, nc in one.items():
        for n1, n2 in itertools.combinations(sorted(nc), 2):
            if nc[n1] != nc[n2]: pairs[n1, n2][nc[n1], nc[n2]].append(i)
    swaps = [(k, c, len(v), len(t[c[::-1]])) for k, t in pairs.items() for c, v in t.items() if c[::-1] in t]; ph = {i for k, t in pairs.items() for c, v in t.items() if c[::-1] in t for i in v}
    print(f'{name}: photos {len(one)}  descriptions of two coloured things with a real photo of the same words the other way round: {len(swaps)} (as unordered pairs {len(swaps) // 2}), noun pairs {len({k for k, *_ in swaps})}, photos involved {len(ph)}, photo-against-photo items {sum(a * b for _, _, a, b in swaps) // 2}  [{time.time() - t0:.0f}s]', flush=True)
    random.seed(0); [print('   e.g.', f'{c[0]} {k[0]} + {c[1]} {k[1]}  against  {c[1]} {k[0]} + {c[0]} {k[1]}: {a} and {b} photos') for k, c, a, b in random.sample(swaps, min(6, len(swaps)))]
test('all of Visual Genome', lambda i: True); test('without photos that are also in COCO', lambda i: meta.get(i) is None); test('photos on disk (ARO)', lambda i: i in aro)
