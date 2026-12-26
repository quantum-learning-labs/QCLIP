"""Scrambled versions of every COCO caption that erase the ARRANGEMENT and nothing else: same nouns, modifiers, predicates; function words and predicates stay where they are.
  holder   every modifier goes to a random noun of the caption
  phrases  the noun phrases are placed at random in the noun slots (who is joined to whom, and in which direction)
  both     both at once: only the words are left
Each version is a word order: uint8 [captions, 8 versions, 24 words].   CPU only.   -> out/gg/arr/perm.pt"""
import os, re, sys, json, pickle, random, time, multiprocessing as mp, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import structure as ST
D = os.environ.get('QCLIP_DATA', 'data/'); W, NV, KINDS = 24, 8, ('holder', 'phrases', 'both')
EMPTY = {'it', 'they', 'them', 'there', 'us', 'we', 'you', 'he', 'she', 'him', 'i', 'that', 'which', 'who', 'what', 'one', 'other', 'each', 'this', 'these', 'those', 'something', 'someone', 'several', 'some', 'two', 'three', 'group', 'bunch', 'couple', 'pair', 'lot', 'front', 'top', 'side', 'back', 'view', 'image', 'picture', 'photo'}
toks = lambda t: re.sub(r'[^\w\s]', ' ', str(t).lower()).split()
def slots(w, s):
    """noun phrases of the caption as (modifier positions, noun position)"""
    lem = lambda x: ST.lem(x, 'n'); p, out = -1, []; lo = 0
    for x, ms in zip(s['nouns'], s['mods']):
        q = next((i for i in range(p + 1, len(w)) if lem(w[i]) == x or w[i] == x), None)
        if q is None: return None
        at = {next((i for i in range(q - 1, p, -1) if lem(w[i]) == m or w[i] == m), None) for m in ms}; a = q
        while a - 1 > p and (a - 1) in at: a -= 1
        if x not in EMPTY and q < W: out.append((list(range(a, q)), q))
        p = q
    return out
def scramble(n, sl, kind, r):
    M = [list(m) for m, _ in sl]; H = [q for _, q in sl]; k = len(sl)
    if kind == 'phrases': o = r.sample(range(k), k); M, H = [M[i] for i in o], [H[i] for i in o]
    else:
        if kind == 'both': H = r.sample(H, k)
        al = [m for x in M for m in x]; M = [[] for _ in range(k)]; r.shuffle(al); [M[r.randrange(k)].append(m) for m in al]
    out, i = [], 0
    for (m0, q0), m, h in zip(sl, M, H): lo = m0[0] if m0 else q0; out += list(range(i, lo)) + m + [h]; i = q0 + 1
    out += list(range(i, n)); return out
def work(a):
    seed, T, S = a; r = random.Random(seed); O = torch.arange(W, dtype=torch.uint8).repeat(len(T), len(KINDS), NV, 1); ok = 0
    for j, (t, s) in enumerate(zip(T, S)):
        w = toks(t); n = min(len(w), W); sl = slots(w, s) if s and s['nouns'] else None
        if not sl or (len(sl) < 2): continue
        ok += 1
        for a_, kd in enumerate(KINDS):
            for v in range(NV): o = scramble(n, sl, kd, r); assert sorted(o) == list(range(n)); O[j, a_, v, :n] = torch.tensor(o, dtype=torch.uint8)
    return O, ok
if __name__ == '__main__':
    import gg as G; D = G.D; t0 = time.time(); ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); st = pickle.load(open(G.ST, 'rb')); tr = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); imtr = torch.load(D + 'react/img_coco_train2017.pt', weights_only=False); data = {}
    S, T = [], []
    for iid, s5, raw in zip(tr['image_id'], st['train'], tr['captions']):                                                       # the order of ctrl.py rows(), captions with raw text only
        if int(iid) in excl or int(iid) not in imtr: continue
        raw = list(raw)
        if len(raw) == len(s5): S += s5; T += raw
    data['train'] = (T, S); B = torch.load('out/gg/board/bank.pt', weights_only=False); df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb'))
    def flat(rws):
        S, T = [], []
        for ss, rr, _ in rws:
            if len(rr) != len(ss): rr = [None] * len(ss)
            for s, t in zip(ss, rr):
                if t is not None: S.append(s); T.append(t)
        return T, S
    data['val'] = flat(B['val_caps']); data['test'] = flat([(st['coco5k'][i], list(df['captions'].iloc[i]), 0) for i in range(len(df))]); out = {}; torch.set_num_threads(1)
    with mp.get_context('fork').Pool(8) as pool:
        for k, (T, S) in data.items():
            ch = [(i, T[i:i + 2000], S[i:i + 2000]) for i in range(0, len(T), 2000)]; r = pool.map(work, ch, chunksize=1); out[k] = torch.cat([x for x, _ in r]); print(k, tuple(out[k].shape), 'captions with at least two noun phrases %.3f' % (sum(x for _, x in r) / len(T)), f'[{time.time() - t0:.0f}s]', flush=True)
    T, S = data['test']
    for j in random.Random(1).sample(range(len(T)), 5): w = toks(T[j])[:W]; print('  normal  ', ' '.join(w)); [print(f'  {kd:8s}', ' '.join(w[i] for i in out['test'][j, a_, 0, :len(w)].tolist())) for a_, kd in enumerate(KINDS)]
    torch.save(dict(perm=out, words={k: torch.tensor([min(len(toks(t)), W) for t in v[0]], dtype=torch.uint8) for k, v in data.items()}, kinds=KINDS), 'out/gg/arr/perm.pt'); print('WORDS DONE', f'[{time.time() - t0:.0f}s]')
