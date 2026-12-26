"""Which words of the COCO test captions never reach the model, because the parse drops them?  CPU only; prints"""
import sys, os, re, json, pickle, collections; sys.path.insert(0, 'experiments/gg'); import structure as ST
D = '/cs/research/pplv/comp_bridge/qclip/data/'; st = pickle.load(open('out/gg/struct.pkl', 'rb')); df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb')); ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
ART = {'a', 'an', 'the'}; drop, n, words, lost, clean = collections.Counter(), 0, 0, 0, 0
for ss, tt in zip(st['coco5k'], map(list, df['captions'])):
    if len(ss) != len(tt): continue
    for s, t in zip(ss, tt):
        have = set(s['nouns']) | {w for m in s['mods'] for w in m} | {w for _, p, _ in s['frames'] for w in p.split()}; w = [x for x in re.sub(r'[^\w\s]', ' ', str(t).lower()).split() if x not in ART]; miss = [x for x in w if not ({x, ST.lem(x, 'n'), ST.lem(x, 'p')} & have)]; drop.update(set(miss)); n += 1; words += len(w); lost += len(miss); clean += not miss
print(f'{n} captions, {words / n:.1f} words each without articles, {lost / n:.2f} of them dropped; nothing dropped in {clean / n:.2f}'); print('share of captions that lose the word:', ' '.join(f'{w} {k / n:.3f}' for w, k in drop.most_common(60)))
