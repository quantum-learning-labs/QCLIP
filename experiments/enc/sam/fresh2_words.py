"""Word ids of the 953 items for dis_marks.py"""
import json, torch
S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'
# word ids of the items, as group.py's score() makes them, so that the cluster needs no word lists
import os, sys, pickle, collections; os.environ['DEV'] = 'cpu'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ['x', S + 'regs', S + 'joint', 'x']; os.environ['ENC_FEATS'] = '/tmp/'; import ptr, gg as G
st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json'))
def N(w): w = str(w).lower().strip(); return Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w)
def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.lower().split() if w not in ('the', 'a', 'an')][:4]; return t + [-1] * (4 - len(t))
fr = lambda b, s: [b[0] / s[0], b[1] / s[1], (b[0] + b[2]) / s[0], (b[1] + b[3]) / s[1]]; out = {}
IT = json.load(open(S + 'fresh2_items.json')); torch.save(dict(ids=[x['i'] for x in IT], noun=torch.tensor([[[N(x['noun']), N(f['o'])] for f in x['facts']] for x in IT]), pred=torch.tensor([[tok(f['p']) for f in x['facts']] for x in IT]), box=[torch.tensor([fr(q, x['size']) for q in [*x['men'], *(f['box'] for f in x['facts'])]]).clamp(0, 1) for x in IT]), S + 'fresh2_words.pt'); print('WORDS DONE', len(IT))
