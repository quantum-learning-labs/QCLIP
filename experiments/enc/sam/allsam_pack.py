"""Photos and detector boxes of the 530 old and the 734 items for allsam.py"""
import io, json, zipfile, torch
GG = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; meta = {int(r['image_id']): r for r in json.load(open(GG + 'data/vg/raw/image_data.json'))}; a, b = torch.load(S + 'group.pt'), torch.load(S + 'group_fresh.pt'); n, c = zipfile.ZipFile(GG + 'data/vg/natural_pairs.zip'), zipfile.ZipFile(GG + 'data/mscoco/raw/images/train2017.zip')
with zipfile.ZipFile(S + 'allsam_photos.zip', 'w') as o: [o.writestr(f'{i}.jpg', n.read(f'{i}.jpg')) for i in a['ids']]; [o.writestr(f'{i}.jpg', c.read(f"train2017/{int(meta[i]['coco_id']):012d}.jpg")) for i in b['ids'] if i not in set(a['ids'])]
torch.save(dict(ids=sorted(set(a['ids']) | set(b['ids'])), det={**b['det'], **a['det']}, sam38={i: a['sam'][i] for i in a['ids']}), S + 'allsam_in.pt'); print('PACK DONE', len(a['ids']), len(b['ids']), 'in both', len(set(a['ids']) & set(b['ids'])))
# word ids of the items, as group.py's score() makes them, so that the cluster needs no word lists
import os, sys, pickle, collections; os.environ['DEV'] = 'cpu'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ['x', S + 'regs', S + 'joint', 'x']; os.environ['ENC_FEATS'] = '/tmp/'; import ptr, gg as G
st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json'))
def N(w): w = str(w).lower().strip(); return Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w)
def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.lower().split() if w not in ('the', 'a', 'an')][:4]; return t + [-1] * (4 - len(t))
fr = lambda b, s: [b[0] / s[0], b[1] / s[1], (b[0] + b[2]) / s[0], (b[1] + b[3]) / s[1]]; out = {}
for k, P, IT in (('old', a, [x for x in json.load(open('out/gg/vgx/group_items.json')) if x['pool'] == 0 and x['i'] in set(a['ids'])]), ('new', b, json.load(open(S + 'fresh_items.json')))):
    at = {i: j for j, i in enumerate(P['ids'])}; IT = [x for x in IT if x['i'] in at]; out[k] = dict(ids=[x['i'] for x in IT], X=P['X'][[at[x['i']] for x in IT]], det=[P['det'][x['i']] for x in IT], noun=torch.tensor([[[N(x['noun']), N(f['o'])] for f in x['facts']] for x in IT]), pred=torch.tensor([[tok(f['p']) for f in x['facts']] for x in IT]), box=[torch.tensor([fr(q, x['size']) for q in [*x['men'], *(f['box'] for f in x['facts'])]]).clamp(0, 1) for x in IT]); print(k, 'items', len(IT))
torch.save(dict(nn=len(Vn), nt=len(Vt), **out), S + 'shortlist_in.pt'); print('ITEMS DONE')
