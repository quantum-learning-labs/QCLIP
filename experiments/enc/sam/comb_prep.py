"""Data of the combined model: scale.py's region states, caption facts and VG facts of the same photos -> comb.pt (reports/2026-12-29_combined.md)"""
import os, sys, json, pickle, collections, torch
HERE = os.path.dirname(os.path.abspath(__file__)); S0 = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; T = sys.argv[1]; sys.argv = ['x', S0 + 'regs', S0 + 'joint', 'x']; sys.path.insert(0, HERE); import joint as Jn, ptr, gg as G
from weak import iou
d, c = torch.load(T + 'feat.pt'), torch.load(T + 'weak_D2.pt'); rows = d['rows'].tolist(); at = {r: i for i, r in enumerate(rows)}; st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter(); assert torch.equal(c['B'], d['B'][:, :12]) and len(c['f1']) == len(rows)
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); assert (len(Vn), len(Vt)) == (c['nn'], c['nt'])
N = lambda w: Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w); nm = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.split() if w not in ('the', 'a', 'an')][:4]; return tuple(t + [-1] * (4 - len(t)))
imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}; fv, tid, done = [[] for _ in rows], {}, set()
for im in json.load(open('data/vg/raw/relationships.json')):
    m = meta[int(im['image_id'])]; i = at.get(imtr.get(int(m['coco_id']))) if m.get('coco_id') else None
    if i is None or i in done: continue
    node, fact = [], set()
    def idx(o):
        n, b = nm(o), (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])
        for k, (q, e) in enumerate(node):
            if q == n and iou(b, e) > .5: return k
        node.append((n, b)); return len(node) - 1
    for r in im['relationships']:
        a, b = idx(r['subject']), idx(r['object']); n1, n2, t = N(nm(r['subject'])), N(nm(r['object'])), tok(r['predicate'].lower().strip())
        if a != b and n1 and n2 and max(t) > 0 and max(a, b) < 24: fact.add(tid.setdefault((n1, n2, *t), len(tid)))
    if node: done.add(i)
    fv[i] = sorted(fact)
o = torch.load(S0 + 'weak_rows.pt'); tv, ot = list(tid), [tuple(x) for x in o['triple'].tolist()]; ok = [{tv[f] for f in fv[at[r]]} == {ot[f] for f in q} for r, q in zip(o['rows'].tolist(), o['f1']) if r in at]; print('photos also in weak_rows.pt', len(ok), 'with the same facts', sum(ok) / len(ok)); assert sum(ok) / len(ok) > .99
n = len(rows) - d['held']; print('photos', n, 'with VG facts', sum(bool(q) for q in fv[:n]), 'VG facts', sum(map(len, fv[:n])), 'caption facts', sum(map(len, c['f1'][:n]))); torch.save(dict(X=d['X'], B=d['B'], V=d['V'], fc=c['f1'], tc=c['triple'], fv=fv, tv=torch.tensor(tv), ntr=n, nn=len(Vn), nt=len(Vt)), T + 'comb.pt'); print('COMB PREP DONE')
