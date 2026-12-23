"""Eval-only: does the image add to the text prior on swaps? Score s_w = log p_img(c | i) + w log p_blind(c), w selected on the derived
COCO val swaps (role + modifier), and w = 0 / 1 reported. Per-item margins saved.  PYTHONPATH=. python experiments/gg/combo.py <img run> <blind run>"""
import sys, os, json, pickle, collections, torch
sys.path.insert(0, os.path.dirname(__file__))
import gg as G

dev = 'cuda'
st = pickle.load(open(G.ST, 'rb'))
cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss:
        cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
def load(run):
    global NOBJ_SET
    a = json.loads(open(f'{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    G.NOBJ = a.get('nobj', 12) if a['arm'] != 'blind' else G.NOBJ
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False)).to(dev); m.load_state_dict(torch.load(f'{run}/best.pt', map_location=dev)); m.eval(); return m
Mi, Mb = load(sys.argv[1]), load(sys.argv[2])
Str = G.sites(G.D + 'react/graphs_train.pt', G.D + 'react/crops_train.pt'); Sev = G.sites(G.D + 'react/graphs_eval.pt', G.D + 'react/crops_eval.pt')
def ll(model, S, CAP, IMG, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(IMG), bs):
            u, inv = torch.unique(IMG[i:i + bs], return_inverse=True)
            stt = model.image_state(S, u, dev)
            out.append(model.loglik(stt, [c[i:i + bs].to(dev) for c in CAP], inv.to(dev)).cpu())
    return torch.cat(out)
def margins(S, pos, neg, I):
    P, N = G.encode_all(pos, V), G.encode_all(neg, V)
    return ll(Mi, S, P, I) - ll(Mi, S, N, I), ll(Mb, S, P, I) - ll(Mb, S, N, I)
# val derived swaps
imtr = torch.load(G.D + 'react/img_coco_train2017.pt', weights_only=False)
va = pickle.load(open(G.D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
pos, neg, img = [], [], []
for iid, s5 in zip(va['image_id'], st['val']):
    for s in s5:
        if s['frames']:
            a, p, c = s['frames'][0]
            if s['nouns'][a] != s['nouns'][c]: pos.append(s); neg.append(dict(s, frames=[(c, p, a)] + list(s['frames'][1:]))); img.append(int(imtr[int(iid)].item()))
        mk = [k for k, mm in enumerate(s['mods'][:G.K]) if mm]
        if len(mk) >= 2 and s['mods'][mk[0]] != s['mods'][mk[1]]:
            q = [list(x) for x in s['mods']]; q[mk[0]], q[mk[1]] = s['mods'][mk[1]], s['mods'][mk[0]]
            pos.append(s); neg.append(dict(s, mods=q)); img.append(int(imtr[int(iid)].item()))
di, db = margins(Str, pos, neg, torch.tensor(img))
grid = [0, .25, .5, .75, 1, 1.5, 2, 3, 5, 10]
vacc = {w: ((di + w * db) > 0).float().mean().item() for w in grid}
wbest = max(grid, key=lambda w: vacc[w])
res = {'img_run': sys.argv[1], 'blind_run': sys.argv[2], 'val_acc_by_w': vacc, 'w_val': wbest}
for name, f, icol, mp in (('svo_swap_full', 'svo-probes/processed/swap_full.pkl', 'pos_image_id', 'react/img_svo.pt'), ('svo_swap95', 'svo-probes/processed/swap.pkl', 'pos_image_id', 'react/img_svo.pt'),
                          ('aro_rel', 'aro/processed/test_rel.pkl', 'image_id', 'react/img_aro.pt'), ('aro_att', 'aro/processed/test_att.pkl', 'image_id', 'react/img_aro.pt')):
    df = pickle.load(open(G.D + f, 'rb')); m = torch.load(G.D + mp, weights_only=False)
    I = torch.tensor([int(m[int(k)].item()) for k in df[icol]])
    di, db = margins(Sev, st[name]['pos'], st[name]['neg'], I)
    res[name] = {'img_only': (di > 0).float().mean().item(), 'blind_only': (db > 0).float().mean().item(),
                 'w1': ((di + db) > 0).float().mean().item(), f'w{wbest}': ((di + wbest * db) > 0).float().mean().item(),
                 'img_corr_blind': torch.corrcoef(torch.stack([di, db]))[0, 1].item()}
    print(name, res[name], flush=True)
out = f"{sys.argv[1]}/combo_{os.path.basename(sys.argv[2].rstrip('/'))}.json"
json.dump(res, open(out, 'w'), indent=1); print('COMBO', json.dumps(res))
