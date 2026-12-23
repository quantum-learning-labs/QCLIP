"""Eval-only control: swap accuracy when every item is scored against a different image (random derangement within the test set).
If accuracy is unchanged, the swap decisions do not use the image.  PYTHONPATH=. python experiments/gg/imgperm.py <run>..."""
import sys, os, json, pickle, collections, torch
sys.path.insert(0, os.path.dirname(__file__))
import gg as G
dev = 'cuda'; torch.manual_seed(0)
st = pickle.load(open(G.ST, 'rb'))
cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss:
        cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
Sev = G.sites(G.D + 'react/graphs_eval.pt', G.D + 'react/crops_eval.pt')
tests = {'svo_swap_full': ('svo-probes/processed/swap_full.pkl', 'pos_image_id', 'react/img_svo.pt'), 'aro_rel': ('aro/processed/test_rel.pkl', 'image_id', 'react/img_aro.pt'),
         'aro_att': ('aro/processed/test_att.pkl', 'image_id', 'react/img_aro.pt')}
for run in sys.argv[1:]:
    if os.path.exists(f'{run}/imgperm.json'): continue
    a = json.loads(open(f'{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False)).to(dev); m.load_state_dict(torch.load(f'{run}/best.pt', map_location=dev)); m.eval()
    res = {}
    for k, (f, col, mp) in tests.items():
        df = pickle.load(open(G.D + f, 'rb')); mm = torch.load(G.D + mp, weights_only=False)
        I = torch.tensor([int(mm[int(x)].item()) for x in df[col]])
        P, N = G.encode_all(st[k]['pos'], V), G.encode_all(st[k]['neg'], V)
        def acc(I_):
            out = []
            with torch.no_grad():
                for i in range(0, len(I_), 256):
                    u, inv = torch.unique(I_[i:i + 256], return_inverse=True); stt = m.image_state(Sev, u, dev)
                    lp = m.loglik(stt, [c[i:i + 256].to(dev) for c in P], inv.to(dev)); ln = m.loglik(stt, [c[i:i + 256].to(dev) for c in N], inv.to(dev))
                    out.append((lp > ln).float().cpu())
            return torch.cat(out).mean().item()
        u = I.unique(); sh = u[torch.randperm(len(u))]; mp_ = dict(zip(sh.tolist(), sh.roll(1).tolist()))   # cyclic: every image -> a different one
        res[k] = {'true_image': acc(I), 'other_image': acc(torch.tensor([mp_[int(x)] for x in I]))}
    json.dump(res, open(f'{run}/imgperm.json', 'w'), indent=1); print('IMGPERM', run, json.dumps(res), flush=True)
