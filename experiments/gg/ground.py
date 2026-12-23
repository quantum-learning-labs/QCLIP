"""Eval only. (1) Grounding accuracy on ARO: posterior over sites of noun 0 (ARO-Rel: the relation's subject; ARO-Att: obj1) given the
true caption and image, p(j_0 | c, i) = d log p(c|i) / d U[0, j], against ARO's annotated box of that object (used only for scoring).
Reported: detector coverage (any of the model's sites has IoU >= .5 with it), posterior mass on IoU >= .5 sites, argmax hit rate, and
null/global mass. (2) Prior-wrong / prior-neutral subsets: swap accuracy of each image arm on the items the blind (text-only) model of the
OTHER seed gets wrong, or where its margin is smallest; the blind model's own accuracy there is the control.
  PYTHONPATH=. python experiments/gg/ground.py <out.json> <run tag> <arms,...> <seeds,...> <blind tag> [nobj]
  (runs out/gg/runs/<arm><tag>_s<seed>; subsets for seed s use blind<blind tag>_s<s^1>)"""
import sys, os, json, pickle, collections, torch
sys.path.insert(0, os.path.dirname(__file__))
import gg as G

dev = 'cuda'; R = 'out/gg/runs/'
if len(sys.argv) > 6: G.NOBJ = int(sys.argv[6])
st = pickle.load(open(G.ST, 'rb'))
cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss:
        cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
def load(run):
    a = json.loads(open(f'{R}{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False)).to(dev); m.load_state_dict(torch.load(f'{R}{run}/best.pt', map_location=dev)); m.eval(); return m
Sev = G.sites(G.D + 'react/graphs_eval.pt', G.D + 'react/crops_eval.pt')
mapping = {'svo': torch.load(G.D + 'react/img_svo.pt', weights_only=False), 'aro': torch.load(G.D + 'react/img_aro.pt', weights_only=False)}
tests = {'svo_swap_full': ('svo-probes/processed/swap_full.pkl', 'pos_image_id', 'svo'), 'aro_rel': ('aro/processed/test_rel.pkl', 'image_id', 'aro'),
         'aro_att': ('aro/processed/test_att.pkl', 'image_id', 'aro')}
dfs = {k: pickle.load(open(G.D + f, 'rb')) for k, (f, _, _) in tests.items()}
IMG = {k: torch.tensor([int(mapping[mp][int(x)].item()) for x in dfs[k][c]]) for k, (_, c, mp) in tests.items()}

def ll(model, CAP, I, bs=256, post=False):
    out, posts = [], []
    for i in range(0, len(I), bs):
        u, inv = torch.unique(I[i:i + bs], return_inverse=True)
        cap = [c[i:i + bs].to(dev) for c in CAP]
        with torch.set_grad_enabled(post):
            stt = model.image_state(Sev, u, dev)
            ex = torch.zeros(cap[0].shape[0], G.K + 1, stt['phi'].shape[1], device=dev, requires_grad=post) if post else None
            l = model.loglik(stt, cap, inv.to(dev), extra=ex)
            if post: posts.append(torch.autograd.grad(l.sum(), ex)[0][:, 0].detach().cpu())
        out.append(l.detach().cpu())
    return torch.cat(out), (torch.cat(posts) if post else None)

def iou(a, b):   # a [..., 4], b [4] (x0, y0, x1, y1)
    ix = (torch.min(a[..., 2], b[2]) - torch.max(a[..., 0], b[0])).clamp(min=0) * (torch.min(a[..., 3], b[3]) - torch.max(a[..., 1], b[1])).clamp(min=0)
    return ix / ((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix)

res = {'grounding': {}, 'subsets': {}}
TAG, ARMS, SEEDS, BTAG = sys.argv[2], sys.argv[3].split(','), [int(x) for x in sys.argv[4].split(',')], sys.argv[5]
runs = {s: dict({a: f'{a}{TAG}_s{s}' for a in ARMS}, blind=f'blind{BTAG}_s{s}') for s in SEEDS}
margins = {}
for s in SEEDS:
    for arm, run in runs[s].items():
        model = load(run)
        for k in tests:
            P, N = G.encode_all(st[k]['pos'], V), G.encode_all(st[k]['neg'], V)
            want = arm != 'blind' and k.startswith('aro')
            lp, post = ll(model, P, IMG[k], post=want); ln, _ = ll(model, N, IMG[k])
            margins[(run, k)] = lp - ln
            if want:
                df = dfs[k]; gt = torch.tensor(df[['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']].values, dtype=torch.float)
                gt[:, 2:] += gt[:, :2]
                boxes = Sev['box'][IMG[k]]; valid = Sev['mask'][IMG[k]]
                io = torch.stack([iou(boxes[i], gt[i]) for i in range(len(gt))]) * valid                    # [n, NOBJ]
                hit = io >= .5
                po = post[:, 2:]
                r = {'coverage': hit.any(1).float().mean().item(), 'post_mass_hit': (po * hit).sum(1).mean().item(),
                     'argmax_hit': (hit[torch.arange(len(hit)), (post.argmax(1) - 2).clamp(min=0)] & (post.argmax(1) >= 2)).float().mean().item(),
                     'argmax_is_object': (post.argmax(1) >= 2).float().mean().item(),
                     'null_mass': post[:, 0].mean().item(), 'global_mass': post[:, 1].mean().item(),
                     'post_mass_hit_given_covered': (po * hit).sum(1)[hit.any(1)].mean().item(),
                     'chance_mass_hit_given_covered': (hit.float().sum(1) / valid.sum(1).clamp(min=1))[hit.any(1)].mean().item()}
                res['grounding'][f'{run}:{k}'] = r; print('ground', run, k, r, flush=True)
        del model; torch.cuda.empty_cache()
# subsets selected by the OTHER seed's blind model
for s in SEEDS:
    sel_blind = runs[s ^ 1]['blind']
    for k in tests:
        mb = margins[(sel_blind, k)]
        wrong = mb < 0; neutral = mb.abs() <= mb.abs().quantile(.25)
        for name, mk in (('prior_wrong', wrong), ('prior_neutral_q25', neutral)):
            row = {'n': int(mk.sum())}
            for arm, run in runs[s].items():
                row[arm] = (margins[(run, k)][mk] > 0).float().mean().item()
            res['subsets'][f's{s}:{k}:{name}'] = row; print('subset', s, k, name, row, flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
print('DONE')
