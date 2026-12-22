"""GG diagnostics for a trained run (risk-note pass criteria): (1) image information per generated word = mean PMI
log p(c|i) - log E_bank p(c|i') over val captions, divided by the caption's generated tokens (nouns + modifiers + predicate tokens);
(2) cue-removed control: SVO swap_full / ARO-Rel / ARO-Att with box geometry replaced by its dataset mean (and with crops shuffled across
sites of the same image); (3) encoder effective rank of the site states on val images (exp entropy of the covariance spectrum, CPU eigh).
  PYTHONPATH=. python experiments/gg/diag.py out/gg/runs/<run>"""
import sys, os, json, pickle, collections, math, torch
sys.path.insert(0, os.path.dirname(__file__))
import gg as G

run = sys.argv[1]; args = json.loads(open(f'{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
dev = 'cuda'; torch.manual_seed(0)
G.NOBJ = args.get('nobj', 12)
st = pickle.load(open(G.ST, 'rb'))
cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss:
        cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
model = G.GG(V, args['arm'], d=args['d'], noglobal=args.get('noglobal', False)).to(dev); model.load_state_dict(torch.load(f'{run}/best.pt', map_location=dev)); model.eval()
Str = G.sites(G.D + 'react/graphs_train.pt', G.D + 'react/crops_train.pt'); Sev = G.sites(G.D + 'react/graphs_eval.pt', G.D + 'react/crops_eval.pt')
imtr = torch.load(G.D + 'react/img_coco_train2017.pt', weights_only=False)
va = pickle.load(open(G.D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
caps, img = [], []
for iid, s5 in zip(va['image_id'], st['val']):
    for s in s5[:1]: caps.append(s); img.append(int(imtr[int(iid)].item()))
caps, img = caps[:2000], torch.tensor(img[:2000])
C = G.encode_all(caps, V)
res = {'run': run, 'arm': args['arm']}

def ll(S, CAP, IMG, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(IMG), bs):
            u, inv = torch.unique(IMG[i:i + bs], return_inverse=True)
            stt = model.image_state(S, u, dev)
            out.append(model.loglik(stt, [c[i:i + bs].to(dev) for c in CAP], inv.to(dev)).cpu())
    return torch.cat(out)

# (1) PMI per token
ntok = torch.tensor([len(s['nouns'][:G.K]) + sum(len(m[:G.MM]) for m in s['mods'][:G.K]) + sum(len(p.split()[:G.TT]) for _, p, _ in s['frames'][:G.FF]) for s in caps]).float()
lp = ll(Str, C, img)
bank = torch.randperm(len(Str['key']))[:300]
lb = torch.stack([ll(Str, C, torch.full((len(img),), int(b))) for b in bank])                       # [bank, n]
prior = torch.logsumexp(lb, 0) - math.log(len(bank))
res['pmi_per_caption'] = (lp - prior).mean().item(); res['pmi_per_token'] = ((lp - prior) / ntok).mean().item()
res['tokens_per_caption'] = ntok.mean().item()
print('pmi', res['pmi_per_caption'], res['pmi_per_token'], flush=True)

# (2) cue-removed controls on the swap tests
def swaps(S):
    out = {}
    for name, f, icol, mp in (('svo_swap_full', 'svo-probes/processed/swap_full.pkl', 'pos_image_id', 'react/img_svo.pt'),
                              ('aro_rel', 'aro/processed/test_rel.pkl', 'image_id', 'react/img_aro.pt'), ('aro_att', 'aro/processed/test_att.pkl', 'image_id', 'react/img_aro.pt')):
        df = pickle.load(open(G.D + f, 'rb')); m = torch.load(G.D + mp, weights_only=False)
        I = torch.tensor([int(m[int(k)].item()) for k in df[icol]])
        P = G.encode_all(st[name]['pos'], V); N = G.encode_all(st[name]['neg'], V)
        out[name] = (ll(S, P, I) > ll(S, N, I)).float().mean().item()
    return out
res['swaps_full'] = swaps(Sev)
Sg = dict(Sev); g = Sev['geom'].clone(); mk = Sev['mask']
mean = (g * mk[..., None]).sum((0, 1)) / mk.sum(); g[..., :5] = torch.where(mk[..., None], mean[:5], g[..., :5]); Sg['geom'] = g
res['swaps_geom_mean'] = swaps(Sg)
Sc = dict(Sev); f = Sev['feat'].clone()
for r in range(len(f)):
    n = int(mk[r].sum())
    if n > 1: f[r, :n] = f[r, torch.randperm(n)]
Sc['feat'] = f; res['swaps_crops_shuffled'] = swaps(Sc)
print('swaps', res['swaps_full'], res['swaps_geom_mean'], res['swaps_crops_shuffled'], flush=True)

# (3) encoder effective rank (site states of 2000 val images, valid object sites)
if args['arm'] != 'blind':
    with torch.no_grad():
        u = img.unique()[:2000]; stt = model.image_state(Str, u, dev)
        phi = stt['phi'][:, 2:][stt['valid'][:, 2:]].double().cpu()
    ev = torch.linalg.eigvalsh(torch.cov(phi.t())).clamp(min=0); p = ev / ev.sum()
    res['eff_rank'] = math.exp(-(p[p > 0] * p[p > 0].log()).sum().item()); res['d'] = args['d']
    print('eff rank', res['eff_rank'], flush=True)
json.dump(res, open(f'{run}/diag.json', 'w'), indent=1)
print('DIAG', json.dumps(res))
