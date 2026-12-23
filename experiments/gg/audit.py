"""Eval-only audit of trained GG models (no training).  audit.py povm|words|point|fuse  -> out/gg/audit2_<part>.json"""
import sys, os, json, pickle, collections, math, time, random, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
import gg as G
part = sys.argv[1]; dev = 'cuda'; R = 'out/gg/runs/'; torch.manual_seed(0); random.seed(0)
st = pickle.load(open(G.ST, 'rb'))
cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss:
        cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
def load(run):
    a = json.loads(open(f'{R}{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False)).to(dev); m.load_state_dict(torch.load(f'{R}{run}/best.pt', map_location=dev)); m.eval(); return m
out = {}
if part == 'povm':
    # head = post-selected measurement M_w = c p0 e^b (lam I + (1-lam) d |e><e|); true POVM iff S = sum M_w prop. to I.
    for run in ['gg_e30_s0', 'gg_e30_s1', 'gg_e30ng_s0', 'gg_e30d64_s0', 'ggp_e30_s0']:
        m = load(run); r = {'params': sum(p.numel() for p in m.parameters())}
        for h in 'nmt':
            E = F.normalize(getattr(m, f'E_{h}'), dim=-1).double().cpu(); w = (getattr(m, f'lp0_{h}') + getattr(m, f'b_{h}')).double().cpu().exp()
            S = m.lam * w.sum() * torch.eye(m.d, dtype=torch.double) + (1 - m.lam) * m.d * (E.t() * w) @ E
            ev = torch.linalg.eigvalsh(S)
            Gm = (E @ E.t()) ** 2; sv = torch.linalg.eigvalsh(((E[:, :, None] * E[:, None, :]).reshape(len(E), -1).t() @ (E[:, :, None] * E[:, None, :]).reshape(len(E), -1)))
            r[h] = {'eig_min': ev[0].item(), 'eig_max': ev[-1].item(), 'worst_success_prob': (ev[0] / ev[-1]).item(), 'mean_success_prob': (ev.mean() / ev[-1]).item(),
                    'operator_span_rank': int((sv > 1e-9 * sv[-1]).sum()), 'real_sym_dim': m.d * (m.d + 1) // 2}
        out[run] = r
elif part == 'words':
    # D( within-caption noun pairs || cross-caption pairs, same image ) lower-bounds I(W1;W2|image) (convexity of KL)
    top = [w for w, _ in cn.most_common(200)]; ix = {w: i for i, w in enumerate(top)}; n = len(top) + 1
    W = torch.zeros(n, n); X = torch.zeros(n, n); X2 = torch.zeros(n, n); same_w = same_x = tot = 0
    for ss in st['train']:
        cs = [[ix.get(w, n - 1) for w in s['nouns']] for s in ss if len(s['nouns']) >= 2]
        if len(cs) < 3: continue
        random.shuffle(cs)
        a, b, c = cs[0], cs[1], cs[2]
        p, q = random.sample(range(len(a)), 2); u = random.randrange(len(b)); v = random.randrange(len(c)); p2 = random.randrange(len(a))
        W[a[p], a[q]] += 1; X[a[p], b[u]] += 1; X2[a[p2], c[v]] += 1; tot += 1; same_w += a[p] == a[q] and a[p] < n - 1; same_x += a[p] == b[u] and a[p] < n - 1
    def kl(A, B, off=False, eps=.5):
        A, B = A + A.t(), B + B.t()
        if off: A = A.clone().fill_diagonal_(0); B = B.clone().fill_diagonal_(0); mk = ~torch.eye(n, dtype=torch.bool)
        else: mk = torch.ones(n, n, dtype=torch.bool)
        a = (A + eps)[mk]; b = (B + eps)[mk]; a = a / a.sum(); b = b / b.sum(); return (a * (a / b).log()).sum().item()
    def mi(A):
        A = A + A.t(); p = (A + .5) / (A + .5).sum(); m1 = p.sum(0); return (p * (p / (m1[:, None] * m1[None])).log()).sum().item()
    out = {'images': tot, 'KL_within_vs_cross': kl(W, X), 'KL_null_cross_vs_cross': kl(X, X2), 'KL_offdiag': kl(W, X, True), 'KL_null_offdiag': kl(X, X2, True),
           'same_word_within': same_w / tot, 'same_word_cross': same_x / tot, 'MI_within_total': mi(W), 'MI_cross_total(via image)': mi(X)}
elif part in ('point', 'fuse', 'point2'):
    import clip
    cl, _ = clip.load('ViT-B/32', device=dev); cl.eval()
    def text(xs):
        o = []
        with torch.no_grad():
            for i in range(0, len(xs), 512): o.append(F.normalize(cl.encode_text(clip.tokenize(xs[i:i + 512], truncate=True).to(dev)).float(), dim=-1))
        return torch.cat(o)
    Sev = G.sites(G.D + 'react/graphs_eval.pt', G.D + 'react/crops_eval.pt')
if part == 'point':
    mp = torch.load(G.D + 'react/img_aro.pt', weights_only=False)
    def iou(a, b):
        ix = (torch.min(a[..., 2], b[2]) - torch.max(a[..., 0], b[0])).clamp(min=0) * (torch.min(a[..., 3], b[3]) - torch.max(a[..., 1], b[1])).clamp(min=0)
        return ix / ((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix)
    for k, f in (('aro_rel', 'test_rel'), ('aro_att', 'test_att')):
        df = pickle.load(open(G.D + f'aro/processed/{f}.pkl', 'rb')); I = torch.tensor([int(mp[int(x)].item()) for x in df['image_id']])
        gt = torch.tensor(df[['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']].values, dtype=torch.float); gt[:, 2:] += gt[:, :2]
        val = Sev['mask'][I]; hit = (torch.stack([iou(Sev['box'][I[i]], gt[i]) for i in range(len(gt))]) * val) >= .5; cov = hit.any(1)
        nouns = [s['nouns'][0] if s['nouns'] else 'object' for s in st[k]['pos']]
        T = text([f'a photo of a {w}.' for w in nouns]).cpu(); X = F.normalize(Sev['feat'][I].float(), dim=-1)
        s = 100 * torch.einsum('nmd,nd->nm', X, T); s = s.masked_fill(~val, -1e9); po = s.softmax(-1)
        r = {'n': len(gt), 'coverage': cov.float().mean().item(), 'chance': (hit.float().sum(1) / val.sum(1).clamp(min=1))[cov].mean().item(),
             'clip_mass_given_covered': (po * hit).sum(1)[cov].mean().item(), 'clip_argmax_given_covered': hit[torch.arange(len(gt)), s.argmax(1)][cov].float().mean().item()}
        P = G.encode_all(st[k]['pos'], V)
        for run in ['gg_e30_s0', 'gg_e30ng_s0', 'gg_e30ng_s1', 'gg_e30d64_s0']:   # P(both nouns of the caption point at one site): role term is exactly 1/2 there
            m = load(run); tot = torch.zeros(3); c = 0
            with torch.no_grad():
                for i in range(0, len(I), 512):
                    u, inv = torch.unique(I[i:i + 512], return_inverse=True); stt = m.image_state(Sev, u, dev); cap = [x[i:i + 512].to(dev) for x in P]
                    M = stt['phi'].shape[1]; B = cap[0].shape[0]; base = m.loglik(stt, cap, inv.to(dev)); two = (cap[0][:, 1] >= 0); js = []
                    for a in range(M):
                        ex = torch.zeros(B, G.K + 1, M, device=dev); ex[:, :2] = G.NEG; ex[:, :2, a] = 0
                        js.append((m.loglik(stt, cap, inv.to(dev), extra=ex) - base).exp().nan_to_num(0))
                    J = torch.stack(js, 1)[two]; tot += torch.tensor([J.sum().item(), J[:, 1].sum().item(), J[:, 0].sum().item()]); c += int(two.sum())
            r['same_site:' + run] = {'any': (tot[0] / c).item(), 'whole_picture': (tot[1] / c).item(), 'null': (tot[2] / c).item()}
        out[k] = r; print(k, json.dumps(r), flush=True)
if part == 'point2':
    # true object boxes from Visual Genome: item kept iff a (subject, object) pair of VG boxes with the caption's names has exactly ARO's union box
    ims = json.load(open(G.D + 'vg/raw/attributes.json')); mp = torch.load(G.D + 'react/img_aro.pt', weights_only=False)
    need = set(); dfs = {}
    for k, f in (('aro_rel', 'test_rel'), ('aro_att', 'test_att')):
        dfs[k] = pickle.load(open(G.D + f'aro/processed/{f}.pkl', 'rb')); need |= set(int(x) for x in dfs[k]['image_id'])
    obj = {int(x['image_id']): [(set(n.lower().strip() for n in o['names']), (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])) for o in x['attributes']] for x in ims if int(x['image_id']) in need}; del ims
    def iou(a, b):
        ix = (torch.min(a[..., 2], b[..., 2]) - torch.max(a[..., 0], b[..., 0])).clamp(min=0) * (torch.min(a[..., 3], b[..., 3]) - torch.max(a[..., 1], b[..., 1])).clamp(min=0)
        return ix / ((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - ix).clamp(min=1e-6)
    for k in dfs:
        df = dfs[k]; keep, g0, g1, n0, n1 = [], [], [], [], []
        for i, row in enumerate(df.itertuples()):
            if k == 'aro_rel': a = row.primary_object_name.lower(); b = row.true_caption.lower().split(' ' + row.relation_name.lower() + ' the ')[-1].strip()
            else: a, b = row.obj1_name.lower(), row.obj2_name.lower()
            u = (row.bbox_x, row.bbox_y, row.bbox_x + row.bbox_w, row.bbox_y + row.bbox_h); O = obj.get(int(row.image_id), []); f = []
            for na, ba in O:
                if a not in na: continue
                for nb, bb in O:
                    if b in nb and ba != bb and max(abs(min(ba[0], bb[0]) - u[0]), abs(min(ba[1], bb[1]) - u[1]), abs(max(ba[2], bb[2]) - u[2]), abs(max(ba[3], bb[3]) - u[3])) <= 3: f.append((ba, bb))
            if f and len(st[k]['pos'][i]['nouns']) >= 2: keep.append(i); g0.append(f[0][0]); g1.append(f[0][1]); n0.append(a); n1.append(b)
        kp = torch.tensor(keep); I = torch.tensor([int(mp[int(x)].item()) for x in df['image_id']])[kp]; val = Sev['mask'][I]; B = Sev['box'][I]
        h = [(iou(B, torch.tensor(g, dtype=torch.float)[:, None]) * val) >= .5 for g in (g0, g1)]; cov = [x.any(1) for x in h]
        def sc(p): return {'mass|cov': [round((p[q] * h[q]).sum(1)[cov[q]].mean().item(), 3) for q in (0, 1)], 'argmax|cov': [round(h[q][torch.arange(len(kp)), p[q].argmax(1)][cov[q]].float().mean().item(), 3) for q in (0, 1)]}
        X = F.normalize(Sev['feat'][I].float(), dim=-1)
        cp = [(100 * torch.einsum('nmd,nd->nm', X, text([f'a photo of a {w}.' for w in ns]).cpu())).masked_fill(~val, -1e9).softmax(-1) for ns in (n0, n1)]
        r = {'items': len(kp), 'of': len(df), 'coverage': [round(c.float().mean().item(), 3) for c in cov], 'uniform': [round((h[q].float().sum(1) / val.sum(1).clamp(min=1))[cov[q]].mean().item(), 3) for q in (0, 1)], 'clip': sc(cp)}
        print(k, json.dumps(r), flush=True)
        P, N = G.encode_all(st[k]['pos'], V), G.encode_all(st[k]['neg'], V); P = [c[kp] for c in P]; N = [c[kp] for c in N]
        for run in sys.argv[2:] or ['gg_s0', 'gg_e30_s0', 'gg_e30_s1', 'gg_e30d64_s0', 'verb_e30_s0', 'ggp_e30_s0', 'gg_e30ng_s0', 'gg_e30ng_s1', 'ggp_e30ng_s0', 'ggp_e30ng_s1']:
            m = load(run); po, ln = [], []
            for i in range(0, len(I), 512):
                u, inv = torch.unique(I[i:i + 512], return_inverse=True); stt = m.image_state(Sev, u, dev); c = [x[i:i + 512].to(dev) for x in P]
                ex = torch.zeros(c[0].shape[0], G.K + 1, stt['phi'].shape[1], device=dev, requires_grad=True); l = m.loglik(stt, c, inv.to(dev), extra=ex)
                po.append(torch.autograd.grad(l.sum(), ex)[0][:, :2].cpu())
                with torch.no_grad(): ln.append((l - m.loglik(stt, [x[i:i + 512].to(dev) for x in N], inv.to(dev))).detach().cpu())
            po = torch.cat(po); win = torch.cat(ln) > 0; p = [po[:, q, 2:] for q in (0, 1)]
            ok = cov[0] & cov[1]; right = ((p[0] * h[0]).sum(1) > .5) & ((p[1] * h[1]).sum(1) > .5)
            r[run] = dict(sc(p), whole=[round(po[:, q, 1].mean().item(), 3) for q in (0, 1)], both_right=round(right[ok].float().mean().item(), 3), n_right=int((ok & right).sum()),
                          swap_acc_both_right=round(win[ok & right].float().mean().item(), 3), swap_acc_not=round(win[ok & ~right].float().mean().item(), 3)); print(run, json.dumps(r[run]), flush=True)
        out[k] = r
if part == 'fuse':
    df = pickle.load(open(G.D + 'mscoco/processed/validation.pkl', 'rb')); print(list(df.columns))
    mm = torch.load(G.D + 'react/img_coco_val2017.pt', weights_only=False); NI = 1000
    img = torch.tensor([int(mm[int(k)].item()) for k in df['image_id']])[:NI]
    capcol = [c for c in df.columns if 'caption' in c.lower() or 'sentence' in c.lower() or 'text' in c.lower()][0]
    caps, raw, cimg = [], [], []
    for i in range(NI):
        rr = list(df['captions'].iloc[i]); dd = list(df['captions_diagram'].iloc[i]); ss = st['coco5k'][i]
        if len(rr) == len(dd) != len(ss): rr = [t for t, d in zip(rr, dd) if d is not None]
        if len(rr) != len(ss): print('skip', i, len(rr), len(ss), len(dd)); continue
        for s, t in zip(ss, rr): caps.append(s); raw.append(t); cimg.append(i)
    cimg = torch.tensor(cimg); nC = len(caps); C = [c.to(dev) for c in G.encode_all(caps, V)]
    T = text([str(t) for t in raw]); X = F.normalize(Sev['glob'][img].float().to(dev), dim=-1); clipS = 100 * X @ T.t()
    gt = torch.zeros(NI, nC, dtype=torch.bool, device=dev); gt[cimg, torch.arange(nC)] = True; has = gt.any(1)
    def rsum(S):
        own = S[cimg.to(dev), torch.arange(nC, device=dev)]; a = (S > own[None]).sum(0).float(); b = (S > S.masked_fill(~gt, -1e30).max(1).values[:, None]).sum(1).float()[has]
        return a, b
    def rep(S, mask_img=None):
        a, b = rsum(S); return round(sum((a < k).float().mean().item() * 100 for k in (1, 5, 10)) + sum((b < k).float().mean().item() * 100 for k in (1, 5, 10)), 1)
    out['clip'] = rep(clipS); print('clip', out['clip'], flush=True)
    for run in ['gg_e30_s0', 'gg_e30ng_s0', 'gg_e30d64_s0']:
        m = load(run); L = torch.zeros(NI, nC, device=dev); t0 = time.time()
        with torch.no_grad():
            for i in range(0, NI, 20):
                stt = m.image_state(Sev, img[i:i + 20], dev); stt['T'] = m.tables(stt['phi']); ni = stt['phi'].shape[0]
                for j in range(0, nC, 1000):
                    cap = [c[j:j + 1000] for c in C]; nc = cap[0].shape[0]
                    L[i:i + ni, j:j + nc] = m.loglik(stt, [c.repeat(ni, *([1] * (c.dim() - 1))) for c in cap], torch.arange(ni, device=dev).repeat_interleave(nc)).reshape(ni, nc)
        torch.cuda.synchronize(); sec = time.time() - t0
        pmi = L - (torch.logsumexp(L, 0) - math.log(NI))[None]   # prior from the 1k pool itself (exploratory)
        out[run] = {'gg': rep(pmi), 'us_per_pair': sec / NI / nC * 1e6, 'fused': {str(w): rep(clipS + w * pmi) for w in (.1, .2, .3, .5, .75, 1., 1.5, 2.)}}
        print(run, json.dumps(out[run]), flush=True)
json.dump(out, open(f'out/gg/audit2_{part}' + ('_more' if sys.argv[2:] else '') + '.json', 'w'), indent=1); print(json.dumps(out)[:6000]); print('DONE')
