"""Stage 0 scoreboard (eval only, no training).
  board.py cache                     site tensors of the prior bank (1000 train images, same choice as gg.coco5k) and of 1000 val-holdout images
  board.py text <run|clip>...        per-item margins of every text-choice test -> out/gg/board/text_<run>.pt
  board.py coco <run|clip>...        COCO5k + val-holdout score matrices -> retrieval alone / fused with CLIP, weights chosen on val only
  board.py summary                   tables with image-clustered paired bootstrap intervals -> out/gg/board/summary.json
Fixed before running: prior-wrong = mean margin of the 4 text-only (blind_e30) seeds < 0; "different photo" = mean over 3 derangements of the test
images; PMI margin = raw margin minus the margin of log mean_bank p(c|i'); equal margins count 1/2; the CLIP control gets the same bank
calibration, and all fusion/calibration weights are picked on val-holdout rsum."""
import sys, os, json, pickle, collections, math, time, random, torch
import torch.nn.functional as F
# text2_*.pt / summary2.json: SugarCrepe and Winoground diagrams put into caption order (the text_*.pt files before 2026-12-24 read them reversed)
sys.path.insert(0, os.path.dirname(__file__))
import gg as G, structure as S
D = G.D; OUT = 'out/gg/board/'; R = 'out/gg/runs/'; dev = 'cuda'; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0); part, args = sys.argv[1], sys.argv[2:]
TEXT = ['svo_swap_full', 'aro_rel', 'aro_att', 'sc_swap_object', 'sc_swap_atribute', 'sc_replace_relation', 'sc_replace_attribute', 'sc_replace_object']

def vocab(st):
    cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss:
            cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    return {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}

def load(run, V):
    a = json.loads(open(f'{R}{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False), geo=a.get('geo', False), grid=a.get('grid', ''), topk=int(os.environ.get('TOPK', a.get('topk', 32))), names=a.get('names', 'pos'), words=a.get('words', False), proper=a.get('proper', ''), mreg=a.get('mreg', '')).to(dev); m.load_state_dict(torch.load(f'{R}{run}/best.pt', map_location=dev)); m.eval(); return m

def imgmap(f): return {int(k): int(v) for k, v in torch.load(D + 'react/' + f, weights_only=False).items()}

def items(st):
    """test -> (image rows, pos structs, neg structs, pos text, neg text)"""
    S.set_lemmas(json.load(open(f'out/gg/lemmas{G.V2}.json'))); out = {}
    svo, aro, coco = imgmap('img_svo.pt'), imgmap('img_aro.pt'), imgmap('img_coco_val2017.pt')
    for k, f, col, mp, a, b in (('svo_swap_full', 'svo-probes/processed/swap_full.pkl', 'pos_image_id', svo, 'corrected_sentence', 'swapped_sentence'),
                                ('aro_rel', 'aro/processed/test_rel.pkl', 'image_id', aro, 'true_caption', 'false_caption'),
                                ('aro_att', 'aro/processed/test_att.pkl', 'image_id', aro, 'true_caption', 'false_caption')):
        df = pickle.load(open(D + f, 'rb')); out[k] = ([mp[int(x)] for x in df[col]], st[k]['pos'], st[k]['neg'], list(df[a]), list(df[b]))
    for t in TEXT[3:]:
        df = pickle.load(open(D + f'sugarcrepe/processed/{t[3:]}.pkl', 'rb'))
        out[t] = ([coco[int(x.split('.')[0])] for x in df['filename']], [S.struct(S.forward(d, c)) for d, c in zip(df['caption_diagram'], df['caption'])], [S.struct(S.forward(d, c)) for d, c in zip(df['negative_caption_diagram'], df['negative_caption'])],
                  list(df['caption']), list(df['negative_caption']))
    return out

def wino(st):
    S.set_lemmas(json.load(open(f'out/gg/lemmas{G.V2}.json'))); df = pickle.load(open(D + 'winoground/processed/test.pkl', 'rb')); m = imgmap('img_winoground.pt')
    return dict(i0=[m[int(x)] for x in df['image_0']], i1=[m[int(x)] for x in df['image_1']], s0=[S.struct(S.forward(d, c)) for d, c in zip(df['caption_0_diagram'], df['caption_0'])],
                s1=[S.struct(S.forward(d, c)) for d, c in zip(df['caption_1_diagram'], df['caption_1'])], t0=list(df['caption_0']), t1=list(df['caption_1']))

def clip_text(xs):
    import clip
    cl, _ = clip.load('ViT-B/32', device=dev); cl.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(xs), 512): o.append(F.normalize(cl.encode_text(clip.tokenize([str(x) for x in xs[i:i + 512]], truncate=True).to(dev)).float(), dim=-1))
    return torch.cat(o)

@torch.no_grad()
def ll(m, Sx, C, I, bs=512):
    out = []
    for i in range(0, len(I), bs):
        u, inv = torch.unique(I[i:i + bs], return_inverse=True); out.append(m.loglik(m.image_state(Sx, u, dev), [c[i:i + bs].to(dev) for c in C], inv.to(dev)).cpu())
    return torch.cat(out)

_SG = {}
def site_sets(m):
    """(eval sites, bank sites) in the form the model reads: separate crops, photo-pass states, or both"""
    if not m.grid: return Sev, B
    g = m.grid if m.grid in ('crop', 'both') else 'win'
    if g == 'both' and g not in _SG: _SG[g] = G.load_sites('eval', g), G.merge_sites(torch.load(OUT + 'bank_grid.pt', weights_only=False), B)
    if g not in _SG: _SG[g] = G.load_sites('eval', g), torch.load(OUT + ('bank_crop.pt' if g == 'crop' else 'bank_grid.pt'), weights_only=False)
    return _SG[g]

@torch.no_grad()
def cross(m, Sx, rows, C, ib=20, cb=1000):
    nC = len(C[0]); out = torch.zeros(len(rows), nC, device=dev)
    for i in range(0, len(rows), ib):
        s = m.image_state(Sx, rows[i:i + ib], dev); s['T'] = m.tables(s['phi']); ni = len(s['phi'])
        for j in range(0, nC, cb):
            cap = [c[j:j + cb].to(dev) for c in C]; nc = len(cap[0])
            out[i:i + ni, j:j + nc] = m.loglik(s, [c.repeat(ni, *([1] * (c.dim() - 1))) for c in cap], torch.arange(ni, device=dev).repeat_interleave(nc)).reshape(ni, nc)
    return out
def lme(L): return torch.logsumexp(L, 0) - math.log(len(L))
def derange(I, seed):
    g = torch.Generator().manual_seed(seed); u = I.unique(); sh = u[torch.randperm(len(u), generator=g)]; mp = dict(zip(sh.tolist(), sh.roll(1).tolist()))
    return torch.tensor([mp[int(x)] for x in I])

def boot(x, cl, n=2000, seed=0):
    """image-clustered bootstrap: x [N] per-item values, cl [N] image ids -> mean, lo, hi"""
    u, inv = torch.unique(cl, return_inverse=True); s = torch.zeros(len(u), dtype=torch.double).index_add_(0, inv, x.double()); c = torch.zeros(len(u), dtype=torch.double).index_add_(0, inv, torch.ones(len(x), dtype=torch.double))
    g = torch.Generator().manual_seed(seed); b = []
    for _ in range(n // 100):
        r = torch.randint(len(u), (100, len(u)), generator=g); b.append(s[r].sum(1) / c[r].sum(1))
    b = torch.cat(b); return [round(x.double().mean().item(), 4), round(b.quantile(.025).item(), 4), round(b.quantile(.975).item(), 4)]
win = lambda d: (d > 0).float() + .5 * (d == 0).float()

if part == 'cache':
    st = pickle.load(open(G.ST, 'rb')); ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); im = torch.load(D + 'react/img_coco_train2017.pt', weights_only=False)
    tr = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); va = pickle.load(open(D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
    u = torch.tensor([int(im[int(i)]) for i in tr['image_id'] if int(i) not in ex and int(i) in im]).unique()
    bank = u[torch.randperm(len(u), generator=torch.Generator().manual_seed(0))[:1000]]
    vi = [k for k, i in enumerate(va['image_id']) if int(i) not in ex and int(i) in im][:1000]
    rows = torch.cat([bank, torch.tensor([int(im[int(va['image_id'].iloc[k])]) for k in vi])])
    full = G.sites(D + 'react/graphs_train.pt', D + 'react/crops_train.pt')
    torch.save(dict({k: full[k][rows].clone() for k in ('feat', 'geom', 'mask', 'glob', 'box')}, val_df_rows=vi, val_caps=[(st['val'][k], list(va['captions'].iloc[k]), len(va['captions_diagram'].iloc[k])) for k in vi]), OUT + 'bank.pt')
    print('bank', len(bank), 'val', len(vi), 'overlap', len(set(bank.tolist()) & set(rows[1000:].tolist())), 'DONE')

if part == 'cache_grid':   # the same 1000 + 1000 photos as bank.pt, photo-pass states
    st = None; ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); im = torch.load(D + 'react/img_coco_train2017.pt', weights_only=False); tr = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); va = pickle.load(open(D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
    u = torch.tensor([int(im[int(i)]) for i in tr['image_id'] if int(i) not in ex and int(i) in im]).unique(); bank = u[torch.randperm(len(u), generator=torch.Generator().manual_seed(0))[:1000]]; vi = [k for k, i in enumerate(va['image_id']) if int(i) not in ex and int(i) in im][:1000]
    rows = torch.cat([bank, torch.tensor([int(im[int(va['image_id'].iloc[k])]) for k in vi])]); full = G.load_sites('train', 'win'); old = torch.load(OUT + 'bank.pt', weights_only=False); assert old['val_df_rows'] == vi and torch.equal(old['mask'], full['mask'][rows])
    torch.save({k: full[k][rows].clone() for k in ('feat', 'geom', 'mask', 'glob', 'box', 'grid')}, OUT + 'bank_grid.pt'); print('BANK GRID DONE')

if part == 'cache_crop':   # the same photos, every box encoded as its own picture
    old = torch.load(OUT + 'bank.pt', weights_only=False); st = None; ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); im = torch.load(D + 'react/img_coco_train2017.pt', weights_only=False); tr = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); va = pickle.load(open(D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
    u = torch.tensor([int(im[int(i)]) for i in tr['image_id'] if int(i) not in ex and int(i) in im]).unique(); bank = u[torch.randperm(len(u), generator=torch.Generator().manual_seed(0))[:1000]]; rows = torch.cat([bank, torch.tensor([int(im[int(va['image_id'].iloc[k])]) for k in old['val_df_rows']])]); full = G.load_sites('train', 'crop'); assert torch.equal(old['mask'], full['mask'][rows])
    torch.save({k: full[k][rows].clone() for k in ('feat', 'geom', 'mask', 'glob', 'box')}, OUT + 'bank_crop.pt'); print('BANK CROP DONE')

if part in ('text', 'coco'):
    st = pickle.load(open(G.ST, 'rb')); V = vocab(st); Sev = G.sites(D + 'react/graphs_eval.pt', D + 'react/crops_eval.pt'); B = torch.load(OUT + 'bank.pt', weights_only=False); bank = torch.arange(1000)

if part == 'text':
    IT, W = items(st), wino(st)
    glob = F.normalize(Sev['glob'].float(), dim=-1).to(dev); gb = F.normalize(B['glob'][:1000].float(), dim=-1).to(dev)
    for run in args:
        if os.path.exists(f'{OUT}text2_{run}.pt'): print('have', run); continue
        t0 = time.time(); res = {}; m = None if run == 'clip' else load(run, V); blind = m is not None and m.arm == 'blind'
        Sx, Bx = (Sev, B) if m is None or blind else site_sets(m)
        def score(st_, txt):
            """-> f(I) = per-item score with images I, bank prior per caption"""
            if m is None:
                T = clip_text(txt); return (lambda I: 100 * (glob[I.to(dev)] * T).sum(-1).cpu()), lme(100 * gb @ T.t()).cpu()
            C = G.encode_all(st_, V); f = lambda I: ll(m, Sx, C, I, 128 if m.grid else 512)
            return f, (f(torch.zeros(len(st_), dtype=torch.long)) if blind else lme(cross(m, Bx, bank[:100], C, 2, 100) if m.arm == 'ggp' else cross(m, Bx, bank, C)).cpu())   # ggp: 100 bank images (memory)
        for k, (I, p, n, tp, tn) in IT.items():
            I = torch.tensor(I); fp, bp = score(p, tp); fn, bn = score(n, tn)
            o = [I if blind else derange(I, s) for s in range(1 if blind else 3)]
            res[k] = dict(img=I, true=fp(I) - fn(I), other=torch.stack([fp(j) - fn(j) for j in o]), prior=bp - bn)
        i0, i1 = torch.tensor(W['i0']), torch.tensor(W['i1']); f0, b0 = score(W['s0'], W['t0']); f1, b1 = score(W['s1'], W['t1'])
        res['wino'] = dict(s00=f0(i0), s01=f0(i1), s10=f1(i0), s11=f1(i1), b0=b0, b1=b1)     # s<caption><image>
        torch.save(res, f'{OUT}text2_{run}.pt'); print(run, {k: round(win(v['true']).mean().item(), 4) for k, v in res.items() if k != 'wino'}, f'{time.time() - t0:.0f}s', flush=True)
    print('DONE')

if part == 'coco':
    df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb')); mm = imgmap('img_coco_val2017.pt')
    def flat(rows):
        cs, tx, ci = [], [], []
        for i, (ss, rr, nd) in enumerate(rows):
            if len(rr) != len(ss): rr = [None] * len(ss)                                      # CLIP text missing: caption dropped below for every model alike
            for s, t in zip(ss, rr):
                if t is not None: cs.append(s); tx.append(t); ci.append(i)
        return cs, tx, torch.tensor(ci, device=dev)
    sets = {'val': (B, torch.arange(1000, 2000), flat(B['val_caps'])),
            'test': (Sev, torch.tensor([mm[int(k)] for k in df['image_id']]), flat([(st['coco5k'][i], list(df['captions'].iloc[i]), 0) for i in range(len(df))]))}
    def ranks(Sc, ci):
        n = len(ci); own = Sc[ci, torch.arange(n, device=dev)]; a = (Sc > own[None]).sum(0) + .5 * ((Sc == own[None]).sum(0) - 1)
        best = torch.full((len(Sc),), -1e30, device=dev).scatter_reduce_(0, ci, own, 'amax'); has = best > -1e29
        return a, (Sc > best[:, None]).sum(1).float()[has]
    def rec(Sc, ci, S2=None):
        """t2i ranks from Sc, i2t ranks from S2 (default the same matrix)"""
        a = ranks(Sc, ci)[0]; b = ranks(Sc if S2 is None else S2, ci)[1]; r = [(x < k).float().mean().item() * 100 for x in (a, b) for k in (1, 5, 10)]; return dict(R=[round(x, 1) for x in r], rsum=round(sum(r), 1))
    def save_ranks(run, ci, **pairs):
        """rank of the right answer for every query of the test set -> ranks_<run>.pt {alone | fused: (t2i [captions], i2t [photos with captions]), t2i_photo, i2t_photo}; an existing file is kept"""
        if os.path.exists(f'{OUT}ranks_{run}.pt'): return
        r = {k: (ranks(t, ci)[0].cpu(), ranks(i, ci)[1].cpu()) for k, (t, i) in pairs.items()}
        torch.save(dict(r, t2i_photo=ci.cpu(), i2t_photo=ci.unique().cpu()), f'{OUT}ranks_{run}.pt')
    CL = {}
    for s, (Sx, rows, (cs, tx, ci)) in sets.items():
        T = clip_text(tx); X = F.normalize(Sx['glob'][rows].float(), dim=-1).to(dev); gb = F.normalize(B['glob'][:1000].float(), dim=-1).to(dev)
        CL[s] = (100 * X @ T.t(), 100 * gb @ T.t()); print(s, len(rows), len(cs), flush=True)
    grid = [(b, t) for b in (0, .25, .5, .75, 1.) for t in (.25, 1., 4.)]
    def cal(s, k): return CL[s][0] - k[0] * (torch.logsumexp(CL[s][1] * k[1], 0) - math.log(1000))[None] / k[1]
    #                                                                              # CLIP control: subtract beta * softmax-pooled bank score
    cv = {k: rec(cal('val', k), sets['val'][2][2])['rsum'] for k in grid}; kb = max(cv, key=cv.get)
    out = {'clip': rec(CL['test'][0], sets['test'][2][2]), 'clip_cal': dict(rec(cal('test', kb), sets['test'][2][2]), beta_t=kb, val=cv[kb], val_raw=rec(CL['val'][0], sets['val'][2][2])['rsum'])}
    print(json.dumps(out), flush=True); cv_, ct_ = cal('val', kb), cal('test', kb)
    for run in args:
        t0 = time.time(); m = load(run, V); q = {}
        for s, (Sx, rows, (cs, tx, ci)) in sets.items():
            C = G.encode_all(cs, V); Se, Bx = site_sets(m); L = cross(m, Bx if s == 'val' else Se, rows, C); q[s] = (L, L - lme(cross(m, Bx, bank, C))[None])
        w_ = (0, .1, .2, .3, .5, .75, 1., 1.5, 2., 3.); fv = {w: rec(cv_ + w * q['val'][1], sets['val'][2][2])['rsum'] for w in w_}; w = max(fv, key=fv.get); c = sets['test'][2][2]
        out[run] = dict(alone=rec(q['test'][0], c, q['test'][1]), alone_pmi=rec(q['test'][1], c), fused=rec(ct_ + w * q['test'][1], c), w=w, val_fused=fv[w], secs=round(time.time() - t0))
        print(run, json.dumps(out[run]), flush=True); json.dump(out, open(f'{OUT}coco_{args[0]}.json', 'w'), indent=1)
        save_ranks(run, alone=(q['test'][0], q['test'][1]), fused=(ct_ + w * q['test'][1],) * 2, ci=c)
    print('DONE')

if part == 'summary':
    P = {f[6:-3]: torch.load(OUT + f, weights_only=False) for f in sorted(os.listdir(OUT)) if f.startswith('text2_')}
    pr = {k: torch.stack([P[r][k]['true'] for r in P if r.startswith('blind_e30')]).mean(0) for k in TEXT}
    grp = collections.OrderedDict()
    for r in P: grp.setdefault(r.rsplit('_s', 1)[0] if r != 'clip' else r, []).append(r)
    out = {}
    for g, rs in grp.items():
        out[g] = {'seeds': len(rs)}
        for k in TEXT:
            im = P[rs[0]][k]['img']; A = lambda fn: torch.stack([fn(P[r][k]) for r in rs]).mean(0)
            t = A(lambda q: win(q['true'])); o = A(lambda q: win(q['other']).mean(0)); pm = A(lambda q: win(q['true'] - q['prior'])); po = A(lambda q: win(q['other'] - q['prior']).mean(0)); w = pr[k] < 0
            out[g][k] = dict(n=len(im), n_wrong=int(w.sum()), acc=boot(t, im), gap=boot(t - o, im), pmi=boot(pm, im), pmi_gap=boot(pm - po, im), prior_wrong=boot(t[w], im[w]), pw_gap=boot((t - o)[w], im[w]),
                             pmi_prior_wrong=boot(pm[w], im[w]), pmi_prior_right=boot(pm[~w], im[~w]), ties=round(torch.stack([(P[r][k]['true'] == 0).float() for r in rs]).mean().item(), 3))
        z = {}
        for nm, bb in (('raw', 0), ('pmi', 1)):
            q = [P[r]['wino'] for r in rs]; tx = torch.stack([((x['s00'] - bb * x['b0'] > x['s10'] - bb * x['b1']) & (x['s11'] - bb * x['b1'] > x['s01'] - bb * x['b0'])).float() for x in q])
            ig = torch.stack([((x['s00'] > x['s01']) & (x['s11'] > x['s10'])).float() for x in q]); ids = torch.arange(tx.shape[1])
            z[nm] = dict(text=boot(tx.mean(0), ids), image=boot(ig.mean(0), ids), group=boot((tx * ig).mean(0), ids))
        out[g]['wino'] = z
    json.dump(out, open(OUT + 'summary2.json', 'w'), indent=1)
    f = lambda x: f'{x[0]:.3f}[{x[1]:.3f},{x[2]:.3f}]'
    for k in TEXT:
        print(f'\n== {k}  n={out["clip"][k]["n"]} prior-wrong={out["clip"][k]["n_wrong"]}')
        for g in out: r = out[g][k]; print(f'{g:14s} s{out[g]["seeds"]} acc {f(r["acc"])} gap {f(r["gap"])} | PMI {f(r["pmi"])} gap {f(r["pmi_gap"])} | prior-wrong raw {f(r["prior_wrong"])} pmi {f(r["pmi_prior_wrong"])} (right {r["pmi_prior_right"][0]:.3f}) ties {r["ties"]}')
    print('\n== winoground')
    for g in out: print(g, {a: {b: f(c) for b, c in v.items()} for a, v in out[g]['wino'].items()})
