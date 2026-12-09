"""TN diagnosis follow-up (docs/tn/diagnosis.md s.5 items 3, 4, 7, 10): eval-only checks on a frozen G1SP checkpoint, no training.
  PYTHONPATH=. python tools/tn/diag_fix.py <run_dir> <out.json> <scpsg_config.yaml>
  A  relation-prior variants of psi (all eval-time): base | prior from TRAIN graphs only (pi-leak fix) | uniform normaliser |
     s + kappa log pi (frequency correction, kappa .25/.5/1) | column-centred s (shared label profile removed)
  B  caption-graph cleanup: "N1 of N2" with a partitive / collective / part N1 -> N2 (N1 merged into N2), pronoun nouns dropped
  metrics per variant: SC-PSG text choice (full / structural only, 5 subsets), PSG-pool retrieval (sim + gamma S), graph choice
     (relabel / reverse one edge of the own image's graph; structural term on the own image), on test AND val (val = selection)
  C  offline batch check: relation incentive (as d2) on train batches of rising class overlap (random / Jaccard-kNN in pools of 2k / 8k)"""
import sys, json, random, math, copy, torch
import numpy as np, pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
from modules.models.fusion.caption_graph import REGISTRY, WORDS
sys.path.insert(0, str(Path(__file__).parent))
from s5e_gap_breakdown_lib import encode

run, out, cfg_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
res = {'run': str(run), 'config': cfg_path}
def dump(): json.dump(res, open(out, 'w'), indent=1, default=float); print('wrote', out, flush=True)
config, DEV, SEED = setup_exp(cfg_path)
base_cfg = setup_exp(str(run / 'config.yaml'))[0]
config['dataset']['test']['coco_psg'] = base_cfg['dataset']['test']['coco_psg']
config['dataset']['test']['train_eval'] = {**base_cfg['dataset']['test']['coco_psg'], 'text_path': config['dataset']['train']['text_path']}
config['dataset']['test']['val_eval'] = {**base_cfg['dataset']['test']['coco_psg'], 'text_path': config['dataset']['val']['text_path']}
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
CheckpointManager.load_model(run / 'best.pt', im, tm, DEV)
tm.to(DEV).eval(); im.to(DEV).eval(); st = im.struct; m = im
ev = MMEvaluator(im, tm, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
torch.set_grad_enabled(False)
G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
start = G['obj_start'].tolist(); n_pred = len(G['predicate_names'])
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
rowsof = lambda df: [row_of[int(Path(str(f)).stem)] for f in df['file_name']]
res['gamma'] = float(st.gamma)

# ---------- psi variants ----------
prior_all = st.log_prior.clone()
def s_base(words):
    return (st.V(st._word_vecs(words)) @ st.q_eff().T).clamp(-20, 20)
pi_tr, _ = st.set_prior(m.obj_start, m.rel, sorted(set(rowsof(tr)))); prior_tr = st.log_prior.clone(); st.log_prior.copy_(prior_all)
rc = Counter()
for ss in tr['captions_symbols']:
    for s in (ss if isinstance(ss, list) and ss and isinstance(ss[0], list) else [ss]):
        for _, w, _ in REGISTRY.get(id(s), ([], []))[1]: rc[w] += 1
top = [w for w, _ in rc.most_common(2000)]; cnt = torch.tensor([rc[w] for w in top], device=DEV, dtype=torch.float)
col = (cnt.unsqueeze(1) * s_base(top)).sum(0) / cnt.sum()
res['rel_words_train'] = len(rc); res['top_rel_words'] = rc.most_common(15)
VARIANTS = {
    'base': (prior_all, None),
    'train_prior': (prior_tr, None),
    'uniform_norm': (torch.full_like(prior_all, -math.log(len(prior_all))), None),
    'kappa_0.25': (prior_all, lambda w: s_base(w) + 0.25 * prior_all),
    'kappa_0.5': (prior_all, lambda w: s_base(w) + 0.5 * prior_all),
    'kappa_1': (prior_all, lambda w: s_base(w) + 1.0 * prior_all),
    'col_centred': (prior_all, lambda w: s_base(w) - col),
}
def use(v):
    p, f = VARIANTS[v]; st.log_prior.copy_(p); st.sc_fn = f
def reset(): st.log_prior.copy_(prior_all); st.sc_fn = None

# ---------- caption-graph cleanup ----------
PRON = {'it', 'them', 'they', 'he', 'she', 'him', 'her', 'this', 'that', 'these', 'those', 'one', 'ones', 'something', 'someone',
        'itself', 'himself', 'herself', 'themselves', 'other', 'others', 'each'}
PART = {'side', 'sides', 'top', 'front', 'back', 'bottom', 'middle', 'edge', 'corner', 'end', 'kind', 'type', 'sort', 'group', 'groups',
        'bunch', 'bunches', 'couple', 'pair', 'lot', 'lots', 'number', 'herd', 'flock', 'family', 'team', 'crowd', 'set', 'pile', 'piles',
        'stack', 'row', 'rows', 'line', 'view', 'picture', 'photo', 'image', 'close', 'closeup', 'half', 'part', 'variety', 'assortment',
        'collection', 'array', 'plenty', 'dozen', 'handful', 'bit', 'piece', 'pieces', 'slice', 'slices', 'display', 'shot', 'full', 'full'}
def clean(g):
    nouns, tri = g
    word = [w.lower() for _, w in nouns]; tgt = list(range(len(nouns)))
    def f(a):
        while tgt[a] != a: a = tgt[a]
        return a
    for a, w, b in tri:
        if w.lower() == 'of' and word[a] in PART: tgt[f(a)] = f(b)
    drop = {i for i in range(len(nouns)) if word[i] in PRON or f(i) != i}
    keep = [i for i in range(len(nouns)) if i not in drop]; new = {i: k for k, i in enumerate(keep)}
    parent = list(range(len(keep)))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    nt = []
    for a, w, b in tri:
        a, b = f(a), f(b)
        if a == b or a not in new or b not in new: continue
        x, y = find(new[a]), find(new[b])
        if x == y: continue
        parent[x] = y; nt.append((new[a], w, new[b]))
    return [nouns[i] for i in keep], nt
ORIG = {}
def graphs(mode):
    REGISTRY.clear(); REGISTRY.update(ORIG if mode == 'orig' else {k: clean(v) for k, v in ORIG.items()})

# ---------- eval pools ----------
def pool(name):
    te = de.compile_text(name)
    tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
    I, C, io, caps = encode(ev, de.get_loader(te, split=name), mapper)
    rows = rowsof(te)
    return {'te': te, 'sim': C @ I.T, 'io': io, 'caps': caps, 'rows': rows, 'X': torch.tensor([[float(r)] for r in rows], device=DEV)}
P = {'test': pool('coco_psg'), 'val': pool('val_eval')}
for k, p in P.items(): print(k, len(p['caps']), 'captions', len(p['rows']), 'images', flush=True)
def rsum(L, io):
    io = torch.from_numpy(io).to(L.device); pos = L.gather(1, io.view(-1, 1)); neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io] = False
    g = ((L > pos) & neg).sum(1); r = {f't2iR{k}': float((g < k).float().mean()) for k in (1, 5, 10)}
    St = L.T; own = torch.zeros_like(St, dtype=torch.bool); own[io, torch.arange(len(L))] = True
    best = St.masked_fill(~own, float('-inf')).max(1, keepdim=True).values; g2 = ((St > best) & ~own).sum(1)
    r.update({f'i2tR{k}': float((g2 < k).float().mean()) for k in (1, 5, 10)}); r['rsum'] = 100 * sum(r.values()); return r
def S_full(p): return torch.cat([st.eval_logits(p['caps'][j:j + 64], p['X']) for j in range(0, len(p['caps']), 64)])
def S_diag(p):   # structural term of each caption on its own image
    out = []
    for j in range(0, len(p['caps']), 64):
        cs = p['caps'][j:j + 64]; ii = torch.from_numpy(p['io'][j:j + 64]).to(DEV)
        out.append(st.eval_logits(cs, p['X'][ii]).diagonal())
    return torch.cat(out)
CORR = {}
def corrupt(p, kind, seed=0):
    rng = random.Random(seed); app = np.zeros(len(p['rows']), dtype=bool); ch = []
    for i, r in enumerate(p['rows']):
        rr = list(m.rel[r])
        if not rr: continue
        e = rng.randrange(len(rr)); s_, o_, p_ = rr[e]
        rr[e] = (s_, o_, rng.choice([q for q in range(n_pred) if q != p_])) if kind == 'relabel' else (o_, s_, p_)
        app[i] = True; ch.append((r, rr))
    return app, ch
def apply(ch):
    for r, rr in ch: objs = list(range(start[r], start[r + 1])); m.set_graph(r, objs, rr); st.override[r] = (objs, rr)
def restore(p):
    for r in p['rows']: m.set_graph(r, range(start[r], start[r + 1]), m.rel[r])
    st.override.clear()

# SC-PSG batches (cosine fixed; structural terms per variant)
SC = {}
for name, info in config['dataset']['test'].items():
    if not name.startswith('scpsg'): continue
    te = de.compile_text(name)
    tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
    de.precompute_paths(tm, te); bs = []; cp, cn = [], []
    for b in de.get_loader(te, split=name):
        pk = 'pos_caption' if 'pos_caption' in b else 'pos_caption1'
        iv = ev._encode_img(b['image']); cp.append(ev._score(iv, ev._encode_txt(b[pk])).cpu()); cn.append(ev._score(iv, ev._encode_txt(b['neg_caption'])).cpu())
        bs.append((b[pk], b['neg_caption'], b['image']))
    SC[name] = (bs, torch.cat(cp), torch.cat(cn))
def sc_eval():
    o = {}
    for name, (bs, cp, cn) in SC.items():
        sp = torch.cat([ev._struct_pairs(a, i).cpu() for a, _, i in bs]); sn = torch.cat([ev._struct_pairs(n, i).cpu() for _, n, i in bs])
        o[name] = {'full': float((cp + sp > cn + sn).float().mean()), 'struct': float((sp > sn).float().mean() + .5 * (sp == sn).float().mean())}
    return o

# graph stats for the cleanup
def gstats(keys):
    nt = [len(REGISTRY[k][1]) for k in keys if k in REGISTRY]; of = sum(w.lower() == 'of' for k in keys if k in REGISTRY for _, w, _ in REGISTRY[k][1])
    return {'mean_triples': float(np.mean(nt)), 'share_of': of / max(1, sum(nt)), 'share_with_triple': float(np.mean([x > 0 for x in nt]))}
ORIG.update(REGISTRY)   # snapshot after every pool is compiled (all original graphs)
tkeys = [id(s) for _, s in P['test']['caps']]
graphs('orig'); res['graph_stats_orig'] = gstats(tkeys); graphs('clean'); res['graph_stats_clean'] = gstats(tkeys); graphs('orig')
print('graphs', res['graph_stats_orig'], res['graph_stats_clean'], flush=True)

RUNS = [(v, 'orig') for v in VARIANTS] + [('base', 'clean'), ('kappa_0.5', 'clean'), ('train_prior', 'clean')]
out_v = {}
corr = {k: {kind: corrupt(p, kind) for kind in ('relabel', 'reverse')} for k, p in P.items()}
for v, gm in RUNS:
    graphs(gm); use(v); key = f'{v}|{gm}'; r = {}
    for k, p in P.items():
        S = S_full(p); r[f'{k}_retrieval'] = rsum(p['sim'] + S, p['io']); r[f'{k}_retrieval_struct_only'] = rsum(S, p['io'])['rsum']
        d0 = S_diag(p)
        for kind, (app, ch) in corr[k].items():
            apply(ch); d1 = S_diag(p); restore(p)
            a = torch.from_numpy(app[p['io']]).to(DEV)
            r[f'{k}_{kind}'] = float((((d0 > d1).float() + .5 * (d0 == d1).float())[a]).mean())
    r['scpsg'] = sc_eval()
    out_v[key] = r; reset()
    print(key, {kk: (round(vv['rsum'], 1) if isinstance(vv, dict) and 'rsum' in vv else vv) for kk, vv in r.items() if kk != 'scpsg'},
          {n: (round(x['full'], 3), round(x['struct'], 3)) for n, x in r['scpsg'].items()}, flush=True)
    res['variants'] = out_v; dump()
graphs('orig')

# ---------- C: offline batch check on train images ----------
rng = random.Random(0); nimg = len(tr)
for psize in (2000, 8000):
    sub = sorted(rng.sample(range(nimg), psize)); tsub = tr.iloc[sub].reset_index(drop=True)
    I, C, io, caps = encode(ev, de.get_loader(tsub, split='train_eval'), mapper)
    rows = rowsof(tsub); X = torch.tensor([[float(r)] for r in rows], device=DEV)
    cls_sets = [set(G['obj_cls'][start[r]:start[r + 1]].tolist()) for r in rows]
    capsof = defaultdict(list)
    for c, i in enumerate(io): capsof[int(i)].append(c)
    J = lambda a, b: len(a & b) / max(1, len(a | b))
    recs = defaultdict(list)
    for kind in ('random', 'knn'):
        for t in range(40):
            if kind == 'random': imgs = rng.sample(range(psize), 512)
            else:
                s0 = rng.randrange(psize); jj = np.array([J(cls_sets[s0], cls_sets[k]) for k in range(psize)]); jj[s0] = 2
                imgs = list(np.argsort(-jj, kind='stable')[:512])
            cs = [rng.choice(capsof[i]) for i in imgs]; ii = torch.tensor(imgs, device=DEV); cc = torch.tensor(cs, device=DEV)
            sb = C[cc] @ I[ii].T; bc = [caps[c] for c in cs]
            Sb = torch.cat([st.eval_logits(bc[j:j + 64], X[ii]) for j in range(0, 512, 64)])
            st.rel_off = True; S0b = torch.cat([st.eval_logits(bc[j:j + 64], X[ii]) for j in range(0, 512, 64)]); st.rel_off = False
            y = torch.arange(512, device=DEV); L, L0 = 100 * (sb + Sb), 100 * (sb + S0b); Pm = torch.softmax(L, 1); d = Sb - S0b
            nce = lambda Z: float(0.5 * (torch.nn.functional.cross_entropy(Z, y) + torch.nn.functional.cross_entropy(Z.T, y)))
            jm = np.mean([J(cls_sets[a], cls_sets[b]) for a, b in zip(rng.choices(imgs, k=2000), rng.choices(imgs, k=2000))])
            recs[kind].append({'jacc': float(jm), 'incentive': float(((Pm * d).sum(1) - d[y, y]).abs().mean()), 'dloss': nce(L0) - nce(L),
                               'r1_full': float((L.argmax(1) == y).float().mean()), 'r1_reloff': float((L0.argmax(1) == y).float().mean()),
                               'dS_spread': float(d.std(1).mean())})
        agg = {k: float(np.mean([r[k] for r in recs[kind]])) for k in recs[kind][0]}
        res.setdefault('batches', {})[f'{kind}_pool{psize}'] = agg; print('batches', kind, psize, agg, flush=True)
    dump()
