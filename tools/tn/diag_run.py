"""TN diagnosis (docs/tn/diagnosis.md). Read-only measurements on a trained checkpoint, no training.
  PYTHONPATH=. python tools/tn/diag_run.py <part> <run_dir> <out.json> [config.yaml]
parts:
  d1     higher-order share of the centred text TN: x = TN(b + d) - TN(b) vs its exact first-order part x1 = sum_w [TN(only w live) - TN(b)]
         (the TN is multilinear in the word vectors, so x1 is the exact linear term); + retrieval with the linearised text vectors
  d2     relational incentive (G1SP): InfoNCE loss with / without the relation term on random vs class-overlap ('hard') batches of the
         PSG pool, + autograd gradient norms of the relation vs alignment parameters
  d3     learned log psi(r, l) for the most frequent caption relation words vs image-level PMI(r, predicate) from the training data
  pairs  per-item text-choice dump (pos / neg cosine, structural terms, text-only score against the mean image vector) for the test
         sets of the config with pos/neg captions (ARO, SVO swap, SugarCrepe(-PSG))
  gamma  gamma and relation-parameter norms over epoch_*.pt"""
import sys, json, random, math, glob, re, torch
import numpy as np, pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
part, run, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
cfg_path = sys.argv[4] if len(sys.argv) > 4 else str(run / 'config.yaml')
res = {'part': part, 'run': str(run), 'config': cfg_path}

def dump():
    json.dump(res, open(out, 'w'), indent=1, default=float); print('wrote', out, flush=True)

if part == 'gamma':
    rows = []
    for f in sorted(glob.glob(str(run / 'epoch_*.pt'))) + [str(run / 'best.pt')]:
        ck = torch.load(f, map_location='cpu'); im = ck['image']
        g = {k: v for k, v in im.items() if k.startswith('struct.')}
        r = {'file': Path(f).name, 'epoch': ck.get('epoch')}
        for k, v in g.items():
            r[k] = float(v) if v.numel() == 1 else float(v.float().norm())
        rows.append(r)
    res['rows'] = rows; dump(); sys.exit()

from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
from modules.models.fusion.caption_graph import REGISTRY
sys.path.insert(0, str(Path(__file__).parent))
from s5e_gap_breakdown_lib import encode

config, DEV, SEED = setup_exp(cfg_path)
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
ck = torch.load(run / 'best.pt', map_location='cpu'); res['epoch'] = ck.get('epoch'); del ck
CheckpointManager.load_model(run / 'best.pt', im, tm, DEV)
tm.to(DEV).eval(); im.to(DEV).eval(); st = getattr(im, 'struct', None)
ev = MMEvaluator(im, tm, DEV)
torch.set_grad_enabled(False)

def rsum(C, I, img_of):
    io = torch.from_numpy(img_of).to(C.device); S = C @ I.T; r = {}
    pos = S.gather(1, io.view(-1, 1)); neg = torch.ones_like(S, dtype=torch.bool); neg[torch.arange(len(S)), io] = False
    g = ((S > pos) & neg).sum(1)
    for k in (1, 5, 10): r[f't2iR{k}'] = float((g < k).float().mean())
    # i2t: best-ranked own caption
    St = S.T; own = torch.zeros_like(St, dtype=torch.bool); own[io, torch.arange(len(S))] = True
    best = St.masked_fill(~own, float('-inf')).max(1, keepdim=True).values
    g2 = ((St > best) & ~own).sum(1)
    for k in (1, 5, 10): r[f'i2tR{k}'] = float((g2 < k).float().mean())
    r['rsum'] = 100 * sum(v for k, v in r.items() if 'R' in k); return r

def test_name(task='global_retrieval'):
    return next(k for k, v in config['dataset']['test'].items() if v.get('task') == task)

if part == 'd1':
    tname = test_name(); te = de.compile_text(tname)
    tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
    w0 = next(d for c in te['captions_symbols'] for s in c for d in s if d['name'].startswith('w:'))
    tm.extend_symbols([[{**w0, 'name': 'w:__null__'}]], seed=0)
    b0, r0 = tm.sym_loc['w:__null__']; tm._bank(b0).data[r0].zero_()
    if not hasattr(tm, '_plans'): tm._plans, tm._struct_ids, tm._structs = {}, {}, []
    def parts(batch):
        groups = defaultdict(list)
        for i, (e, s) in enumerate(batch):
            sid, rows = tm._plan(e, s); groups[sid].append((i, rows))
        return tm.centred_parts(groups)
    def lin_batch(caps):
        """caps: list of (einsum, symbols) -> x (exact centred, true scale up to one factor per caption), x1 (first-order), per caption."""
        rows, own = [], []
        for c, (e, s) in enumerate(caps):
            rows.append((e, s)); own.append((c, -1))
            wpos = [k for k, d in enumerate(s) if d['name'].startswith('w:')]
            for k in wpos:
                rows.append((e, [d if (j == k or not d['name'].startswith('w:')) else {**d, 'name': 'w:__null__'} for j, d in enumerate(s)])); own.append((c, k))
            if not wpos: raise RuntimeError('caption without words')
        out_, ls_, base_, bls_ = [], [], [], []
        for j in range(0, len(rows), 2048):
            o, l, b, bl = parts(rows[j:j + 2048]); out_.append(o.double()); ls_.append(l.double()); base_.append(b.double()); bls_.append(bl.double())
        o, l, b, bl = (torch.cat(x) for x in (out_, ls_, base_, bls_))
        own = np.array(own); xs, x1s = [], []
        for c in range(len(caps)):
            idx = np.where(own[:, 0] == c)[0]; f = idx[own[idx, 1] == -1][0]; vs = idx[own[idx, 1] >= 0]
            it = torch.from_numpy(idx).to(o.device)
            T = torch.maximum(l[it].max(), bl[f])
            base = b[f] * (bl[f] - T).exp()
            x = o[f] * (l[f] - T).exp() - base
            x1 = sum(o[v] * (l[v] - T).exp() - base for v in vs)
            xs.append(x); x1s.append(x1)
        return torch.stack(xs), torch.stack(x1s)
    # sanity: all words null -> centred output exactly 0
    e, s = te['captions_einsum'].iloc[0][0], te['captions_symbols'].iloc[0][0]
    o, l, b, bl = parts([(e, [{**d, 'name': 'w:__null__'} if d['name'].startswith('w:') else d for d in s])])
    res['sanity_all_null_rel'] = float(((o * (l - torch.maximum(l, bl)).exp().unsqueeze(1) - b * (bl - torch.maximum(l, bl)).exp().unsqueeze(1)).norm() / (o.norm() + 1e-30)))
    print('sanity all-null', res['sanity_all_null_rel'], flush=True)
    I, C, img_of, caps = encode(ev, de.get_loader(te, split=tname), load_obj(config['dataset']['eval_mapper']))
    head = lambda x: torch.nn.functional.normalize(tm.norm_head(torch.nn.functional.normalize(x.float(), dim=-1)), dim=-1)
    shares, coss, cos_t, nw, Clin = [], [], [], [], []
    for j in range(0, len(caps), 256):
        x, x1 = lin_batch(caps[j:j + 256])
        shares.append(((x - x1).norm(dim=1) / x.norm(dim=1)).cpu()); coss.append(torch.nn.functional.cosine_similarity(x, x1).cpu())
        t, t1 = head(x), head(x1); Clin.append(t1); cos_t.append((t * t1).sum(1).cpu())
        nw.extend(sum(d['name'].startswith('w:') for d in s) for _, s in caps[j:j + 256])
        if j == 0:
            res['check_head_vs_encoder_maxdiff'] = float((t - C[:len(t)]).abs().max()); print('head check', res['check_head_vs_encoder_maxdiff'], flush=True)
        if j % 2560 == 0: print(j, len(caps), float(torch.cat(shares).median()), flush=True)
    sh, cs, ct, nw = torch.cat(shares).numpy(), torch.cat(coss).numpy(), torch.cat(cos_t).numpy(), np.array(nw)
    Clin = torch.cat(Clin)
    res['test'] = tname; res['n'] = len(sh)
    res['share'] = {'mean': float(sh.mean()), 'median': float(np.median(sh)), 'q10': float(np.quantile(sh, .1)), 'q90': float(np.quantile(sh, .9))}
    res['cos_x_x1'] = {'mean': float(cs.mean()), 'median': float(np.median(cs))}
    res['cos_embed'] = {'mean': float(ct.mean()), 'median': float(np.median(ct))}
    res['share_by_nwords'] = {int(k): float(sh[nw == k].mean()) for k in sorted(set(nw)) if (nw == k).sum() >= 20}
    res['hist_share'] = np.histogram(np.clip(sh, 0, 2), bins=40, range=(0, 2))[0].tolist()
    res['retrieval_full'] = rsum(C, I, img_of); res['retrieval_linear'] = rsum(Clin, I, img_of)
    print(res['share'], res['retrieval_full']['rsum'], res['retrieval_linear']['rsum'], flush=True)
    dump(); sys.exit()

if part in ('d2', 'd3'):
    G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
    start = G['obj_start'].tolist(); row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
    preds = list(G['predicate_names']); clsn = list(G['class_names'])

if part == 'd2':
    tname = test_name(); te = de.compile_text(tname)
    tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
    rows = [row_of[int(Path(str(f)).stem)] for f in te['file_name']]
    X = torch.tensor([[float(r)] for r in rows], device=DEV)
    I, C, img_of, caps = encode(ev, de.get_loader(te, split=tname), load_obj(config['dataset']['eval_mapper']))
    sim = C @ I.T
    S = torch.cat([st.eval_logits(caps[j:j + 64], X) for j in range(0, len(caps), 64)])
    st.rel_off = True; S0 = torch.cat([st.eval_logits(caps[j:j + 64], X) for j in range(0, len(caps), 64)]); st.rel_off = False
    res['gamma'] = float(st.gamma)
    res['S_rel_stats'] = {'mean_abs_dS_pos': float((S - S0)[torch.arange(len(caps)), torch.from_numpy(img_of)].abs().mean()),
                          'mean_abs_dS_all': float((S - S0).abs().mean()), 'mean_abs_sim_spread': float(sim.std(1).mean()), 'mean_S0_spread': float(S0.std(1).mean()),
                          'mean_dS_spread': float((S - S0).std(1).mean())}
    cls_sets = [set(G['obj_cls'][start[r]:start[r + 1]].tolist()) for r in rows]
    caps_of = defaultdict(list)
    for c, i in enumerate(img_of): caps_of[int(i)].append(c)
    nI = len(rows); rng = random.Random(0)
    def jacc(a, b): return len(a & b) / max(1, len(a | b))
    def batch(kind, B=512):
        if kind == 'random': imgs = rng.sample(range(nI), B)
        else:
            s0 = rng.randrange(nI); jj = np.array([jacc(cls_sets[s0], cls_sets[k]) for k in range(nI)]); jj[s0] = 2
            imgs = list(np.argsort(-jj, kind='stable')[:B])
        cs = [rng.choice(caps_of[i]) for i in imgs]
        return imgs, cs
    def nce(L):
        y = torch.arange(len(L), device=L.device)
        return float(0.5 * (torch.nn.functional.cross_entropy(L, y) + torch.nn.functional.cross_entropy(L.T, y)))
    out_b = {}
    for kind in ('random', 'hard'):
        recs = []
        for t in range(100):
            imgs, cs = batch(kind); ii = torch.tensor(imgs, device=DEV); cc = torch.tensor(cs, device=DEV)
            sb, Sb, S0b = sim[cc][:, ii], S[cc][:, ii], S0[cc][:, ii]
            jm = np.mean([jacc(cls_sets[a], cls_sets[b_]) for a, b_ in zip(rng.choices(imgs, k=2000), rng.choices(imgs, k=2000))])
            r = {'mean_jacc': float(jm)}
            for a in (30.0, 100.0):
                L, L0, Lp = a * (sb + Sb), a * (sb + S0b), a * sb
                P = torch.softmax(L, 1); d = (Sb - S0b); y = torch.arange(len(L), device=DEV)
                inc = (P * d).sum(1) - d[y, y]   # t2i: d loss / d (relation scale) per caption, up to a
                r[f'a{int(a)}'] = {'loss_full': nce(L), 'loss_reloff': nce(L0), 'loss_pooled': nce(Lp),
                                   'incentive_rel_abs': float(inc.abs().mean()), 'incentive_rel_mean': float(inc.mean()),
                                   'r1_full': float((L.argmax(1) == y).float().mean()), 'r1_reloff': float((L0.argmax(1) == y).float().mean())}
            recs.append(r)
        out_b[kind] = recs
        agg = lambda key, a: float(np.mean([r[f'a{a}'][key] for r in recs]))
        print(kind, 'jacc', np.mean([r['mean_jacc'] for r in recs]), {k: agg(k, 100) for k in ('loss_full', 'loss_reloff', 'loss_pooled', 'incentive_rel_abs', 'r1_full', 'r1_reloff')}, flush=True)
    res['batches'] = out_b
    # autograd gradient norms of the readout parameters (pooled sim fixed): relation vs alignment, random vs hard
    torch.set_grad_enabled(True)
    grp = {'rel': [p for n, p in st.named_parameters() if n.split('.')[0] in ('V', 'Wt', 'q_none', 'q')], 'align': [p for n, p in st.named_parameters() if n.split('.')[0] in ('U', 'nu')],
           'gamma': [st.gamma]}
    gn = {}
    for kind in ('random', 'hard'):
        acc = defaultdict(list)
        for t in range(20):
            imgs, cs = batch(kind); ii = torch.tensor(imgs, device=DEV)
            Sb = st.logits([caps[c] for c in cs], X[ii])
            L = 100.0 * (sim[torch.tensor(cs, device=DEV)][:, ii] + Sb); y = torch.arange(len(L), device=DEV)
            loss = 0.5 * (torch.nn.functional.cross_entropy(L, y) + torch.nn.functional.cross_entropy(L.T, y))
            for g_, ps in grp.items():
                gr = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
                acc[g_].append(float(torch.sqrt(sum((x ** 2).sum() for x in gr if x is not None))))
            tm._active.clear()
        gn[kind] = {k: float(np.mean(v)) for k, v in acc.items()}
        print('grad', kind, gn[kind], flush=True)
    res['grad_norms_a100'] = gn
    dump(); sys.exit()

if part == 'd3':
    # relation words of the training caption graphs
    cnt = Counter(); img_rel = defaultdict(Counter); n_img = Counter(); pcount = Counter(); N = 0
    for fn, ss in zip(tr['file_name'], tr['captions_symbols']):
        r = row_of.get(int(Path(str(fn)).stem))
        if r is None: continue
        N += 1; pin = set(p for _, _, p in G['rel'][r])
        for p in pin: pcount[p] += 1
        words = set()
        for s in ss:
            g = REGISTRY.get(id(s))
            if g:
                for t in g[1]: words.add(t[1] if isinstance(t[1], str) else str(t[1]))
        for w in words:
            cnt[w] += 1
            for p in pin: img_rel[w][p] += 1
    top = [w for w, _ in cnt.most_common(40)]
    res['n_img'] = N; res['top_words'] = top; res['word_counts'] = [cnt[w] for w in top]; res['preds'] = preds
    pmi = np.full((len(top), len(preds)), np.nan)
    for a, w in enumerate(top):
        for p in range(len(preds)):
            c = img_rel[w][p]
            if c >= 5: pmi[a, p] = math.log(c * N / (cnt[w] * pcount[p]))
    Wr = st._word_vecs(top); sc = (st.V(Wr) @ st.q_eff().T).clamp(-20, 20)
    lp = (sc - torch.logsumexp(sc + st.log_prior, 1, keepdim=True)).cpu().numpy()   # col 0 = none
    res['log_psi'] = lp.tolist(); res['pmi_img'] = pmi.tolist(); res['log_prior'] = st.log_prior.cpu().tolist()
    m = ~np.isnan(pmi); res['corr_logpsi_pmi'] = float(np.corrcoef(lp[:, 1:][m], pmi[m])[0, 1]); res['n_cells'] = int(m.sum())
    # identity spread: how different are the rows (relation words) after removing the shared row profile?
    c = lp[:, 1:] - lp[:, 1:].mean(0, keepdims=True)
    res['row_specific_std'] = float(c.std()); res['shared_profile_std'] = float(lp[:, 1:].mean(0).std()); res['none_col_mean'] = float(lp[:, 0].mean())
    print('corr', res['corr_logpsi_pmi'], 'cells', res['n_cells'], 'row-specific std', res['row_specific_std'], 'shared', res['shared_profile_std'], flush=True)
    dump(); sys.exit()

if part == 'pairs':
    sets = {}
    for name, info in config['dataset']['test'].items():
        te = de.compile_text(name)
        tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
        de.precompute_paths(tm, te); loader = de.get_loader(te, split=name)
        rec = defaultdict(list); imgs = []
        for batch in loader:
            if 'neg_caption' not in batch or 'image' not in batch: break
            pk = 'pos_caption' if 'pos_caption' in batch else 'pos_caption1'
            iv = ev._encode_img(batch['image']); tp = ev._encode_txt(batch[pk]); tn = ev._encode_txt(batch['neg_caption'])
            rec['cos_pos'].append(ev._score(iv, tp).cpu()); rec['cos_neg'].append(ev._score(iv, tn).cpu())
            rec['tdiff'].append((tp - tn).cpu()); imgs.append(iv.cpu())
            if st is not None:
                rec['s_pos'].append(ev._struct_pairs(batch[pk], batch['image']).cpu()); rec['s_neg'].append(ev._struct_pairs(batch['neg_caption'], batch['image']).cpu())
                st.rel_off = True
                rec['s0_pos'].append(ev._struct_pairs(batch[pk], batch['image']).cpu()); rec['s0_neg'].append(ev._struct_pairs(batch['neg_caption'], batch['image']).cpu())
                st.rel_off = False
        if not imgs: print('skip', name, flush=True); continue
        R = {k: torch.cat(v) for k, v in rec.items()}; Iv = torch.cat(imgs); vbar = Iv.mean(0)
        tonly = (R.pop('tdiff') @ vbar)
        d = {'n': len(tonly), 'cos_pos': R['cos_pos'].tolist(), 'cos_neg': R['cos_neg'].tolist(), 'textonly_margin': tonly.tolist()}
        d['acc_pooled'] = float((R['cos_pos'] > R['cos_neg']).float().mean()); d['acc_textonly'] = float((tonly > 0).float().mean())
        # shuffled image: score against a random other item's image (image-independence test)
        perm = torch.randperm(len(Iv), generator=torch.Generator().manual_seed(0))
        if st is not None:
            for k in ('s_pos', 's_neg', 's0_pos', 's0_neg'): d[k] = R[k].tolist()
            d['acc_full'] = float((R['cos_pos'] + R['s_pos'] > R['cos_neg'] + R['s_neg']).float().mean())
            d['acc_struct_only'] = float((R['s_pos'] > R['s_neg']).float().mean() + 0.5 * (R['s_pos'] == R['s_neg']).float().mean())
            d['acc_full_reloff'] = float((R['cos_pos'] + R['s0_pos'] > R['cos_neg'] + R['s0_neg']).float().mean())
        sets[name] = d
        print(name, {k: v for k, v in d.items() if k.startswith('acc') or k == 'n'}, flush=True)
    res['sets'] = sets; dump(); sys.exit()

if part == 'examples':
    import zipfile, io, base64
    from PIL import Image
    G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
    start = G['obj_start'].tolist(); row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
    preds = list(G['predicate_names']); clsn = list(G['class_names'])
    tname = test_name(); te = de.compile_text(tname)
    tm.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
    rows = [row_of[int(Path(str(f)).stem)] for f in te['file_name']]
    X = torch.tensor([[float(r)] for r in rows], device=DEV)
    I, C, img_of, caps = encode(ev, de.get_loader(te, split=tname), load_obj(config['dataset']['eval_mapper']))
    sim = C @ I.T
    S = torch.cat([st.eval_logits(caps[j:j + 64], X) for j in range(0, len(caps), 64)])
    st.rel_off = True; S0 = torch.cat([st.eval_logits(caps[j:j + 64], X) for j in range(0, len(caps), 64)]); st.rel_off = False
    io_ = torch.from_numpy(img_of).to(DEV); ar = torch.arange(len(caps), device=DEV)
    def rank(L): return ((L > L[ar, io_].unsqueeze(1)).sum(1)).cpu().numpy()
    rk_full, rk_pool, rk_ro = rank(sim + S), rank(sim), rank(sim + S0)
    res['gamma'] = float(st.gamma)
    # caption-graph heuristic stats over the test captions
    diag_col = te['captions_diagram'].tolist(); n_c = n_out_root = n_tri = 0; out_words = Counter()
    from modules.models.fusion.caption_graph import caption_graph
    for ds in diag_col:
        for dgm in ds:
            n_c += 1; ow = [w for w, _, t in dgm if list(t) == ['out']]
            if ow: n_out_root += 1; out_words.update(ow)
            n_tri += len(caption_graph(dgm)[1]) > 0
    res['capgraph_stats'] = {'n': n_c, 'share_with_triple': n_tri / n_c, 'share_root_word_only_out': n_out_root / n_c, 'top_out_words': out_words.most_common(25)}
    print('capgraph', res['capgraph_stats']['share_with_triple'], res['capgraph_stats']['share_root_word_only_out'], flush=True)
    zf = zipfile.ZipFile('data/mscoco/raw/images/val2017.zip')
    names = {Path(n).name: n for n in zf.namelist()}
    cap_of = defaultdict(list)
    for c, i in enumerate(img_of): cap_of[int(i)].append(c)
    flat_diag = [d for ds in diag_col for d in ds]
    assert len(flat_diag) == len(caps)
    ex, rng = [], random.Random(3)
    order = list(range(len(rows))); rng.shuffle(order)
    for i in order:
        r = rows[i]; n = start[r + 1] - start[r]
        if not (3 <= n <= 7 and 2 <= len(G['rel'][r]) <= 8): continue
        cs = [c for c in cap_of[i] if len(REGISTRY.get(id(caps[c][1]), ([], []))[1]) >= 1]
        if not cs: continue
        c = cs[0]
        Sx, d = st._contract([caps[c]], X[i:i + 1], cav=True)
        g = REGISTRY.get(id(caps[c][1]))
        full = d['full'][:, 0, :n + 1]; post = torch.softmax(full, -1).cpu().numpy()
        un = torch.softmax(d['unary'][:, 0, :n + 1], -1).cpu().numpy()
        Wr = st._word_vecs([t[1] for t in g[1]]); sc = (st.V(Wr) @ st.q_eff().T).clamp(-20, 20)
        lp = (sc - torch.logsumexp(sc + st.log_prior, 1, keepdim=True)).cpu().numpy()
        fn = str(te['file_name'].iloc[i]); im0 = Image.open(io.BytesIO(zf.read(names[Path(fn).name]))).convert('RGB')
        W0, H0 = im0.size; sc_ = 460 / W0; im1 = im0.resize((460, int(H0 * sc_)))
        buf = io.BytesIO(); im1.save(buf, format='JPEG', quality=82)
        # competitor: best-scoring other image under the full score
        L = (sim + S)[c].clone(); L[i] = -1e9; j = int(L.argmax())
        ex.append({'image_idx': i, 'file': fn, 'jpg': base64.b64encode(buf.getvalue()).decode(), 'size': [460, int(H0 * sc_)],
                   'boxes': (G['obj_box'][start[r]:start[r + 1]].float() * sc_).tolist(), 'cls': [clsn[k] for k in G['obj_cls'][start[r]:start[r + 1]].tolist()],
                   'rels': [(a, b_, preds[p]) for a, b_, p in G['rel'][r]], 'caption': ' '.join(w for w, _, _ in flat_diag[c]), 'diagram': [(w, list(ix), list(t)) for w, ix, t in flat_diag[c]],
                   'nouns': g[0], 'triples': g[1], 'post': post.tolist(), 'unary_post': un.tolist(),
                   'log_psi': {t[1]: sorted(zip(['none'] + preds, lp[k].tolist()), key=lambda z: -z[1])[:6] + [('none', float(lp[k][0]))] for k, t in enumerate(g[1])},
                   'scores': {'sim': float(sim[c, i]), 'gS': float(S[c, i]), 'gS_reloff': float(S0[c, i]), 'S_raw': float(Sx[0, 0])},
                   'ranks': {'full': int(rk_full[c]), 'pooled': int(rk_pool[c]), 'reloff': int(rk_ro[c])},
                   'competitor': {'file': str(te['file_name'].iloc[j]), 'cls': [clsn[k] for k in G['obj_cls'][start[rows[j]]:start[rows[j] + 1]].tolist()],
                                  'rels': [(a, b_, preds[p]) for a, b_, p in G['rel'][rows[j]]], 'sim': float(sim[c, j]), 'gS': float(S[c, j]), 'gS_reloff': float(S0[c, j])}})
        if len(ex) == 4: break
    res['examples'] = ex
    # a 12 x 12 batch of the logit matrix (eval score sim + gamma S) and its parts
    ii = order[:12]; cc = [cap_of[i][0] for i in ii]
    t_ = lambda M: M[torch.tensor(cc, device=DEV)][:, torch.tensor(ii, device=DEV)].cpu().tolist()
    res['batch'] = {'captions': [' '.join(w for w, _, _ in flat_diag[c]) for c in cc], 'sim': t_(sim), 'gS': t_(S), 'gS_reloff': t_(S0)}
    # score distributions: positive vs best negative, pooled and structural parts
    Lf = sim + S; neg = Lf.clone(); neg[ar, io_] = -1e9; jn = neg.argmax(1)
    res['dist'] = {'sim_pos': sim[ar, io_].cpu().tolist()[::5], 'sim_hardneg': sim[ar, jn].cpu().tolist()[::5], 'gS_pos': S[ar, io_].cpu().tolist()[::5],
                   'gS_hardneg': S[ar, jn].cpu().tolist()[::5], 'dS_rel_pos': (S - S0)[ar, io_].cpu().tolist()[::5], 'dS_rel_hardneg': (S - S0)[ar, jn].cpu().tolist()[::5]}
    dump(); sys.exit()
raise SystemExit('unknown part ' + part)
