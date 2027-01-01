"""Same-object pair table for arm T2DO (= the plan's "T2DS": T2D + a same-object two-insertion term with constructed regrouping negatives; wf8).
For each comb row (dev / sealed rows excluded by the F1 keep mask): two VG facts whose SUBJECT is the same labelled instance X (VG node, box = comb.pt B
slot 12 + k), and regrouping alternatives Y (another labelled node) such that moving either fact's subject to Y gives a FALSE assignment.

  dopairs.py build <comb.pt> <rows.pt> <relationships.json> <image_data.json> <struct.pkl> <lemmas.json> <img_coco_train2017.pt> <keep.pt> <out.pt>

Chain (steps 1-2 are n2pieces.py's, re-run verbatim and asserted the same way):
  1. comb_prep.py's VG loop: same vocab, node dedup, tid numbering; asserted tv == comb.pt tv and fv == comb.pt fv on every row.  Each (row, tid) gets the
     VG node pairs (a, b) that produced it (a = subject node).
  2. node k of a row == labelled slot 12 + k of comb.pt B (asserted, |diff| < 1e-5).  Only nodes k < 24 exist as slots (comb_prep keeps max(a, b) < 24).
  3. cell set of a node: {p : share of cell p covered by the node box >= .5} on the 8 x 8 lattice (cell_boxes order, p = 8 r + c).
  4. triple (row, ta, tc, X): ta < tc two distinct tids with X as a subject node (some (X, b) in src[ta] and some (X, b') in src[tc]); |cells(X)| >= 2
     (the two subject insertions need two distinct sites).
  5. alternatives Y of a triple: a node != X with |cells(Y)| >= 1, cell overlap |X & Y| / min(|X|, |Y|) < .5 (Y is not mostly inside X, e.g. the man's shirt,
     and X is not mostly inside Y: either would put the regrouped subject on the true instance's cells), and neither ta nor tc has Y as a subject node (so both regrouped
     assignments (ta@X, tc@Y) and (ta@Y, tc@X) are false in VG).  kind 1 = same noun id as X (N_(name)), kind 0 = any other noun.
     Rule (fixed before any run): if a triple has at least one kind-1 Y, only its kind-1 Ys are kept; otherwise its kind-0 Ys.  Triples without Y are dropped.
Output: dict(nrow, nmask [Nn, 64] bool (one entry per (row, node) used), nrow_of [Nn], nnode [Nn];
             trow, ta, tc, tx (index into nmask), ty0, ty1 [M] (the triple's Ys are ty[ty0:ty1]); ty, tykind [K]; stats; md5; note).
Sampling (pepo.py, rng2): a photo's triple uniformly among its triples, then Y uniformly among that triple's Ys.
"""
import os, sys, json, pickle, collections, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from n2pieces import Vocab, iou, md5

G, SHARE, MIN_X, OVL_XY = 8, .5, 2, .5

def box_cells(b, g=G, share=SHARE):
    """cells p (= g r + c) whose area is covered by box b (x0, y0, x1, y1 in image fractions) to at least share"""
    out = []
    for r in range(g):
        for c in range(g):
            w = max(0., min(b[2], (c + 1) / g) - max(b[0], c / g)); h = max(0., min(b[3], (r + 1) / g) - max(b[1], r / g))
            if w * h * g * g >= share - 1e-9: out.append(g * r + c)
    return out

def cell_overlap(a, b): a, b = set(a), set(b); return len(a & b) / max(1, min(len(a), len(b)))

def triples_of_row(node_cells, node_noun, src):
    """node_cells {k: cells}, node_noun {k: noun id}, src {tid: [(a, b), ...]} -> [(ta, tc, X, [(Y, kind), ...])] after rules 4-5"""
    subj = collections.defaultdict(set)                                                  # tid -> subject nodes
    for t_, pairs in src.items():
        for a, _ in pairs: subj[t_].add(a)
    by_x = collections.defaultdict(list)
    for t_, xs in subj.items():
        for x in xs: by_x[x].append(t_)
    out = []
    for x in sorted(by_x):
        ts = sorted(by_x[x]); cx = node_cells.get(x, [])
        if len(ts) < 2 or len(cx) < MIN_X: continue
        for i1 in range(len(ts)):
            for i2 in range(i1 + 1, len(ts)):
                ta, tc = ts[i1], ts[i2]; ys = []
                for y in sorted(node_cells):
                    cy = node_cells[y]
                    if y == x or not cy or cell_overlap(cx, cy) >= OVL_XY or y in subj[ta] or y in subj[tc]: continue
                    ys.append((y, int(node_noun[y] == node_noun[x])))
                same = [v for v in ys if v[1] == 1]; ys = same if same else ys
                if ys: out.append((ta, tc, x, ys))
    return out

def build(comb, rowsf, relf, imgf, stf, lemf, imtrf, keepf, out):
    import torch; t0 = time.time()
    d = torch.load(comb, mmap=True, weights_only=False); R = torch.load(rowsf, weights_only=False); rows = R['rows'].tolist(); at = {r: i for i, r in enumerate(rows)}
    assert len(rows) == len(d['fv']); N = len(rows)
    kp = torch.load(keepf, weights_only=False); devm = kp['dev'].bool(); assert len(devm) == N, (len(devm), N)
    # ---- 1. comb_prep.py VG loop (n2pieces.py step 1, verbatim logic)
    st = pickle.load(open(stf, 'rb')); cn, ct = collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    Vn, Vt = Vocab(cn, 3000), Vocab(ct, 2000); LM = json.load(open(lemf)); assert (len(Vn), len(Vt)) == (d['nn'], d['nt']), (len(Vn), len(Vt))
    N_ = lambda w: Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w); nm = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
    def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.split() if w not in ('the', 'a', 'an')][:4]; return tuple(t + [-1] * (4 - len(t)))
    imtr = {int(k): int(v) for k, v in torch.load(imtrf, weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open(imgf))}
    fv, tid, done, nodes_of, wh = [[] for _ in rows], {}, set(), {}, {}
    print('loading relationships', flush=True); REL = json.load(open(relf)); print(f'  {len(REL)} images {time.time() - t0:.0f}s', flush=True)
    for im in REL:
        m = meta[int(im['image_id'])]; i = at.get(imtr.get(int(m['coco_id']))) if m.get('coco_id') else None
        if i is None or i in done: continue
        node, fact, src = [], set(), collections.defaultdict(list)
        def idx(o):
            n, b = nm(o), (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])
            for k, (q, e) in enumerate(node):
                if q == n and iou(b, e) > .5: return k
            node.append((n, b)); return len(node) - 1
        for r in im['relationships']:
            a, b = idx(r['subject']), idx(r['object']); n1, n2, t = N_(nm(r['subject'])), N_(nm(r['object'])), tok(r['predicate'].lower().strip())
            if a != b and n1 and n2 and max(t) > 0 and max(a, b) < 24: k_ = tid.setdefault((n1, n2, *t), len(tid)); fact.add(k_); src[k_].append((a, b))
        if node: done.add(i)
        fv[i] = sorted(fact); nodes_of[i] = (node, dict(src)); wh[i] = (m['width'], m['height'])
    del REL
    tv = torch.tensor(list(tid)); assert torch.equal(tv, d['tv']), 'reconstructed tv != comb.pt tv'
    nbad = sum(a != list(b) for a, b in zip(fv, d['fv'])); assert nbad == 0, f'{nbad} rows with fv != comb.pt fv'
    print(f'[1] comb_prep reconstruction exact: tv {tuple(tv.shape)}, fv on all {N} rows {time.time() - t0:.0f}s', flush=True)
    # ---- 2. node k == labelled slot 12 + k
    B = d['B']; mx, nchk = 0., 0
    for i, (node, _) in nodes_of.items():
        W_, H_ = wh[i]; kk = min(len(node), 24)
        if kk == 0: continue
        bb = torch.tensor([[b[0] / W_, b[1] / H_, b[2] / W_, b[3] / H_] for _, b in node[:kk]]).clamp(0, 1)
        mx = max(mx, (bb - B[i, 12:12 + kk].float()).abs().max().item()); nchk += kk
    assert mx < 1e-5, f'node boxes != comb.pt labelled slots (max {mx})'
    print(f'[2] node boxes == comb.pt B[:, 12:36] on {nchk} slots (max diff {mx:.2e})', flush=True)
    # ---- 3-5. cells, triples, alternatives
    ntr = d['ntr']; cnt = collections.Counter(); nmask, nrow_of, nnode, nidx = [], [], [], {}
    T_ = dict(trow=[], ta=[], tc=[], tx=[], ty0=[], ty1=[]); TY, TK = [], []; rows_with = [0, 0]
    for i in sorted(nodes_of):
        node, src = nodes_of[i]
        if devm[i]: cnt['dev_rows_skipped'] += 1; continue
        kk = min(len(node), 24); bx = B[i, 12:12 + kk].float().tolist()
        cells = {k: box_cells(bx[k]) for k in range(kk)}; noun = {k: N_(node[k][0]) for k in range(kk)}
        tri = triples_of_row(cells, noun, src)
        if not tri: continue
        rows_with[int(i >= ntr)] += 1
        def nid(k):
            if (i, k) not in nidx:
                nidx[i, k] = len(nmask); f = torch.zeros(G * G, dtype=torch.bool); f[cells[k]] = True; nmask.append(f); nrow_of.append(i); nnode.append(k)
            return nidx[i, k]
        for ta, tc, x, ys in tri:
            assert ta in fv[i] and tc in fv[i] and ta != tc
            T_['trow'].append(i); T_['ta'].append(ta); T_['tc'].append(tc); T_['tx'].append(nid(x)); T_['ty0'].append(len(TY))
            for y, kd in ys: TY.append(nid(y)); TK.append(kd)
            T_['ty1'].append(len(TY)); cnt['triples'] += 1; cnt['triples_same_noun' if ys[0][1] else 'triples_other_only'] += 1
    o = {k: torch.tensor(v, dtype=torch.int32) for k, v in T_.items()}
    o.update(nmask=torch.stack(nmask) if nmask else torch.zeros(0, G * G, dtype=torch.bool), nrow_of=torch.tensor(nrow_of, dtype=torch.int32),
             nnode=torch.tensor(nnode, dtype=torch.int16), ty=torch.tensor(TY, dtype=torch.int32), tykind=torch.tensor(TK, dtype=torch.int8), nrow=N)
    assert not devm[o['trow'].long()].any() and not devm[o['nrow_of'].long()].any(), 'F1: dev rows in the pair table'
    trows = o['trow'].long(); tr_train = trows[trows < ntr]
    vg_train = [i for i in range(ntr) if fv[i] and not devm[i]]
    stats = dict(counts=dict(cnt), rows_with_triple_train=rows_with[0], rows_with_triple_held=rows_with[1], train_rows_with_vg_facts_nondev=len(vg_train),
                 share_train_vg_rows_with_triple=rows_with[0] / max(1, len(vg_train)), triples_train=int(len(tr_train)), ys=len(TY),
                 ys_same_noun=int(sum(TK)), mean_x_cells=float(o['nmask'][o['tx'].long()].sum(1).float().mean()) if len(T_['tx']) else 0.,
                 mean_ys_per_triple=len(TY) / max(1, len(T_['tx'])), rule=dict(share=SHARE, min_x_cells=MIN_X, overlap_xy_max=OVL_XY, same_noun_first=True),
                 rows_with_same_noun_triple_train=len({i for i, y0 in zip(T_['trow'], T_['ty0']) if i < ntr and TK[y0] == 1}))
    o.update(stats=stats, md5={k: md5(v) for k, v in (('comb', comb), ('rows', rowsf), ('relationships', relf), ('image_data', imgf), ('struct', stf),
                                                      ('lemmas', lemf), ('imtr', imtrf), ('keep', keepf))}, note=__doc__)
    torch.save(o, out + '.tmp'); os.replace(out + '.tmp', out)
    print('[3-5]', json.dumps(stats), flush=True); print(f'DO PAIRS DONE {len(T_["tx"])} triples -> {out} {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    if len(sys.argv) == 11 and sys.argv[1] == 'build': build(*sys.argv[2:])
    else: raise SystemExit(__doc__)
