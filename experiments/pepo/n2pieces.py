"""Piece table for the T2N2 / T2NR arms (M4b): for each VG training fact of a comb row, the panoptic segment of the fact's OBJECT and two strict
pieces (sub-masks) of it on the 8x8 cell lattice.  Theory: wf1/theory_negatives.md section 4 (P3), addendum M4b.

  n2pieces.py build <comb.pt> <rows.pt> <pan8.pt> <panoptic_annotations_trainval2017.zip> <relationships.json> <image_data.json> <struct.pkl> <lemmas.json> <img_coco_train2017.pt> <out.pt>

Chain (every link asserted or counted):
  1. comb_prep.py's VG loop is re-run verbatim (same vocab, same node dedup, same tid numbering); asserted: reconstructed tv == comb.pt tv and fv == comb.pt fv
     on every row.  So each (row, tid) gets the VG node indices (a, b) of every relationship that produced it.
  2. node k of a row is labelled slot 12 + k of comb.pt B (scale.py builds both with the same loop); asserted on every slot (|diff| < 1e-5).
  3. object node box (VG pixels / VG width, height) -> best non-crowd panoptic segment of the same photo by IoU with the segment's json bbox (COCO pixels /
     COCO width, height), kept if IoU >= .5 and the VG / COCO aspect ratios agree within 2%.
  4. the segment's cell set C = {p : share of cell p covered by the segment >= .5} (pan8 shares).  Kept if |C| >= 2.
  5. C is cut into two strict, non-empty, disjoint pieces whose union is C: cells sorted along the longer extent of C (columns on a tie), then the other axis;
     the first floor(|C|/2) cells are piece 0, the rest piece 1 (split_cells).  A training step draws one (instance, piece) with the run's rng2.
Output: dict(row, tid, node, seg (global pan8 segment index), iou [M]; full [M, 64] bool; piece [M, 2, 64] bool; stats; md5s; note).
"""
import os, sys, json, pickle, zipfile, hashlib, collections, time

def split_cells(cells, g=8):
    """strict two-piece cut of a cell set (list of site ids p = g r + c, len >= 2) -> (piece0, piece1) as sorted lists"""
    C = sorted(set(cells)); assert len(C) >= 2, C
    r = [p // g for p in C]; c = [p % g for p in C]
    by_col = (max(c) - min(c)) >= (max(r) - min(r))                                     # longer extent; columns on a tie (left / right halves)
    key = (lambda p: (p % g, p // g)) if by_col else (lambda p: (p // g, p % g))
    S = sorted(C, key=key); k = len(S) // 2
    return sorted(S[:k]), sorted(S[k:])

def iou(a, b): w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return w / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w)

class Vocab:                                                                             # gg.py Vocab without logp0 (same words, same order)
    def __init__(self, counter, size): self.words = ['<unk>'] + [w for w, _ in counter.most_common(size)]; self.idx = {w: i for i, w in enumerate(self.words)}
    def __call__(self, w): return self.idx.get(w, 0)
    def __len__(self): return len(self.words)

def md5(fn):
    h = hashlib.md5()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()

def build(comb, rowsf, pan8f, panzip, relf, imgf, stf, lemf, imtrf, out):
    import torch; t0 = time.time(); IOU, ASP, SHARE = .5, .02, .5
    d = torch.load(comb, mmap=True, weights_only=False); R = torch.load(rowsf, weights_only=False); rows = R['rows'].tolist(); at = {r: i for i, r in enumerate(rows)}
    assert len(rows) == len(d['fv']); N = len(rows)
    # ---- 1. comb_prep.py VG loop, verbatim logic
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
    # ---- 3-5. panoptic segment of each object node, its cells, two pieces
    P8 = torch.load(pan8f, weights_only=False); pco = P8['coco'].tolist(); pat = {c: k for k, c in enumerate(pco)}
    SP, EP, SCR, SID = P8['seg_ptr'].tolist(), P8['ent_ptr'].tolist(), P8['seg_crowd'].tolist(), P8['seg_id'].tolist()
    za = zipfile.ZipFile(panzip); J = json.loads(za.read('annotations/panoptic_train2017.json')); bbox = {}
    for a in J['annotations']:
        c = int(a['image_id'])
        if c in pat: bbox[c] = {int(s['id']): s['bbox'] for s in a['segments_info']}
    imsz = {int(x['id']): (x['width'], x['height']) for x in J['images']}; del J
    coco = R['coco'].tolist(); cnt = collections.Counter(); E = dict(row=[], tid=[], node=[], seg=[], iou=[], full=[], piece=[]); csz = collections.Counter(); seen_obj = {}
    for i, (node, src) in nodes_of.items():
        c = coco[i]; k = pat.get(c)
        for t_, pairs in src.items():
            cnt['facts'] += 1
            if k is None: cnt['no_pan8_photo'] += 1; continue
            CW, CH = imsz[c]; VW, VH = wh[i]
            if abs(VW / VH - CW / CH) / (CW / CH) > ASP: cnt['aspect_mismatch'] += 1; continue
            s0, s1, e0, e1 = SP[k], SP[k + 1], EP[k], EP[k + 1]
            got = False
            for b in sorted({b for _, b in pairs}):
                key = (i, b)
                if key not in seen_obj:
                    bx = node[b][1]; bn = (bx[0] / VW, bx[1] / VH, bx[2] / VW, bx[3] / VH); best = (0., -1)
                    for j in range(s0, s1):
                        if SCR[j]: continue
                        x, y, w, h = bbox[c][int(SID[j])]; v = iou(bn, (x / CW, y / CH, (x + w) / CW, (y + h) / CH))
                        if v > best[0]: best = (v, j)
                    cells = []
                    if best[0] >= IOU:
                        loc = best[1] - s0; es = P8['ent_seg'][e0:e1]; sh = P8['ent_share'][e0:e1]; ce = P8['ent_cell'][e0:e1]
                        cells = sorted(ce[(es == loc) & (sh >= SHARE)].long().tolist())
                    seen_obj[key] = (best, cells)
                best, cells = seen_obj[key]
                if best[0] < IOU: cnt['inst_no_segment'] += 1; continue
                csz[min(len(cells), 20)] += 1
                if len(cells) < 2: cnt['inst_lt2_cells'] += 1; continue
                p0, p1 = split_cells(cells); f = torch.zeros(64, dtype=torch.bool); f[cells] = True; pc = torch.zeros(2, 64, dtype=torch.bool); pc[0, p0] = True; pc[1, p1] = True
                E['row'].append(i); E['tid'].append(t_); E['node'].append(b); E['seg'].append(best[1]); E['iou'].append(best[0]); E['full'].append(f); E['piece'].append(pc); got = True; cnt['instances'] += 1
            cnt['facts_with_piece'] += got
    out_d = dict(row=torch.tensor(E['row'], dtype=torch.int32), tid=torch.tensor(E['tid'], dtype=torch.int32), node=torch.tensor(E['node'], dtype=torch.int16),
                 seg=torch.tensor(E['seg'], dtype=torch.long), iou=torch.tensor(E['iou'], dtype=torch.float32),
                 full=torch.stack(E['full']) if E['full'] else torch.zeros(0, 64, dtype=torch.bool), piece=torch.stack(E['piece']) if E['piece'] else torch.zeros(0, 2, 64, dtype=torch.bool))
    # coverage as the VG-fact task samples it (training rows, one uniform fact per photo)
    ntr = d['ntr']; have = collections.defaultdict(set)
    for r_, t_ in zip(E['row'], E['tid']): have[r_].add(t_)
    rowsf_ = [i for i in range(ntr) if fv[i]]; cov = sum(len(have[i] & set(fv[i])) / len(fv[i]) for i in rowsf_) / max(1, len(rowsf_))
    stats = dict(counts=dict(cnt), cell_count_hist={str(k): v for k, v in sorted(csz.items())}, train_rows_with_vg_facts=len(rowsf_),
                 train_rows_with_any_piece=sum(1 for i in rowsf_ if have[i]), expected_share_of_sampled_facts_with_piece=cov,
                 mean_cells_per_object=float(out_d['full'].sum(1).float().mean()) if len(E['row']) else 0., mean_iou=float(out_d['iou'].mean()) if len(E['row']) else 0.,
                 rule=dict(iou=IOU, aspect=ASP, share=SHARE, min_cells=2))
    out_d.update(stats=stats, md5={k: md5(v) for k, v in (('comb', comb), ('rows', rowsf), ('pan8', pan8f), ('relationships', relf), ('image_data', imgf), ('struct', stf), ('lemmas', lemf), ('imtr', imtrf))},
                 note=__doc__)
    torch.save(out_d, out + '.tmp'); os.replace(out + '.tmp', out)
    print('[3-5]', json.dumps(stats), flush=True); print(f'N2 PIECES DONE {len(E["row"])} instances -> {out} {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    if len(sys.argv) == 12 and sys.argv[1] == 'build': build(*sys.argv[2:])
    else: raise SystemExit(__doc__)
