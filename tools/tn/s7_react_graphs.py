"""Step 7B data: REACT++ raw predictions (data/react/raw_<ds>.npz, tools/tn/s7_react_infer.py) -> soft scene-graph files.
Per image: relations = top 40 by triplet score >= 0.02 (self-loops and duplicate (s, o, p) dropped), then added in score order
unless the edge would raise the object graph's treewidth above MAX_TW (2): low-score edges go first; objects = boxes with score
>= 0.2 (top 40) plus every box of a kept relation. Writes
  data/react/graphs_train.pt  COCO train2017 (our train + val_holdout splits)
  data/react/graphs_eval.pt   COCO val2017 (coco5k, SugarCrepe) + ARO + SVO + Winoground
  data/react/img_<ds>.pt      {image key: tensor([graph row])} per dataset (keys as that dataset's image_embeddings.pt)
graph file keys: key, dataset, src (zip, member), obj_start, obj_cls, obj_box, obj_score, rel_start, rel (local s, o, p),
rel_score, glob (frozen CLIP vector of the image), tw, class_names, predicate_names, capped (edges dropped by the cap).
  PYTHONPATH=. python tools/tn/s7_react_graphs.py"""
import json, os, multiprocessing, collections
from pathlib import Path
import numpy as np, torch
from modules.models.vision.graph_tn import treewidth

MAX_TW, D = 2, 'data/'
psg = json.load(open(D + 'psg/psg.json'))
SRC = {'coco_train2017': ('mscoco/raw/images/train2017.zip', 'mscoco/processed/image_embeddings.pt'),
       'coco_val2017': ('mscoco/raw/images/val2017.zip', 'mscoco/processed/image_embeddings.pt'),
       'aro': ('aro/raw/images.zip', 'aro/processed/image_embeddings.pt'), 'svo': ('svo-probes/raw/images.zip', 'svo-probes/processed/image_embeddings.pt'),
       'winoground': ('winoground/raw/images.zip', 'winoground/processed/image_embeddings.pt')}

def build(args):
    boxes, rels = args
    rels = rels[(rels[:, 3] >= 0.02) & (rels[:, 0] != rels[:, 1])]
    rels = rels[np.argsort(-rels[:, 3], kind='stable')][:40]
    seen, keep, dropped = set(), [], 0
    for s, o, p, sc, _ in rels:
        t = (int(s), int(o), int(p))
        if t in seen: continue
        seen.add(t)
        e = [(a, b) for a, b, _, _ in keep] + [(t[0], t[1])]
        if treewidth(len(boxes), e) <= MAX_TW: keep.append((*t, float(sc)))
        else: dropped += 1
    used = {a for a, b, _, _ in keep} | {b for a, b, _, _ in keep}
    order = np.argsort(-boxes[:, 5], kind='stable')
    objs = sorted(set(int(i) for i in order[:40] if boxes[i, 5] >= 0.2) | used)
    new = {o: j for j, o in enumerate(objs)}
    r = [(new[a], new[b], p, sc) for a, b, p, sc in keep]
    return objs, r, dropped, treewidth(len(objs), [(a, b) for a, b, _, _ in r])

def make(dsets, out):
    G = collections.defaultdict(list); obj_start, rel_start = [0], [0]; capped = 0
    for ds in dsets:
        z = np.load(D + f'react/raw_{ds}.npz'); emb = torch.load(D + SRC[ds][1])
        zkeys = z['keys']; keys = [int(Path(str(k)).stem) for k in zkeys]
        bs, rs, BX, RL = z['box_start'], z['rel_start'], z['boxes'], z['rels']   # load once (NpzFile[...] re-reads every access)
        jobs = [(BX[bs[i]:bs[i + 1]], RL[rs[i]:rs[i + 1]]) for i in range(len(keys))]
        with multiprocessing.get_context('fork').Pool(int(os.environ.get('TN_PATH_WORKERS', 8))) as pool:
            res = pool.map(build, jobs, chunksize=64)
        miss = 0
        for i, (k, (objs, r, dropped, tw)) in enumerate(zip(keys, res)):
            if k not in emb: miss += 1; continue
            b = jobs[i][0][objs]
            G['key'].append(k); G['dataset'].append(ds); G['src'].append((SRC[ds][0], str(zkeys[i])))
            G['obj_cls'].append(torch.tensor(b[:, 4], dtype=torch.long)); G['obj_box'].append(torch.tensor(b[:, :4]))
            G['obj_score'].append(torch.tensor(b[:, 5])); obj_start.append(obj_start[-1] + len(b))
            G['rel'] += [(a, o, int(p)) for a, o, p, _ in r]; G['rel_score'] += [sc for *_, sc in r]; rel_start.append(rel_start[-1] + len(r))
            G['tw'].append(tw); G['glob'].append(emb[k].float()); capped += dropped
        print(f'{ds}: {len(keys)} images ({miss} without a CLIP vector, skipped)', flush=True)
    out_d = {'key': torch.tensor(G['key']), 'dataset': G['dataset'], 'src': G['src'], 'obj_start': torch.tensor(obj_start),
             'obj_cls': torch.cat(G['obj_cls']), 'obj_box': torch.cat(G['obj_box']), 'obj_score': torch.cat(G['obj_score']),
             'rel_start': torch.tensor(rel_start), 'rel': torch.tensor(G['rel'], dtype=torch.long).reshape(-1, 3),
             'rel_score': torch.tensor(G['rel_score']), 'glob': torch.stack(G['glob']), 'tw': torch.tensor(G['tw']),
             'class_names': psg['thing_classes'] + psg['stuff_classes'], 'predicate_names': psg['predicate_classes'], 'capped': capped}
    no = np.diff(obj_start); nr = np.diff(rel_start)
    print(f'{out}: {len(G["key"])} graphs, objects p50 {np.median(no):.0f} p90 {np.quantile(no, .9):.0f} max {no.max()}, relations p50 {np.median(nr):.0f} '
          f'max {nr.max()}, edges dropped by the tw cap {capped}, tw {sorted(collections.Counter(G["tw"]).items())}', flush=True)
    torch.save(out_d, D + f'react/{out}')
    for ds in dsets:
        torch.save({k: torch.tensor([float(i)]) for i, (k, d) in enumerate(zip(G['key'], G['dataset'])) if d == ds}, D + f'react/img_{ds}.pt')

make(['coco_train2017'], 'graphs_train.pt')
make(['coco_val2017', 'aro', 'svo', 'winoground'], 'graphs_eval.pt')
