"""Step 7B: REACT++ graphs vs PSG ground truth on the PSG ∩ coco5k test images, and a hard-format REACT graph file for them.
Quality (per image, then mean): object recall / precision (same class, IoU >= 0.5, greedy one-to-one), triplet recall (GT (s, p, o)
matched by a predicted relation with matched subject, matched object and the same predicate), for the forest graphs used in
training/eval (graphs_eval_tw1.pt) and for the uncapped top-40 candidates (graphs_eval.pt). Writes data/psg/react_test_graphs.pt
(graphs.pt format: objects = REACT boxes, relations = tw-1 forest), data/psg/react_test_crops.pt and data/psg/react_test_img.pt
(coco id -> row), so ImageGraphTN checkpoints (step 7A/7B part 1) can be scored on generated instead of GT graphs.
  PYTHONPATH=. python tools/tn/s7_react_quality.py"""
import json, torch, numpy as np
P = torch.load('data/psg/graphs.pt'); pst = P['obj_start'].tolist()
row_p = {int(c): i for i, c in enumerate(P['coco_id'].tolist())}
import pickle; from pathlib import Path
test = [int(Path(str(f)).stem) for f in pickle.load(open('data/psg/splits/validation_psg.pkl', 'rb'))['file_name']]
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0
res = {}
for name in ('graphs_eval_tw1.pt', 'graphs_eval.pt'):
    R = torch.load('data/react/' + name); rst, est = R['obj_start'].tolist(), R['rel_start'].tolist()
    row_r = {(d, int(k)): i for i, (k, d) in enumerate(zip(R['key'].tolist(), R['dataset']))}
    orc, opr, trc, nrel = [], [], [], []
    for c in test:
        gp, gr = row_p[c], row_r[('coco_val2017', c)]
        gb, gc = P['obj_box'][pst[gp]:pst[gp + 1]].tolist(), P['obj_cls'][pst[gp]:pst[gp + 1]].tolist()
        pb, pc = R['obj_box'][rst[gr]:rst[gr + 1]].tolist(), R['obj_cls'][rst[gr]:rst[gr + 1]].tolist()
        cand = sorted(((iou(gb[i], pb[j]), i, j) for i in range(len(gb)) for j in range(len(pb)) if gc[i] == pc[j]), reverse=True)
        m, used = {}, set()
        for v, i, j in cand:
            if v < 0.5: break
            if i not in m and j not in used: m[i] = j; used.add(j)
        orc.append(len(m) / max(len(gb), 1)); opr.append(len(m) / max(len(pb), 1))
        pr = {(int(s), int(o), int(p)) for s, o, p in R['rel'][est[gr]:est[gr + 1]].tolist()}
        g = P['rel'][gp]; nrel.append(len(pr))
        if g: trc.append(sum((m.get(s, -1), m.get(o, -2), p) in pr for s, o, p in g) / len(g))
    res[name] = {'object_recall': float(np.mean(orc)), 'object_precision': float(np.mean(opr)), 'triplet_recall': float(np.mean(trc)), 'relations_per_image': float(np.mean(nrel))}
    print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
    if name == 'graphs_eval_tw1.pt':   # hard-format file of the forest graphs for these images
        rows = [row_r[('coco_val2017', c)] for c in test]
        crops = torch.load('data/react/crops_eval.pt'); start, cls, box, rel, glob, objsel = [0], [], [], [], [], []
        for r in rows:
            objsel += list(range(rst[r], rst[r + 1])); start.append(start[-1] + rst[r + 1] - rst[r])
            rel.append([tuple(int(t) for t in x) for x in R['rel'][est[r]:est[r + 1]].tolist()]); glob.append(R['glob'][r])
        idx = torch.tensor(objsel)
        out = {'coco_id': torch.tensor(test), 'obj_start': torch.tensor(start), 'obj_cls': R['obj_cls'][idx], 'obj_box': R['obj_box'][idx], 'rel': rel,
               'file_name': [f'val2017/{c:012d}.jpg' for c in test], 'tw': torch.tensor([int(len(x) > 0) for x in rel]), 'tw_apex': torch.tensor([1 + int(len(x) > 0) for x in rel]),
               'glob': torch.stack(glob), 'class_names': R['class_names'], 'predicate_names': R['predicate_names'], 'test_image_ids': []}
        torch.save(out, 'data/psg/react_test_graphs.pt'); torch.save(crops[idx].clone(), 'data/psg/react_test_crops.pt')
        torch.save({c: torch.tensor([float(i)]) for i, c in enumerate(test)}, 'data/psg/react_test_img.pt')
json.dump(res, open('results/tn/step7/react_quality.json', 'w'), indent=1)
