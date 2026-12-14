"""U0: hard-format (graph_tn / graphs.pt layout) copy of the REACT++ eval forests, all rows in the same order, so PSG-trained graph models
run the whole suite on the same graphs as the soft (graph_soft) models; crops_eval.pt and img_<ds>.pt are reused unchanged. As the
react_test_graphs.pt block of s7_react_quality.py, over every row. Writes data/react/graphs_eval_tw1_hard.pt (refuses to overwrite)."""
import os, torch
out_path = 'data/react/graphs_eval_tw1_hard.pt'
assert not os.path.exists(out_path), out_path
R = torch.load('data/react/graphs_eval_tw1.pt')
ost, est = R['obj_start'].tolist(), R['rel_start'].tolist(); ng = len(ost) - 1
rel = [[tuple(int(t) for t in x) for x in R['rel'][est[r]:est[r + 1], :3].tolist()] for r in range(ng)]
out = {'obj_start': R['obj_start'].clone(), 'obj_cls': R['obj_cls'].clone(), 'obj_box': R['obj_box'].clone(), 'rel': rel, 'glob': R['glob'].clone(),
       'tw': torch.tensor([int(len(x) > 0) for x in rel]), 'tw_apex': torch.tensor([1 + int(len(x) > 0) for x in rel]),
       'class_names': R['class_names'], 'predicate_names': R['predicate_names'], 'test_image_ids': [], 'key': R.get('key'), 'dataset': R.get('dataset')}
torch.save(out, out_path)
print(out_path, ng, 'graphs', len(out['obj_cls']), 'objects', sum(map(len, rel)), 'relations')
