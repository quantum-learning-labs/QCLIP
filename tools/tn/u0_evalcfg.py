"""U0: eval configs for the PSG-trained (graph) and REACT++-trained (graph_soft) unified models on common test sets.
usage: u0_evalcfg.py <run config.yaml> <mode> <out.yaml> [only=name,name]
Writes out.yaml (test sets only changed: benchmark refuses a --config whose model keys differ) and prints the vision --set flags.
modes  psg_gt      PSG test pool (coco_psg) + SugarCrepe PSG items on PSG ground-truth graphs (graph models only)
       psg_react   PSG test pool (2170 images, all in COCO val2017) on the REACT++ eval graphs (same graph file as suite_react)
       psg_clip    PSG test pool on global CLIP vectors (vision.method clip reference models)
       suite_react COCO5k, ARO, SVO, SugarCrepe, Winoground on REACT++ eval graphs (data/react/*_eval*), as B1 (tn_s7b_b1_s0)
graph (hard) models read REACT++ files with graph_negatives=1 so every predicate symbol exists (NOTES 2026-11-28)."""
import sys, copy, yaml
cfg, mode, out = sys.argv[1:4]
only = sys.argv[4].split('=', 1)[1].split(',') if len(sys.argv) > 4 else None
c = yaml.safe_load(open(cfg)); v = {}; hard = c['vision']['method'] == 'graph'   # v: vision overrides, passed as --set
T = lambda text, img, task='global_retrieval', **kw: dict({'class': 'modules.data_pipeline.datasets.CocoDataset', 'collate_fn': 'modules.data_pipeline.datasets.coco_collate_fn',
                                                          'text_path': text, 'img_path': img, 'task': task, 'eval_mapper': 'modules.models.fusion.engine.mscoco_mapper'}, **kw)
SC = {'class': 'modules.data_pipeline.datasets.SugarCrepePPDataset', 'collate_fn': 'modules.data_pipeline.datasets.sugarcrepe_collate_fn', 'task': 'evaluate_sugarcrepe_pp'}
sc = ['swap_object', 'swap_atribute', 'replace_object', 'replace_attribute', 'replace_relation']
if mode == 'psg_gt':
    assert hard, 'psg_gt needs a graph (PSG) model'
    v.update(graph_path='data/psg/graphs.pt', crops_path='data/psg/crops_b32.pt')
    test = {'coco_psg': T('data/psg/splits/validation_psg.pkl', 'data/psg/img_graph.pt')}
    for t in sc: test['scpsg_' + t] = dict(SC, text_path=f'data/psg/splits/sc_{t}_psg.pkl', img_path='data/psg/img_graph.pt')
elif mode == 'psg_react':
    v.update(graph_path='data/react/graphs_eval_tw1.pt', crops_path='data/react/crops_eval.pt')
    test = {'coco_psg_react': T('data/psg/splits/validation_psg.pkl', 'data/react/img_coco_val2017.pt')}
elif mode == 'psg_clip':   # frozen-CLIP image side (reference rows, e.g. tn_s9_hyb_s0): PSG test pool on global CLIP vectors
    assert c['vision']['method'] == 'clip'
    test = {'coco_psg_clip': T('data/psg/splits/validation_psg.pkl', 'data/mscoco/processed/image_embeddings.pt')}
elif mode == 'suite_react':
    v.update(graph_path='data/react/graphs_eval_tw1.pt', crops_path='data/react/crops_eval.pt')
    test = copy.deepcopy(yaml.safe_load(open('configs/tn/u0_react.yaml'))['dataset']['test'])
else:
    raise SystemExit(f'unknown mode {mode}')
if hard and mode != 'psg_gt': v.update(graph_path='data/react/graphs_eval_tw1_hard.pt', graph_negatives=1)   # u0_react_hard.py
if only: test = {k: test[k] for k in only}
c['dataset']['test'] = test
yaml.safe_dump(c, open(out, 'w'), sort_keys=False)
print(' '.join(f'--set vision.{k}={x}' for k, x in v.items()))
