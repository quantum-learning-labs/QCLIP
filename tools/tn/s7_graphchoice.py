"""Step 7B: does the image graph TN use relations? Graph choice on the PSG ∩ coco5k test images: for every caption of an image
with >= 1 relation, compare its score with the true graph against the same graph with ONE relation corrupted (relabel: another
predicate; reverse: subject <-> object; seeded per image, independent of the training negatives). Accuracy = P(true scores
higher), ties count 1/2; chance 0.5. Also: relabel to the predicate the caption most plausibly contradicts is not attempted.
  PYTHONPATH=. python tools/tn/s7_graphchoice.py <out.json> <ckpt.pt> [seed]"""
import sys, json, random, torch
import numpy as np, pandas as pd
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
sys.path.insert(0, str(Path(__file__).parent))
from s5e_gap_breakdown_lib import encode

ck, seed = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
config['vision']['graph_negatives'] = 0   # no training variants needed here
ansatz, image_model, text_model, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(text_model, pd.concat([tr, va], ignore_index=True))
CheckpointManager.load_model(ck, image_model, text_model, DEV)
text_model.to(DEV).eval(); image_model.to(DEV).eval(); m = image_model
te = de.compile_text('coco_psg')
text_model.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
G = torch.load(config['vision'].get('graph_path', 'data/psg/graphs.pt'))
start = G['obj_start'].tolist(); n_pred = len(G['predicate_names'])
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
rows = [row_of[int(Path(str(f)).stem)] for f in te['file_name']]
ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])
with torch.no_grad():
    I, C, img_of, _ = encode(ev, de.get_loader(te, split='coco_psg'), mapper)
    pos = (C * I[torch.from_numpy(img_of).to(C.device)]).sum(1)
    res = {'ckpt': ck, 'seed': seed}
    has = np.array([len(m.rel[r]) > 0 for r in rows])
    for kind in ('relabel', 'reverse'):
        rng = random.Random(seed); batch = []
        for i, r in enumerate(rows):
            rr = list(m.rel[r])
            if rr:
                e = rng.randrange(len(rr)); s_, o_, p_ = rr[e]
                rr[e] = (s_, o_, rng.choice([q for q in range(n_pred) if q != p_])) if kind == 'relabel' else (o_, s_, p_)
            m.set_graph(r, range(start[r], start[r + 1]), rr); batch.append(m.graphs[r])
        Ineg = torch.nn.functional.normalize(m.head(m.contract(batch)), dim=-1)
        neg = (C * Ineg[torch.from_numpy(img_of).to(C.device)]).sum(1)
        win = ((pos > neg).float() + 0.5 * (pos == neg).float()).cpu().numpy()
        mask = has[img_of]
        res[kind] = {'acc': float(win[mask].mean()), 'n_captions': int(mask.sum()), 'mean_margin': float((pos - neg).cpu().numpy()[mask].mean())}
        print(kind, res[kind], flush=True)
        for r in rows: m.set_graph(r, range(start[r], start[r + 1]), m.rel[r])
json.dump(res, open(sys.argv[1], 'x'))
