"""Step 7B: REACT++ (PSG, yolo12m, ONNX) scene graphs for every image of a zip -> one .npz per dataset (raw, lightly filtered).
Runs in a throwaway venv (numpy, opencv-python-headless, onnxruntime-gpu); uses SGG_ONNX_Standalone from react_demo.py.
Kept per image: boxes with score >= 0.1 or in a kept relation (x1, y1, x2, y2 in pixels, label = PSG class index 0..132,
score); relations with triplet score >= 0.01, top 60 (subj, obj, predicate 0..55, triplet score, relation score).
  python s7_react_infer.py <react_demo dir> <onnx> <images.zip> <out.npz> [psg.json]"""
import sys, json, zipfile, time, io, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, sys.argv[1]); from react_demo import SGG_ONNX_Standalone
m = SGG_ONNX_Standalone(sys.argv[2], provider='CUDAExecutionProvider', rel_conf=0.01, box_conf=0.1)
assert m.session.get_providers()[0] == 'CUDAExecutionProvider', f'ONNX runs on {m.session.get_providers()}: CUDA provider missing'
psg = json.load(open(sys.argv[5] if len(sys.argv) > 5 else '/cs/research/pplv/comp_bridge/qclip/data/psg/psg.json'))
names = psg['thing_classes'] + psg['stuff_classes']; preds = psg['predicate_classes']
def to_psg(v, pool):   # ONNX label name -> PSG index: exact, else the PSG names sharing the stem ('door' -> 'door-stuff')
    if v in pool: return pool.index(v)
    norm = lambda x: x.replace('_', ' ').replace('-merged', '').replace('-other', '').replace('-stuff', '').strip()
    c = [i for i, x in enumerate(pool) if norm(x) == norm(v)] or [i for i, x in enumerate(pool) if x.split('-')[0] == v.split('-')[0]]
    return c[0] if len(c) == 1 else (sorted(c, key=lambda i: ('merged' not in pool[i], 'other' not in pool[i]))[0] if c else -1)
omap = {k: to_psg(v, names) for k, v in m.obj_classes.items()}       # ONNX 1-based labels -> PSG class index
pmap = {k: to_psg(v, preds) for k, v in m.rel_classes.items()}
print('object classes mapped', sum(v >= 0 for v in omap.values()), 'of', len(omap), '| predicates', sum(v >= 0 for v in pmap.values()), 'of', len(pmap), flush=True)
print('non-exact object maps', {v: names[omap[k]] if omap[k] >= 0 else None for k, v in m.obj_classes.items() if v not in names}, flush=True)
print('unmapped predicates', [v for k, v in m.rel_classes.items() if pmap[k] < 0], flush=True)
assert len(set(v for v in omap.values() if v >= 0)) == sum(v >= 0 for v in omap.values()), 'two ONNX classes map to one PSG class'
z = zipfile.ZipFile(sys.argv[3]); files = [n for n in z.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png'))]
def load(n):
    return n, cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
keys, nb, nr, B, R = [], [0], [0], [], []
t0 = time.time()
with ThreadPoolExecutor(6) as ex:
    for k, (n, img) in enumerate(ex.map(load, files)):
        boxes, rels = m.predict(img)
        if len(rels):
            rels = rels[np.argsort(-rels[:, 3])][:60]
        used = set(rels[:, 0].astype(int)) | set(rels[:, 1].astype(int)) if len(rels) else set()
        keep = [i for i in range(len(boxes)) if boxes[i, 5] >= 0.1 or i in used]
        new = {o: j for j, o in enumerate(keep)}
        b = np.array([[*boxes[i, :4], omap.get(int(boxes[i, 4]), -1), boxes[i, 5]] for i in keep], dtype=np.float32).reshape(-1, 6)
        r = np.array([[new[int(x[0])], new[int(x[1])], pmap[int(x[2])], x[3], x[4]] for x in rels
                      if int(x[0]) in new and int(x[1]) in new and pmap.get(int(x[2]), -1) >= 0], dtype=np.float32).reshape(-1, 5)
        keys.append(n); B.append(b); R.append(r); nb.append(nb[-1] + len(b)); nr.append(nr[-1] + len(r))
        if k % 2000 == 0: print(k, len(files), f'{time.time() - t0:.0f} s', flush=True)
np.savez(sys.argv[4], keys=np.array(keys), box_start=np.array(nb), boxes=np.concatenate(B) if B else np.zeros((0, 6)),
         rel_start=np.array(nr), rels=np.concatenate(R) if R else np.zeros((0, 5)))
print('done', len(keys), 'images', nb[-1], 'boxes', nr[-1], 'relations', f'{time.time() - t0:.0f} s')
