"""Step 8 pre-check: what caps text->image recall, missing content or wrong arrangement?
For every caption, the model's top-1 image (full logit: pooled readout + gamma * structural score, as global_retrieval). Content is
read from the PSG ground-truth panoptic graphs (data/psg/graphs.pt) on the images that have one. Caption nouns (caption_graph) are
mapped to PSG classes by lift over the TRAIN captions vs their images' GT classes (noun -> class with P(class | noun) >= .5,
lift >= 1.5, noun count >= 20). Mentioned content M(c) = mapped classes of c's nouns that are present in the gold image.
Errors (top-1 != gold, both images with a PSG graph, M non-empty) are split into
  missing : the retrieved image lacks some class in M (a 'what' error: perception / lexical grounding);
  present : the retrieved image has every class in M (arrangement, attribute, count, or content outside the class map).
Content-filtered ceiling: t2i R@k with the candidates restricted to images that contain M (perfect 'what', same model order),
on the same restricted caption set; gives how much recall a perfect content check would buy.
  PYTHONPATH=. python tools/tn/s8_errors.py <out.json> <ckpt.pt> <test split: coco_psg | coco5k>"""
import sys, json, torch
import numpy as np, pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator
from modules.models.fusion.caption_graph import REGISTRY, register_frame

out, ck, split = sys.argv[1], sys.argv[2], sys.argv[3]
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
ansatz, image_model, text_model, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
import os
if not (os.environ.get('S8_SKIP_TEXTINIT') and hasattr(text_model, 'from_state_dict')):   # benchmark.py skips text_init for TN models
    de.text_init(text_model, pd.concat([tr, va], ignore_index=True))
de.image_init(image_model)   # soft graphs (REACT): test-image graphs, as benchmark.py
CheckpointManager.load_model(ck, image_model, text_model, DEV)
text_model.to(DEV).eval(); image_model.to(DEV).eval()
te = de.compile_text(split)
text_model.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
de.precompute_paths(text_model, te)
if not REGISTRY or not any(id(s) in REGISTRY for ss in te['captions_symbols'][:5] for s in ss):   # pooled models: build graphs here
    register_frame(tr); register_frame(te)
ev = MMEvaluator(image_model, text_model, DEV)
mapper = load_obj(config['dataset'].get('eval_mapper', 'modules.models.fusion.engine.mscoco_mapper'))
st = getattr(image_model, 'struct', None)

# ---- full logits, captions x images (mirrors MMEvaluator.global_retrieval)
I, C, raw_img, caps, img_of = [], [], [], [], []
with torch.no_grad():
    gi = 0
    for batch in de.get_loader(te, split=split):
        ib, tb = mapper(batch); I.append(ev._encode_img(ib)); raw_img.append(ib); pay = []
        for cs in tb:
            if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
            for c in cs: pay.append((c[0], c[1])); img_of.append(gi)
            gi += 1
        C.append(ev._encode_txt(pay)); caps += pay
    S = ev._readout(torch.cat(C) @ torch.cat(I).conj().T)
    if st is not None:
        imgs = torch.cat(raw_img).to(DEV)
        for j in range(0, len(caps), 64): S[j:j + 64] += st.logits(caps[j:j + 64], imgs)
img_of = np.array(img_of); n_img = gi
assert n_img == len(te), (n_img, len(te))

# ---- PSG content
G = torch.load('data/psg/graphs.pt')
cname = list(G['class_names']); start = G['obj_start'].tolist(); ocls = G['obj_cls'].tolist()
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
def classes(coco):
    r = row_of.get(int(coco)); return None if r is None else {cname[k] for k in ocls[start[r]:start[r + 1]]}
stem = lambda f: int(Path(str(f)).stem.split('_')[-1])
cls_te = [classes(stem(f)) for f in te['file_name']]
nouns_of = lambda s: [w.lower() for _, w in REGISTRY.get(id(s), ([], []))[0]]

# noun -> class map from the train captions
nN, nNC, base, ncap = Counter(), Counter(), Counter(), 0
for f, ss in zip(tr['file_name'], tr['captions_symbols']):
    k = classes(stem(f))
    if k is None: continue
    for s in ss:
        ns = set(nouns_of(s)); ncap += 1
        for c in k: base[c] += 1
        for n in ns:
            nN[n] += 1
            for c in k: nNC[(n, c)] += 1
cmap = {}
for (n, c), v in nNC.items():
    if nN[n] < 20: continue
    p = v / nN[n]; lift = p / (base[c] / ncap)
    if p >= .5 and lift >= 1.5 and lift > cmap.get(n, (None, 0))[1]: cmap[n] = (c, lift)
cmap = {n: c for n, (c, _) in cmap.items()}

# ---- breakdown
S = S.float(); io = torch.from_numpy(img_of).to(DEV)
top1 = S.argmax(1).cpu().numpy()
psg_img = np.array([k is not None for k in cls_te])
cand = torch.from_numpy(psg_img).to(DEV)
res = {'ckpt': ck, 'split': split, 'n_captions': len(caps), 'n_images': n_img, 'images_with_psg': int(psg_img.sum()),
       'class_map_size': len(cmap), 'class_map_examples': dict(sorted(cmap.items(), key=lambda x: -nN[x[0]])[:40])}
cnt = Counter(); rows_eval, Mlist = [], []
for i, s in enumerate(caps):
    g = img_of[i]
    if cls_te[g] is None: cnt['gold_no_psg'] += 1; continue
    M = {cmap[n] for n in nouns_of(s[1]) if n in cmap} & cls_te[g]
    rows_eval.append(i); Mlist.append(M)
    if not M: cnt['no_mapped_content'] += 1
cnt_err = Counter(); has_tri = Counter()
# restricted pool: captions with a PSG gold image; candidates = PSG images only (baseline and filtered use the same pool)
R = torch.tensor(rows_eval, device=DEV); Sr = S.index_select(0, R).masked_fill(~cand.unsqueeze(0), float('-inf'))
pos = Sr.gather(1, io.index_select(0, R).view(-1, 1))
contain = torch.zeros_like(Sr, dtype=torch.bool)
cls_sets = [k if k is not None else set() for k in cls_te]
for a, M in enumerate(Mlist):
    if M: contain[a] = torch.tensor([M <= k for k in cls_sets], device=DEV)
    else: contain[a] = cand
def rk(L):
    neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io.index_select(0, R)] = False
    g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
    return {f't2iR{k}': float(((k - g) / (t + 1)).clamp(0, 1).mean()) for k in (1, 5, 10)}
res['full_t2iR1'] = float((S.argmax(1) == io).float().mean())   # sanity: unrestricted top-1 (benchmark-comparable up to ties)
res['gold_masked_frac'] = float((~cand.index_select(0, io.index_select(0, R))).float().mean())   # must be 0
res['restricted_baseline'] = rk(Sr)
res['content_filtered'] = rk(Sr.masked_fill(~contain, float('-inf')))
t1 = Sr.argmax(1).cpu().numpy()
for a, i in enumerate(rows_eval):
    g, M = img_of[i], Mlist[a]
    if t1[a] == g: cnt_err['correct'] += 1; continue
    if not M: cnt_err['err_unmapped'] += 1; continue
    kind = 'err_missing' if not M <= cls_sets[t1[a]] else 'err_present'
    cnt_err[kind] += 1
    has_tri[(kind, len(REGISTRY.get(id(caps[i][1]), ([], []))[1]) > 0)] += 1
res['counts'] = dict(cnt); res['errors'] = dict(cnt_err)
res['errors_by_caption_has_relation'] = {f'{k}_{"rel" if r else "norel"}': v for (k, r), v in has_tri.items()}
e = cnt_err['err_missing'] + cnt_err['err_present']
res['share_missing_of_mapped_errors'] = cnt_err['err_missing'] / max(1, e)
# chance reference: P(a random other PSG image contains M), averaged over the mapped captions
res['chance_contains_M'] = float(np.mean([(contain[a].sum().item() - 1) / max(1, psg_img.sum() - 1) for a, M in enumerate(Mlist) if M]))
print(json.dumps({k: v for k, v in res.items() if k != 'class_map_examples'}, indent=1), flush=True)
json.dump(res, open(out, 'x'), indent=1)
