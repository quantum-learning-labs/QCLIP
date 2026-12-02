"""Step 8A: readings of the literal score for retrieval (LiteralReadout checkpoints). Per caption x image, over the caption's modelled
words: pmi_sum = sum (log P(w|rest,I) - log prior_w) (the trained arm's default), pmi_mean = pmi_sum / n_words, lp_sum = sum log P(w|rest,I)
(no prior correction), lp_mean. text->image ranks are identical for sum and mean (per-caption constant); image->text differs.
Also: + gamma*S + pooled (the InfoNCE arm's logit) when the arm has nce. Selection on val; test reported for every reading.
  PYTHONPATH=. python tools/tn/s8_lit_eval.py <out.json> <ckpt.pt>"""
import sys, json, torch
import numpy as np, pandas as pd
from pathlib import Path
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp, CheckpointManager
from modules.data_pipeline.engine import DataEngine
from modules.models.fusion.engine import MMEvaluator

out, ck = sys.argv[1], sys.argv[2]
config, DEV, SEED = setup_exp(str(Path(ck).parent / 'config.yaml'))
ansatz, image_model, text_model, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(text_model, pd.concat([tr, va], ignore_index=True)); de.image_init(image_model)
CheckpointManager.load_model(ck, image_model, text_model, DEV)
text_model.to(DEV).eval(); image_model.to(DEV).eval(); st = image_model.struct
ev = MMEvaluator(image_model, text_model, DEV); mapper = load_obj(config['dataset']['eval_mapper'])

def recall(L, img_of):   # L captions x images; tie-neutral expected recall, both directions -> dict + rsum
    io = torch.from_numpy(img_of).to(L.device); pos = L.gather(1, io.view(-1, 1))
    neg = torch.ones_like(L, dtype=torch.bool); neg[torch.arange(len(L)), io] = False
    r = {}
    for k in (1, 5, 10):
        g = ((L > pos) & neg).sum(1).double(); t = ((L == pos) & neg).sum(1).double()
        r[f't2iR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    Lt = L.T; posm = ~neg.T; best = Lt.masked_fill(~posm, float('-inf')).amax(1, keepdim=True)
    for k in (1, 5, 10):
        g = ((Lt > best) & ~posm).sum(1).double(); t = ((Lt == best) & ~posm).sum(1).double()
        r[f'i2tR{k}'] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
    r['rsum'] = 100 * sum(r.values()); return r

@torch.no_grad()
def readings(df, split):
    I, C, imgs, caps, img_of = [], [], [], [], []; gi = 0
    for batch in de.get_loader(df, split=split):
        ib, tb = mapper(batch); imgs.append(ib)
        if getattr(st, 'nce', False): I.append(ev._encode_img(ib))
        pay = []
        for cs in tb:
            if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
            for c in cs: pay.append((c[0], c[1])); img_of.append(gi)
            gi += 1
        if getattr(st, 'nce', False): C.append(ev._encode_txt(pay))
        caps += pay
    X = torch.cat(imgs).to(DEV); img_of = np.array(img_of); Bi = len(X)
    acc = {k: torch.zeros(len(caps), Bi, device=DEV) for k in ('pmi', 'lp')}; n = torch.zeros(len(caps), device=DEV); S = torch.zeros(len(caps), Bi, device=DEV)
    for j in range(0, len(caps), 64):
        cj = caps[j:j + 64]; Sj, d = st._contract(cj, X, cav=True)
        S[j:j + 64] = st.gamma * Sj
        if d is None: continue
        for lp, lpr, ci, _ in st._terms(d):
            acc['lp'][j:j + 64].index_add_(0, ci, lp); acc['pmi'][j:j + 64].index_add_(0, ci, lp - lpr.unsqueeze(1))
            n[j:j + 64].index_add_(0, ci, torch.ones_like(ci, dtype=n.dtype))
    m = n.clamp_min(1).unsqueeze(1)
    R = {'pmi_sum': acc['pmi'], 'pmi_mean': acc['pmi'] / m, 'lp_sum': acc['lp'], 'lp_mean': acc['lp'] / m}
    if getattr(st, 'nce', False):
        pooled = ev._readout(torch.cat(C) @ torch.cat(I).conj().T)
        R['nce_logit'] = pooled + S; R['nce_logit+pmi_mean'] = pooled + S + R['pmi_mean']
    res = {k: recall(v, img_of) for k, v in R.items()}
    res['_words_per_caption'] = float(n.mean()); res['_captions_without_words'] = float((n == 0).float().mean())
    return res

res = {'ckpt': ck}
te = de.compile_text('coco_psg')
text_model.extend_symbols([v for c in te.columns if c.endswith('_symbols') for v in te[c].tolist() if not isinstance(v, float)], seed=SEED)
res['val'] = readings(va, 'val'); res['test'] = readings(te, 'coco_psg')
for sp in ('val', 'test'):
    print(sp, {k: round(v['rsum'], 1) if isinstance(v, dict) else v for k, v in res[sp].items()}, flush=True)
json.dump(res, open(out, 'x'), indent=1)
