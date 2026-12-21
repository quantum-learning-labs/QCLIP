"""GG phase 0: caption structures for train/val/test sets + audits (ARO/COCO image overlap, parse/frame coverage, clean-swap rate,
REACT site counts). Writes out/gg/struct.pkl ({dataset: list of per-caption struct dicts, aligned with the dataframe}), out/gg/lemmas.json,
out/gg/audit.json.   PYTHONPATH=. python experiments/gg/prep.py"""
import json, pickle, collections, os, sys
import torch, spacy
sys.path.insert(0, os.path.dirname(__file__))
import structure as S

OUT = 'out/gg'; os.makedirs(OUT, exist_ok=True)
D = 'data/'
coco = {'train': D + 'mscoco/processed/tn/train.pkl', 'val': D + 'mscoco/processed/tn/val_holdout.pkl', 'coco5k': D + 'mscoco/processed/validation.pkl'}
pairs = {'svo_swap_full': (D + 'svo-probes/processed/swap_full.pkl', 'corrected_sentence_diagram', 'swapped_sentence_diagram'),
         'svo_swap95': (D + 'svo-probes/processed/swap.pkl', 'corrected_sentence_diagram', 'swapped_sentence_diagram'),
         'svo_test': (D + 'svo-probes/processed/test.pkl', 'corrected_sentence_diagram', None),
         'aro_rel': (D + 'aro/processed/test_rel.pkl', 'true_caption_diagram', 'false_caption_diagram'),
         'aro_att': (D + 'aro/processed/test_att.pkl', 'true_caption_diagram', 'false_caption_diagram')}
dfs = {k: pickle.load(open(v, 'rb')) for k, v in coco.items()}
pdfs = {k: pickle.load(open(v[0], 'rb')) for k, v in pairs.items()}

def all_diagrams():
    for k, df in dfs.items():
        for ds in df['captions_diagram']:
            for d in ds: yield k, d
    for k, (f, a, b) in pairs.items():
        for c in (a, b):
            if c is None or c not in pdfs[k].columns: continue
            for d in pdfs[k][c]: yield k, d

# pass 1: raw words by role -> lemma map
S.set_lemmas({})
roles = {'n': set(), 'p': set()}
for _, d in all_diagrams():
    st = S.struct(d)
    roles['n'].update(st['nouns']); roles['n'].update(m for ms in st['mods'] for m in ms)
    for _, p, _ in st['frames']: roles['p'].update(p.split())
print('vocab sizes', {k: len(v) for k, v in roles.items()}, flush=True)
nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
lem = S.build_lemmas(roles, nlp)
json.dump(lem, open(f'{OUT}/lemmas.json', 'w'))
S.set_lemmas(lem)

# pass 2: structures
st = {}
for k, df in dfs.items():
    st[k] = [[S.struct(d) for d in ds] for ds in df['captions_diagram']]
for k, (f, a, b) in pairs.items():
    st[k] = {'pos': [S.struct(d) for d in pdfs[k][a]]}
    if b is not None and b in pdfs[k].columns: st[k]['neg'] = [S.struct(d) for d in pdfs[k][b]]
pickle.dump(st, open(f'{OUT}/struct.pkl', 'wb'))
print('structures written', flush=True)

audit = {}
def cov(lst):
    n = len(lst); c = collections.Counter()
    for s in lst:
        c['noun>=1'] += len(s['nouns']) >= 1; c['frame>=1'] += len(s['frames']) >= 1; c['mod>=1'] += any(s['mods'])
        c['nouns'] += len(s['nouns']); c['frames'] += len(s['frames'])
    return {k: v / n for k, v in c.items()} | {'n': n}
for k in dfs: audit[f'cov_{k}'] = cov([s for ss in st[k] for s in ss])
for k in pairs: audit[f'cov_{k}'] = cov(st[k]['pos'])

def swap_kind(p, q):
    """'role': same nouns (multiset) and the same predicates with subject/object exchanged; 'mod': same nouns, modifiers permuted
    across nouns; else 'other'."""
    if sorted(p['nouns']) != sorted(q['nouns']): return 'nouns_differ'
    fp = sorted((p['nouns'][a], r, p['nouns'][b]) for a, r, b in p['frames']); fq = sorted((q['nouns'][a], r, q['nouns'][b]) for a, r, b in q['frames'])
    mp = sorted((n, tuple(sorted(m))) for n, m in zip(p['nouns'], p['mods'])); mq = sorted((n, tuple(sorted(m))) for n, m in zip(q['nouns'], q['mods']))
    if fp != fq and sorted((b, r, a) for a, r, b in fp) == fq and mp == mq: return 'role'
    if fp == fq and mp != mq and sorted(x for _, m in mp for x in m) == sorted(x for _, m in mq for x in m): return 'mod'
    if fp == fq and mp == mq: return 'identical'
    return 'other'
for k in pairs:
    if 'neg' in st[k]:
        c = collections.Counter(swap_kind(p, q) for p, q in zip(st[k]['pos'], st[k]['neg'])); n = sum(c.values())
        audit[f'swap_{k}'] = {kk: v / n for kk, v in c.items()}
pred = collections.Counter(p for ss in st['train'] for s in ss for _, p, _ in s['frames'])
ptok = collections.Counter(t for ss in st['train'] for s in ss for _, p, _ in s['frames'] for t in p.split())
audit['train_pred_tokens'] = {'distinct': len(ptok), 'top2000_mass': sum(v for _, v in ptok.most_common(2000)) / sum(ptok.values()), 'top40': ptok.most_common(40)}
vt = {w for w, _ in ptok.most_common(2000)}
audit['train_predicates'] = {'distinct': len(pred), 'top30': pred.most_common(30),
                             'top1000_mass': sum(v for _, v in pred.most_common(1000)) / max(1, sum(pred.values()))}
nounc = collections.Counter(n for ss in st['train'] for s in ss for n in s['nouns'])
modc = collections.Counter(m for ss in st['train'] for s in ss for ms in s['mods'] for m in ms)
audit['train_nouns'] = {'distinct': len(nounc), 'top3000_mass': sum(v for _, v in nounc.most_common(3000)) / sum(nounc.values())}
audit['train_mods'] = {'distinct': len(modc), 'top2000_mass': sum(v for _, v in modc.most_common(2000)) / sum(modc.values())}
# test vocabulary coverage by the train top-K vocabularies
vn = {w for w, _ in nounc.most_common(3000)}; vm = {w for w, _ in modc.most_common(2000)}; vp = {w for w, _ in pred.most_common(1000)}
for k in pairs:
    ss = st[k]['pos']
    audit[f'oov_{k}'] = {'noun': sum(n not in vn for s in ss for n in s['nouns']) / max(1, sum(len(s['nouns']) for s in ss)),
                         'mod': sum(m not in vm for s in ss for ms in s['mods'] for m in ms) / max(1, sum(len(ms) for s in ss for ms in s['mods'])),
                         'pred': sum(p not in vp for s in ss for _, p, _ in s['frames']) / max(1, sum(len(s['frames']) for s in ss)),
                         'pred_token': sum(t not in vt for s in ss for _, p, _ in s['frames'] for t in p.split()) / max(1, sum(len(p.split()) for s in ss for _, p, _ in s['frames']))}
# examples
audit['examples'] = {k: [(str(pdfs[k].iloc[i][pairs[k][1].replace('_diagram', '')]) if pairs[k][1].replace('_diagram', '') in pdfs[k].columns else '',
                          st[k]['pos'][i], st[k]['neg'][i] if 'neg' in st[k] else None) for i in range(0, len(st[k]['pos']), max(1, len(st[k]['pos']) // 6))]
                     for k in pairs}

# ARO image overlap with COCO train (VG coco_id)
vg = json.load(open(D + 'vg/raw/image_data.json'))
vg2coco = {int(r['image_id']): int(r['coco_id']) for r in vg if r.get('coco_id')}
aro_ids = set(int(x) for x in pdfs['aro_rel']['image_id']) | set(int(x) for x in pdfs['aro_att']['image_id'])
aro_coco = {vg2coco[i] for i in aro_ids if i in vg2coco}
trn = set(int(x) for x in dfs['train']['image_id']) | set(int(x) for x in dfs['val']['image_id'])
c5k = set(int(x) for x in dfs['coco5k']['image_id'])
ov = sorted(aro_coco & trn)
audit['aro_overlap'] = {'aro_images': len(aro_ids), 'aro_with_coco_id': len(aro_coco), 'in_coco_train_or_valholdout': len(ov),
                        'in_coco_val2017': len(aro_coco & c5k),
                        'aro_items_rel_affected': int(sum(vg2coco.get(int(i), -1) in set(ov) for i in pdfs['aro_rel']['image_id'])),
                        'aro_items_att_affected': int(sum(vg2coco.get(int(i), -1) in set(ov) for i in pdfs['aro_att']['image_id']))}
json.dump(ov, open(f'{OUT}/aro_overlap_coco_ids.json', 'w'))

# REACT sites per image
for f in ('graphs_train', 'graphs_eval'):
    G = torch.load(D + f'react/{f}.pt', map_location='cpu', weights_only=False)
    n = (G['obj_start'][1:] - G['obj_start'][:-1]).float(); ds = collections.Counter(G['dataset'])
    audit[f'sites_{f}'] = {'images': len(n), 'mean': n.mean().item(), 'median': n.median().item(), 'p90': n.quantile(.9).item(),
                           'zero': (n == 0).float().mean().item(), 'datasets': dict(ds)}
json.dump(audit, open(f'{OUT}/audit.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in audit.items() if k != 'examples'}, indent=1, default=str))
