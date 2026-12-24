"""parses v2 of every set in struct.pkl (GG_STRUCT=2): relational modifiers stay in the predicate, 'left' keeps its own word.  Same diagrams, same order; -> out/gg/struct2.pkl, lemmas2.json"""
import os, sys, json, pickle, collections; os.environ['GG_STRUCT'] = '2'; sys.path.insert(0, os.path.dirname(__file__)); import structure as S; from multiprocessing import Pool; assert S.KEEP_REL_MODS
D = 'data/'; lm = json.load(open('out/gg/lemmas.json')); lm['p']['left'] = 'left'; json.dump(lm, open('out/gg/lemmas2.json', 'w')); S.set_lemmas(lm); old = pickle.load(open('out/gg/struct.pkl', 'rb'))
def many(ds): return [S.struct(d) for d in ds]
if __name__ == '__main__':
    st = {}; pool = Pool(8)
    for k, f in (('train', 'mscoco/processed/tn/train.pkl'), ('val', 'mscoco/processed/tn/val_holdout.pkl'), ('coco5k', 'mscoco/processed/validation.pkl')): st[k] = pool.map(many, list(pickle.load(open(D + f, 'rb'))['captions_diagram']), chunksize=500)
    for k, f, a, b in (('svo_swap_full', 'svo-probes/processed/swap_full.pkl', 'corrected_sentence', 'swapped_sentence'), ('svo_swap95', 'svo-probes/processed/swap.pkl', 'corrected_sentence', 'swapped_sentence'), ('svo_test', 'svo-probes/processed/test.pkl', 'corrected_sentence', None),
                       ('aro_rel', 'aro/processed/test_rel.pkl', 'true_caption', 'false_caption'), ('aro_att', 'aro/processed/test_att.pkl', 'true_caption', 'false_caption')):
        df = pickle.load(open(D + f, 'rb')); st[k] = {'pos': many(df[a + '_diagram'])}
        if b: st[k]['neg'] = many(df[b + '_diagram'])
    fl = lambda s: [x for ss in s for x in ss] if isinstance(s, list) else s['pos']
    for k in st: a, b = fl(old[k]), fl(st[k]); assert len(a) == len(b); print(k, len(b), 'captions changed', sum(x != y for x, y in zip(a, b)), 'left/right predicates', sum(bool({'left', 'right'} & set(p.split())) for s in b for _, p, _ in s['frames']), flush=True)
    assert set(st) == set(old), set(old) - set(st); pickle.dump(st, open('out/gg/struct2.pkl', 'wb')); print('STRUCT2 DONE')
