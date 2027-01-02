"""Fact-level admissibility for the regrouping test (sealed2 audit, 2 Jan 2027).
A fact is true of an instance if it is labelled there or is generic (g >= tau). An alternative grouping is a valid negative iff
NO assignment of its two groups to the two instances makes every fact true.  D_fl = L(true) - mean over admissible alternatives
of L(alternative); an alternative of a 2+2 item is the sum of its two pair scores, of a 2+1 item the one pair score (J* only).
With every alternative admissible D_fl equals D (2+2) and D3 (2+1).
Rule v2 (rule_fl2.py) writes 'alts_fl2' plus 'true_fl2' (merged duplicates leave the true groups): select it with field / FL_FIELD=alts_fl2."""
import json, os, torch
PA = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]          # column order of the pair scores, as in dis_marks / um_diag
TRUE = {'22': [[0, 1], [2, 3]], '21': [[0, 1], [2]]}
ALTS = {'22': [[[0, 2], [1, 3]], [[0, 3], [1, 2]]], '21': [[[0, 2], [1]], [[1, 2], [0]]]}

def kind_of(x): return x.get('kind', '22')                     # dev (fresh2) items carry no 'kind': all 2+2
def inst_of(x): return [f.get('inst', 0 if k < 2 else 1) for k, f in enumerate(x['facts'])]

def admissible(alt, inst, labelled, keys, generic):
    """alt: two groups of fact indices; inst[i]: instance fact i belongs to; labelled[k]: fact keys labelled on instance k;
    keys[i]: key of fact i; generic[i]: bool"""
    true_on = lambda i, k: inst[i] == k or keys[i] in labelled[k] or generic[i]
    return not any(all(true_on(i, a) for i in alt[0]) and all(true_on(i, 1 - a) for i in alt[1]) for a in (0, 1))

def weights(items, fl=False, field='alts_fl'):
    """-> W [N, 6] float64 with D = (L * W).sum(1) over the pair columns PA, and keep [N] bool (False: no admissible alternative).
    fl=False (default) ignores 'alts_fl' and gives the original D / D3.  field: which alternatives to use; 'true_...' of the same suffix, if
    present, replaces the true grouping (original fact indices)."""
    W = torch.zeros(len(items), 6, dtype=torch.float64); keep = torch.ones(len(items), dtype=torch.bool)
    col = lambda g: PA.index(tuple(sorted(g)))
    for n, x in enumerate(items):
        k = kind_of(x); alts = x[field] if fl else ALTS[k]; true = x.get(field.replace('alts', 'true'), TRUE[k]) if fl else TRUE[k]
        if not alts: keep[n] = False; continue
        for g in true:
            if len(g) == 2: W[n, col(g)] += 1.
        for a in alts:
            for g in a:
                if len(g) == 2: W[n, col(g)] -= 1. / len(alts)
    return W, keep

def fl_subset(I, path, field=None):
    """I: harness dict (ids, per-item tensors / lists). -> the items kept by the _fl file at path, with 'w' = their weights (field: default env FL_FIELD, else alts_fl)"""
    field = field or os.environ.get('FL_FIELD', 'alts_fl')
    z = json.load(open(path)); z = z['items'] if isinstance(z, dict) else z; by = {x['i']: x for x in z}
    W, keep = weights([by[i] for i in I['ids']], fl=True, field=field); ix = keep.nonzero()[:, 0]
    out = {k: (v[ix] if torch.is_tensor(v) else [v[j] for j in ix.tolist()]) for k, v in I.items()}
    out['w'] = W[ix]; print(f'FL items {path} [{field}]: kept {len(ix)} of {len(keep)}', flush=True); return out
