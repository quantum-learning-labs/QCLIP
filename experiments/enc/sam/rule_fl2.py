"""Fact-level "true of both" rule, version 2 (user-approved, 2 Jan 2027).  A fact (p, o) on an item with noun N is true of both if
(P) possession predicate and the head noun of o is a WordNet 3.0 part of N (for living N: any body part, plus hair / fur / feather / skin / spots / stripes),
(S) the head of o is a scene word, (G, variant V2) o is a bare garment, or (D) it is duplicated on the other instance.
(D) duplicates on the same instance are merged into one fact.  WordNet is read with nltk from one zip (nothing extracted)."""
import re
from nltk.data import ZipFilePathPointer
from nltk.corpus.reader.wordnet import WordNetCorpusReader
from regroup_fl import admissible, inst_of
POSS = {'has', 'have', 'with'}                       # after pn(): 'has a', 'has an', 'with the', ... are included
SCENE = set('background foreground shadow surface ground sky water shore beach sand snow dirt grass field road street sidewalk pavement floor air distance scene picture photo image area horizon'.split())
GARMENT = {'shirt', 'jacket', 'pants', 'jeans', 'blue jeans', 'hat', 'cap', 'shorts', 'shoes', 'shoe', 'outfit', 'clothes', 'helmet', 'glove', 'gloves'}
EXTRA = {'hair', 'fur', 'feather', 'skin', 'spot', 'stripe', 'spots', 'stripes', 'feathers'}
DET = {'a', 'an', 'the', 'his', 'her', 'their', 'its'}

def pn(p):
    w = p.lower().strip().split()
    while w and w[-1] in ('a', 'an', 'the'): w = w[:-1]
    return ' '.join(w)
def key_of(f):                                       # the builder's fact key (labelled-there check), unchanged
    w = f['o'].lower().strip().split(); return pn(f['p']) + '|' + (w[-1] if w else '')
def words(o): return re.sub(r"[^a-z0-9 \-]", ' ', re.sub(r"['\u2019]s\b", '', o.lower())).split()

class Rule:
    def __init__(s, zip_path):
        s.wn = WordNetCorpusReader(ZipFilePathPointer(zip_path, 'wordnet/'), None); assert s.wn.get_version() == '3.0', s.wn.get_version()
        s.body, s.living = s.wn.synset('body_part.n.01'), {s.wn.synset('organism.n.01'), s.wn.synset('person.n.01')}; s.cn, s.co = {}, {}
    def up(s, x):                                    # x and all its hypernyms (incl. instance hypernyms)
        seen, st = {x}, [x]
        while st:
            y = st.pop()
            for z in y.hypernyms() + y.instance_hypernyms():
                if z not in seen: seen.add(z); st.append(z)
        return seen
    def lemma(s, w):
        f = [x for x in s.wn._morphy(w, 'n') if x != w]; return min(f, key=len) if f else w
    def noun(s, N):
        """-> (synsets of N, parts: synset -> the synset of N / its hypernym it is a part of, living?)"""
        if N not in s.cn:
            syn = s.wn.synsets(N.strip().replace(' ', '_'), 'n') or (s.wn.synsets(words(N)[-1], 'n') if words(N) else [])
            H = set().union(*[s.up(x) for x in syn]) if syn else set(); Q = {}; st = [(p, h) for h in sorted(H) for p in h.part_meronyms()]
            while st:
                p, h = st.pop()
                if p not in Q: Q[p] = h; st += [(q, p) for q in p.part_meronyms()]
            s.cn[N] = (syn, Q, bool(H & s.living))
        return s.cn[N]
    def part(s, N, o):
        """-> None, or a string saying which route hit"""
        w = words(o)
        if not w: return None
        h = w[-1]
        if (N, h) not in s.co:
            _, Q, living = s.noun(N); X = s.wn.synsets(h, 'n'); hit = None
            for x in X:
                m = sorted(s.up(x) & set(Q))
                if m: hit = f'meronym: {x.name()} -> {m[0].name()} part of {Q[m[0]].name()}'; break
            if not hit and living:
                if h in EXTRA or s.lemma(h) in EXTRA: hit = f'living: extra word {h}'
                else:
                    b = [x for x in X if x != s.body and s.body in s.up(x)]
                    if b: hit = f'living: body part {b[0].name()}'
            s.co[N, h] = hit
        return s.co[N, h]
    def scene(s, o):
        w = words(o); return bool(w) and (w[-1] in SCENE or s.lemma(w[-1]) in SCENE)
    def dupkey(s, f):
        w = [x for x in words(f['o']) if x not in DET] or words(f['o']); return (pn(f['p']), tuple(w[:-1]) + (s.lemma(w[-1]),) if w else (f['o'],))

    def apply(s, x, labelled, garments):
        """x: item (noun, facts with p, o[, inst]); labelled: the two sets of keys labelled on the instances.
        -> dict(kind_fl2, true_fl2, alts_fl2, why_fl2, merged_fl2); fact indices are the ORIGINAL ones, merged duplicates appear in no group"""
        facts, inst = x['facts'], inst_of(x); why = [[] for _ in facts]; drop = {}; D = [s.dupkey(f) for f in facts]
        for i in range(len(facts)):
            for j in range(i + 1, len(facts)):
                if D[i] != D[j] or i in drop or j in drop: continue
                if inst[i] == inst[j]: drop[j] = i
                else: why[i].append('D'); why[j].append('D')
        for i, f in enumerate(facts):
            if pn(f['p']) in POSS and s.part(x['noun'], f['o']): why[i].append('P')
            if s.scene(f['o']): why[i].append('S')
            if garments and f['o'].lower().strip() in GARMENT: why[i].append('G')
        g = [[i for i in range(len(facts)) if inst[i] == k and i not in drop] for k in (0, 1)]
        r = dict(kind_fl2=None, true_fl2=g, alts_fl2=[], why_fl2=[''.join(sorted(set(w))) for w in why], merged_fl2=sorted([j, i] for j, i in drop.items()))
        if min(map(len, g)) < 1 or max(map(len, g)) != 2: return r          # no longer >= 2 facts on one instance and >= 1 on the other
        two, other = (g[0], g[1]) if len(g[0]) == 2 else (g[1], g[0]); a, b = two
        if len(other) == 2: c, d = other; alts = [[[a, c], [b, d]], [[a, d], [b, c]]]; r['kind_fl2'] = '22'; r['true_fl2'] = [two, other]
        else: c, = other; alts = [[[a, c], [b]], [[b, c], [a]]]; r['kind_fl2'] = '21'; r['true_fl2'] = [two, other]
        keys = [key_of(f) for f in facts]; gen = [bool(w) for w in why]
        r['alts_fl2'] = [t for t in alts if admissible(t, inst, labelled, keys, gen)]
        return r
