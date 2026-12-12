"""Step 7D: caption relation graph from a stored pregroup diagram (list of (word, wire ids, types); types 'n', 's', 'p', 'out', ...).
Head nouns = words of type exactly ['n']. Relation words = words with an 's' or 'p' leg or with >= 3 legs, except [n, n] (determiners,
adjectives) and auxiliaries. Arguments: BFS over shared wires through non-noun words; subject = nearest reachable noun left of the
relation word (path length, then position), object = nearest reachable noun to its right. Triples closing a cycle in the noun graph
are dropped (forest). Returns (nouns: [(position, word)], triples: [(subject noun index, relation word, object noun index)])."""
from collections import defaultdict, deque

AUX = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'am', 'has', 'have', 'had', 'does', 'do', 'did', "'s", 'there', 'that',
       'which', 'who', 'and', 'or', 'while', 'as', 'it', 'its', 'their', 'his', 'her'}

def caption_graph(diagram):
    words = [w for w, _, _ in diagram]
    legs = defaultdict(list)   # wire -> [word positions]
    for i, (_, idx, _) in enumerate(diagram):
        for x in idx: legs[x].append(i)
    is_noun = [list(t) == ['n'] for _, _, t in diagram]
    nouns = [i for i, f in enumerate(is_noun) if f]
    nidx = {p: k for k, p in enumerate(nouns)}
    def reach(start):   # BFS from word `start` through non-noun words: {noun position: distance}
        dist, seen, q = {}, {start}, deque([(start, 0)])
        while q:
            i, d = q.popleft()
            for x in diagram[i][1]:
                for j in legs[x]:
                    if j in seen: continue
                    seen.add(j)
                    if is_noun[j]: dist[j] = d + 1
                    else: q.append((j, d + 1))
        return dist
    triples, parent = [], list(range(len(nouns)))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, (w, idx, t) in enumerate(diagram):
        t = list(t)
        if is_noun[i] or w.lower() in AUX or t == ['n', 'n']: continue
        if not ('s' in t or 'p' in t or len(t) >= 3): continue
        d = reach(i)
        left = [p for p in d if p < i]; right = [p for p in d if p > i]
        if not left or not right: continue
        s = min(left, key=lambda p: (d[p], i - p)); o = min(right, key=lambda p: (d[p], p - i))
        a, b = find(nidx[s]), find(nidx[o])
        if a == b: continue
        parent[a] = b; triples.append((nidx[s], w, nidx[o]))
    return [(p, words[p]) for p in nouns], triples


NONADJ = AUX | {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'several', 'many', 'some', 'few', 'other',
                'another', 'each', 'every', 'all', 'both', 'no', 'this', 'these', 'those', 'my', 'our', 'your', 'what', 'any', 'more', 'most'}

def caption_mods(diagram):
    """Step 8: noun modifiers (adjectives, noun-noun compounds): words of type exactly [n, n] outside NONADJ, attached to the nearest
    noun reachable through non-noun words, preferring the right (English pre-nominal order). Returns [(noun index, word)], noun index
    as in caption_graph's noun list."""
    legs = defaultdict(list)
    for i, (_, idx, _) in enumerate(diagram):
        for x in idx: legs[x].append(i)
    is_noun = [list(t) == ['n'] for _, _, t in diagram]
    nidx = {p: k for k, p in enumerate(i for i, f in enumerate(is_noun) if f)}
    out = []
    for i, (w, idx, t) in enumerate(diagram):
        if list(t) != ['n', 'n'] or w.lower() in NONADJ: continue
        dist, seen, q = {}, {i}, deque([(i, 0)])
        while q:
            a, d = q.popleft()
            for x in diagram[a][1]:
                for j in legs[x]:
                    if j in seen: continue
                    seen.add(j)
                    if is_noun[j]: dist[j] = d + 1
                    else: q.append((j, d + 1))
        if not dist: continue
        right = [p for p in dist if p > i]
        p = min(right or list(dist), key=lambda p: (dist[p], abs(p - i)))
        out.append((nidx[p], w))
    return out



# step 14 (diagnosis #4; vision.caption_clean: list of 'of' | 'pron' | 'with'; default off = graphs unchanged): rewrite the triples of
# caption_graph; the noun list (and so MODS indices, alignment, normalisation) is unchanged.
#  of:   (a, 'of', b) with a a measure / collective / part / framing noun ("a group of people", "the top of a cake") -> dropped, and every
#        other triple endpoint a -> b (self-loops dropped)
#  pron: triples with a pronoun argument dropped;  with: 'with' triples dropped (mostly possession / attribute, not a scene relation)
OF_HEADS = {'group', 'groups', 'bunch', 'bunches', 'couple', 'pair', 'pairs', 'lot', 'lots', 'number', 'herd', 'flock', 'crowd', 'team',
            'row', 'rows', 'line', 'lines', 'stack', 'stacks', 'pile', 'piles', 'set', 'variety', 'assortment', 'collection', 'kind', 'type',
            'slice', 'slices', 'piece', 'pieces', 'side', 'top', 'front', 'back', 'middle', 'edge', 'end', 'corner', 'view', 'close', 'picture',
            'photo', 'photograph', 'image', 'shot', 'display', 'array', 'handful', 'bit', 'part', 'half', 'herds', 'flocks', 'fleet', 'cluster'}
PRON = {'it', 'they', 'them', 'he', 'she', 'him', 'her', 'itself', 'himself', 'herself', 'themselves', 'something', 'someone', 'one',
        'this', 'that', 'these', 'those', 'each', 'other', 'others'}
CLEAN, CLEAN_STATS = set(), {}

def clean_graph(g, opts):
    nouns, tr = g
    w = [x.lower() for _, x in nouns]
    tr = list(tr)
    if 'of' in opts:
        redir = {a: b for a, r, b in tr if r.lower() == 'of' and w[a] in OF_HEADS}
        if redir:
            CLEAN_STATS['of_collapsed'] = CLEAN_STATS.get('of_collapsed', 0) + len(redir)
            def f(a):
                seen = set()
                while a in redir and a not in seen: seen.add(a); a = redir[a]
                return a
            tr = [(f(a), r, f(b)) for a, r, b in tr if not (r.lower() == 'of' and a in redir)]
            tr = [(a, r, b) for a, r, b in tr if a != b]
    if 'pron' in opts:
        n0 = len(tr); tr = [(a, r, b) for a, r, b in tr if w[a] not in PRON and w[b] not in PRON]
        CLEAN_STATS['pron_dropped'] = CLEAN_STATS.get('pron_dropped', 0) + n0 - len(tr)
    if 'with' in opts:
        n0 = len(tr); tr = [(a, r, b) for a, r, b in tr if r.lower() != 'with']
        CLEAN_STATS['with_dropped'] = CLEAN_STATS.get('with_dropped', 0) + n0 - len(tr)
    CLEAN_STATS['triples_before'] = CLEAN_STATS.get('triples_before', 0) + len(g[1]); CLEAN_STATS['triples_after'] = CLEAN_STATS.get('triples_after', 0) + len(tr)
    return nouns, tr

def _graph(d):
    g = caption_graph(d)
    return clean_graph(g, CLEAN) if CLEAN else g

# registry: id(compiled symbols list of one caption) -> caption graph; filled by DataEngine.compile_text (vision.struct_readout)
REGISTRY = {}
MODS = {}   # step 8: id(symbols) -> caption_mods
WORDS = {}   # step 8 (captioner control): id(symbols) -> lower-cased word sequence of the diagram

def register_frame(df):
    # every '<x>_symbols' column with a matching '<x>_diagram' column: one graph per compiled caption object
    n = 0
    for col in df.columns:
        if not col.endswith('_symbols'): continue
        dcol = col[:-len('_symbols')] + '_diagram'
        if dcol not in df.columns: continue
        for syms, diag in zip(df[col], df[dcol]):
            if isinstance(syms, float) or syms is None: continue
            if syms and isinstance(syms[0], list):   # nested: several captions per row
                for s_, d_ in zip(syms, diag): REGISTRY[id(s_)] = _graph(d_); MODS[id(s_)] = caption_mods(d_); WORDS[id(s_)] = [w.lower() for w, _, _ in d_]; n += 1
            else:
                REGISTRY[id(syms)] = _graph(diag); MODS[id(syms)] = caption_mods(diag); WORDS[id(syms)] = [w.lower() for w, _, _ in diag]; n += 1
    return n
