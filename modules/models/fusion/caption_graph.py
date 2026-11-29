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


# registry: id(compiled symbols list of one caption) -> caption graph; filled by DataEngine.compile_text (vision.struct_readout)
REGISTRY = {}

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
                for s_, d_ in zip(syms, diag): REGISTRY[id(s_)] = caption_graph(d_); n += 1
            else:
                REGISTRY[id(syms)] = caption_graph(diag); n += 1
    return n
