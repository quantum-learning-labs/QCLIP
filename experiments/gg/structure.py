"""Grounded generation (GG): caption structure = nouns (+ modifiers) and (subject, predicate, object) frames, from the stored pregroup
diagrams (same parser output as the TN steps; modules/models/fusion/caption_graph.py gives the noun list and the argument triples).

Frame predicate = the caption words strictly between the subject and object nouns, minus auxiliaries/determiners and minus the object's
pre-nominal modifiers ("is riding a red horse" -> "ride"; "is to the left of" -> "to left of"). Relational nouns (left, top, front, ...)
are folded into the predicate: (a, to, left) + (left, of, b) -> (a, "to left of", b). If the span contains another noun the predicate is
the relation word of the triple. Words are lemmatised with a vocabulary-level spaCy map (built once, cached).

struct(diagram) -> dict(nouns=[lemma], mods=[[lemma,...] per noun], frames=[(subj noun idx, predicate string, obj noun idx)])"""
import os, re
from collections import defaultdict, deque
from modules.models.fusion.caption_graph import caption_graph, AUX, NONADJ

DET = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'am', 'there', "'s", 'its', 'their', 'his', 'her', 'it'}
REL_NOUNS = {'left', 'right', 'top', 'front', 'back', 'side', 'middle', 'bottom', 'edge', 'end', 'corner', 'center', 'centre', 'inside',
             'outside', 'behind', 'rear', 'underside', 'background', 'foreground'}
KEEP_REL_MODS = os.environ.get('GG_STRUCT') == '2'      # structures v2 (2026-12-24); v1 dropped these words
LEMMA = {'n': {}, 'p': {}}   # filled by set_lemmas: role ('n' nouns/modifiers, 'p' predicate tokens) -> {word: lemma}; identity if missing


def set_lemmas(m):
    LEMMA['n'] = dict(m.get('n', {})); LEMMA['p'] = dict(m.get('p', {}))


def lem(w, role='n'):
    w = w.lower()
    return LEMMA[role].get(w, w)


def _mods_pos(diagram, is_noun):
    """caption_mods logic, returning (noun position, modifier position)."""
    legs = defaultdict(list)
    for i, (_, idx, _) in enumerate(diagram):
        for x in idx: legs[x].append(i)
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
        out.append((p, i))
    return out


def forward(diagram, caption):
    """diagram with its words in caption order.  text_processor.text2diagram emits them right to left (SugarCrepe, Winoground, VG regions); COCO / ARO / SVO files are
    stored left to right.  struct() reads direction off the positions, so the order is checked against the caption, never assumed."""
    w = re.sub(r"[^\w\s]", '', str(caption).lower()).split(); pos = [w.index(x) for x in (re.sub(r"[^\w\s]", '', a.lower()) for a, _, _ in diagram) if w.count(x) == 1]
    up = sum(b > a for a, b in zip(pos, pos[1:])); dn = sum(b < a for a, b in zip(pos, pos[1:]))
    return list(diagram)[::-1] if dn > up else list(diagram)


def struct(diagram):
    words = [w.lower() for w, _, _ in diagram]
    is_noun = [list(t) == ['n'] for _, _, t in diagram]
    nouns, triples = caption_graph(diagram)
    npos = [p for p, _ in nouns]
    mods = _mods_pos(diagram, is_noun)
    # a modifier of a relational noun belongs to the relation ("on the LEFT side of"), not to an object: it stays in the predicate (KEEP_REL_MODS)
    relmods = {m for p, m in mods if words[p] in REL_NOUNS} if KEEP_REL_MODS else set()
    modpos = {m for _, m in mods} - relmods
    # fold relational nouns into frames
    rel = [k for k, p in enumerate(npos) if words[p] in REL_NOUNS]
    tr = list(triples); folded = set()
    for b in rel:
        ins = [t for t in tr if t[2] == b]; outs = [t for t in tr if t[0] == b]
        if len(ins) == 1 and len(outs) == 1:
            (a, r1, _), (_, r2, c) = ins[0], outs[0]
            tr = [t for t in tr if t is not ins[0] and t is not outs[0]] + [(a, ('fold', r1, b, r2), c)]; folded.add(b)
    keep = [k for k in range(len(npos)) if k not in folded]
    remap = {k: i for i, k in enumerate(keep)}
    def rname(r):
        return lem(r, 'p') if isinstance(r, str) else ' '.join([rname(r[1]), words[npos[r[2]]], rname(r[3])])
    frames = []
    for a, r, c in tr:
        if a not in remap or c not in remap: continue
        pa, pc = npos[a], npos[c]
        lo, hi = min(pa, pc), max(pa, pc)
        span = [i for i in range(lo + 1, hi) if words[i] not in DET and i not in modpos]
        if any(is_noun[i] and words[i] not in REL_NOUNS for i in span) or not span:
            pred = rname(r)
        else:
            pred = ' '.join(lem(words[i], 'p') for i in span)
        if pa > pc: continue   # passive / right-to-left attachments: skipped (subject must precede object)
        frames.append((remap[a], pred, remap[c]))
    nm = [[] for _ in keep]
    for p, m in mods:
        k = npos.index(p)
        if k in remap: nm[remap[k]].append(lem(words[m]))
    return dict(nouns=[lem(words[npos[k]]) for k in keep], mods=nm, frames=frames)


def build_lemmas(words_by_role, nlp):
    """words_by_role: {'n': set, 'p': set} -> {'n': {word: lemma}, 'p': {...}} from short templates (vocabulary-level, deterministic).
    Predicate tokens: verbs -> verb lemma, everything else unchanged."""
    out = {'n': {}, 'p': {}}
    for w in words_by_role.get('n', ()):
        d = nlp(f'the {w}'); out['n'][w] = d[-1].lemma_.lower() if len(d) == 2 else w
    for w in words_by_role.get('p', ()):
        d = nlp(f'he is {w} it' if w.endswith('ing') else f'he {w} it')
        if len(d) != (4 if w.endswith('ing') else 3): out['p'][w] = w; continue
        t = d[2] if w.endswith('ing') else d[1]
        out['p'][w] = t.lemma_.lower() if t.pos_ in ('VERB', 'AUX') else w
    return out
