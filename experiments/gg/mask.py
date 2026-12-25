"""Mask pointer (reports/2026-12-25_gg_all_directions_plan.md, job 1): exact pointer over ALL rectangles of the
28 x 28 patch grid, with its references and controls.

  mask.py items               test photos (SELECT / SEALED / old), training phrases, detector boxes -> items.pt
  mask.py run <arm:seed>...   train and score (R0 R0w R2 R2d R3 R3x R3d C C2) or only score (GD G2); skips finished parts
  mask.py smoke [batches]     a few batches of every arm, scored on some old items; time, memory; saves nothing
  mask.py summary             tables for SELECT and the old items, pass marks 2 and 3, chosen arm
  mask.py final               the one scoring of SEALED (chosen arm, GD, R0, C, C2); refuses to run twice

Score of the rectangle with row interval a (h rows) and column interval b (w columns) for noun n:
  S = alpha(h, w) [sum of u_n inside - sum of links cut by the border] + rho(h, w) + g(h, w) . E'_n
and the pointer is q = softmax of S over all rectangles.
Boxes are (x0, y0, x1, y1), in patch units (0..28) in the models and as fractions of the photo in the files."""
import collections
import concurrent.futures
import functools
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FEATS, OUT, DATA, dev = '/tmp/tlimback_gg28/', 'out/gg/mask/', 'data/', 'cuda'
L, BATCH, NEG = 28, 192, -1e4
ARMS, SEEDS = ('R0', 'R0w', 'R2', 'R2d', 'R3', 'R3x', 'R3d', 'C', 'C2'), (0, 1, 2)
RECTS = ('R2', 'R2d', 'R3', 'R3x', 'R3d')
TODAY = ('GD', 'G2')                                    # caption models, scored only


# ------------------------------------------------------------------------------------------------ rectangles
class Grid:
    """All rectangles of an n x n patch grid.  T = n (n + 1) / 2 intervals per axis; region a * T + b = rows a, columns b."""
    def __init__(self, n, device='cpu', dtype=torch.float):
        ends = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
        self.lo, self.hi = torch.tensor(ends, device=device, dtype=dtype).t()
        self.T, self.count = len(ends), len(ends) ** 2
        k = torch.arange(n, device=device)
        self.J = ((k >= self.lo[:, None]) & (k < self.hi[:, None])).to(dtype)       # [T, n] patch k inside interval
        self.size = (self.hi - self.lo).long() - 1                                  # row of the size tables

    def box(self, i):
        a, b = i // self.T, i % self.T
        return torch.stack([self.lo[b], self.lo[a], self.hi[b], self.hi[a]], -1)


grid_of = functools.lru_cache(None)(Grid)


def cut(lo, hi, a, b):
    """length of the overlap of [lo, hi] and [a, b]"""
    return (torch.minimum(hi, b) - torch.maximum(lo, a)).clamp(min=0)


def profile(lo, hi, n):
    """share of each of the n rows (columns) covered by [lo, hi]: [...] -> [..., n]"""
    k = torch.arange(n, device=lo.device)
    return cut(k, k + 1, lo[..., None], hi[..., None])


def evidence(rows, cols, u, tv, th):
    """Sum of u inside minus the links cut, for all pairs of a row profile [..., A, n] and a column profile [..., B, n].
    u [..., n, n]; tv [..., n-1, n] links between rows; th [..., n, n-1] links between columns.
    Profiles are 0/1 for rectangles of the grid, shares for boxes with borders inside a patch."""
    inside = rows @ u - rows.diff(dim=-1).abs() @ tv
    return inside @ cols.mT - (rows @ th) @ cols.diff(dim=-1).abs().mT


def close(box, grid=None, extra=None):
    """IoU >= .5 of box [Q, 4] with every rectangle of the grid, then with the boxes extra [Q, K, 4] -> bool [Q, regions]"""
    x0, y0, x1, y1 = box[:, :, None].unbind(1)
    area, out = (x1 - x0) * (y1 - y0), []
    if grid is not None:
        side = grid.hi - grid.lo
        both = cut(grid.lo, grid.hi, y0, y1)[:, :, None] * cut(grid.lo, grid.hi, x0, x1)[:, None]
        out.append((both.mul_(3) >= area[..., None] + side[:, None] * side).flatten(1))     # 3 I >= A + B
    if extra is not None:
        a0, b0, a1, b1 = extra.unbind(-1)
        both = cut(a0, a1, x0, x1) * cut(b0, b1, y0, y1)
        out.append((3 * both >= area + (a1 - a0) * (b1 - b0)) & (both > 0))
    return torch.cat(out, 1)


def decode(S, grid=None, extra=None, top=512):
    """Log scores [Q, regions] -> {rule: (region [Q], box [Q, 4], pointer mass within IoU >= .5 of it [Q])}.
    Rule 'mass': among the `top` best regions the one with the most mass around it.  Rule 'best': the highest score."""
    q = S.softmax(-1)
    cand = q.topk(min(top, S.shape[1]), 1).indices
    count, boxes, mass = grid.count if grid is not None else 0, [], []
    for i, c in enumerate(cand):
        b = grid.box(c.clamp(max=count - 1)) if count else extra[i, c]
        if count and extra is not None: b = torch.where((c >= count)[:, None], extra[i, (c - count).clamp(min=0)], b)
        near = close(b, grid, None if extra is None else extra[i].expand(len(b), -1, -1))
        boxes.append(b)
        mass.append(near.to(q) @ q[i])
    boxes, mass, r = torch.stack(boxes), torch.stack(mass), torch.arange(len(S), device=S.device)
    pick = {'mass': mass.argmax(1), 'best': torch.zeros_like(r)}
    return {rule: (cand[r, j], boxes[r, j], mass[r, j]) for rule, j in pick.items()}


def area(b): return (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)


def iou(a, b):
    both = area(torch.cat([torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])], -1))
    return both / (area(a) + area(b) - both).clamp(min=1e-9)


def region_loss(S, y):
    """-log pointer mass on the right regions y; mean over the phrases that have such a region"""
    miss = torch.logsumexp(S, 1) - torch.logsumexp(S.masked_fill(~y, NEG), 1)
    return miss[y.any(1)].mean()


# ---------------------------------------------------------------------------------------------------- models
class PatchHead(nn.Module):
    """Patch states and noun vectors of the rectangle arms and the dense heads:
    u_n(x) = <head(patch x, position), E_n> + o(x) + c_n, with o the same for all nouns (as g(x) in the old pointer)"""
    def __init__(self, nouns, n=L):
        super().__init__()
        self.n, p = n, (torch.arange(n) + .5) / n * 2 - 1
        y, x = torch.meshgrid(p, p, indexing='ij')
        self.register_buffer('pos', torch.stack([y, x, y ** 2, x ** 2], -1).flatten(0, 1))
        self.norm, self.lin = nn.LayerNorm(260), nn.Linear(260, 512)
        self.conv, self.out = nn.Conv2d(512, 512, 3, padding=1, groups=512), nn.Linear(512, 256)
        self.E, self.c = nn.Embedding(nouns, 256), nn.Parameter(torch.zeros(nouns))
        nn.init.normal_(self.E.weight, std=.1)
        self.o = nn.Linear(256, 1)

    def states(self, psi):
        h = F.gelu(self.lin(self.norm(torch.cat([psi, self.pos.expand(len(psi), -1, -1)], -1))))
        return self.out(self.conv(h.mT.unflatten(2, (self.n, self.n))).flatten(2).mT)

    def noun_scores(self, h, k, n):
        """[Q, patches] for phrases (photo k, noun n); multiplied photo by photo, so h is not copied for every phrase"""
        slot = (k[:, None] == k).tril(-1).sum(1)
        E = h.new_zeros(len(h), int(slot.max()) + 1, 256).index_put((k, slot), self.E(n))
        return (E @ h.mT)[k, slot] + self.o(h).squeeze(-1)[k] + self.c[n][:, None]


def small_mlp(inputs, hidden):
    """one number per input vector, 0 at the start"""
    m = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, 1))
    nn.init.zeros_(m[2].weight)
    nn.init.zeros_(m[2].bias)
    return m


class Rects(PatchHead):
    """R2 (no links), R3 (+ photo links), R3x (links of another photo of the batch); R2d, R3d: + detector boxes as regions"""
    def __init__(self, nouns, links='', det=False, n=L):
        super().__init__(nouns, n)
        k = torch.arange(1, n + 1).float()
        self.links, self.det = links, det
        self.log_alpha = nn.Parameter(-.5 * (k[:, None] * k).log())
        self.rho = nn.Parameter(-((n + 1 - k)[:, None] * (n + 1 - k)).log())        # every size starts with the same mass
        self.g, self.Es = nn.Parameter(torch.zeros(n * n, 16)), nn.Embedding(nouns, 16)
        nn.init.normal_(self.Es.weight, std=.1)
        if links: self.link = small_mlp(256, 64)
        if det: self.bonus = small_mlp(1, 16)

    def fields(self, raw, k, n):
        """evidence u [Q, n, n], links between rows tv [Q, n-1, n], links between columns th [Q, n, n-1]"""
        square = (self.n, self.n)
        psi = F.normalize(raw, dim=-1).flatten(2)
        u = self.noun_scores(self.states(psi), k, n).unflatten(1, square)
        if not self.links: return u, u.new_zeros(len(k), self.n - 1, self.n), u.new_zeros(len(k), self.n, self.n - 1)
        if self.links == 'other':
            assert len(psi) > 1
            psi = psi.roll(1, 0)
        z = psi.unflatten(1, square) * 128 ** .5                                    # numbers of order 1
        tv, th = [self.link(z.diff(dim=d).abs()).squeeze(-1) for d in (1, 2)]
        return u, *[(t - t.mean((1, 2), keepdim=True))[k] for t in (tv, th)]

    def regions(self, u, tv, th, n, det=None):
        """log scores [Q, rectangles (+ detector boxes)]; det = boxes [Q, K, 4], valid [Q, K], detector score [Q, K]"""
        G, alpha = grid_of(self.n, u.device, u.dtype), self.log_alpha.exp()
        prior = self.rho + (self.Es(n) @ self.g.T).unflatten(1, (self.n, self.n))
        h, w = G.size[:, None], G.size
        S = (alpha[h, w] * evidence(G.J, G.J, u, tv, th) + prior[:, h, w]).flatten(1)
        if det is None: return S
        box, valid, conf = det
        rows, cols = profile(box[..., 1], box[..., 3], self.n), profile(box[..., 0], box[..., 2], self.n)
        w, h = [(box[..., i + 2] - box[..., i]).round().long().clamp(1, self.n) - 1 for i in (0, 1)]     # nearest size
        q = torch.arange(len(n), device=n.device)[:, None]
        B = alpha[h, w] * evidence(rows, cols, u, tv, th).diagonal(dim1=-2, dim2=-1) + prior[q, h, w]
        return torch.cat([S, (B + self.bonus(conf[..., None]).squeeze(-1)).masked_fill(~valid, NEG)], 1)

    def scores(self, raw, det, k, n):
        """(log scores, grid, extra boxes) for phrases (photo k, noun n)"""
        det = [d[k] for d in det] if self.det else None
        S = self.regions(*self.fields(raw, k, n), n, det)
        return S, grid_of(self.n, raw.device, raw.dtype), det[0] if self.det else None

    def loss(self, raw, det, k, n, box):
        S, grid, extra = self.scores(raw, det, k, n)
        return region_loss(S, close(box, grid, extra))


class Pointer(nn.Module):
    """R0, R0w: point2.py's best form, an MLP of the mean CLIP and DINOv2 states of 291 windows (R0: + 12 detector boxes)"""
    def __init__(self, nouns, boxes):
        super().__init__()
        import gg
        self.boxes, self.geom = boxes, gg.box_geom
        self.register_buffer('win', gg.windows() * L)
        self.g = nn.Linear(261, 1)
        self.h = nn.Sequential(nn.Linear(261, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 256))
        self.E = nn.Embedding(nouns, 256)
        nn.init.normal_(self.E.weight, std=.1)

    def scores(self, raw, det, k, n):
        b = self.win.expand(len(raw), -1, -1)
        valid = torch.ones(b.shape[:2], dtype=torch.bool, device=b.device)
        if self.boxes: b, valid = torch.cat([det[0], b], 1), torch.cat([det[1], valid], 1)
        rows, cols = profile(b[..., 1], b[..., 3], L), profile(b[..., 0], b[..., 2], L)
        w = (rows[..., None] * cols[..., None, :]).flatten(2) + 1e-6
        f = torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), raw)
        x = torch.cat([F.normalize(f, dim=-1).flatten(2), self.geom(b / L)], -1)
        S = (self.h(x)[k] @ self.E(n)[:, :, None] + self.g(x)[k]).squeeze(-1)
        return S.masked_fill(~valid[k], NEG), None, b[k]

    def loss(self, raw, det, k, n, box):
        S, _, b = self.scores(raw, det, k, n)
        return region_loss(S, close(box, None, b))


class Dense(PatchHead):
    """Ordinary dense detection head: every patch scores the noun (softmax over patches) and predicts a box.
    C: the box is class-free.  C2 (by_noun): its four sides also depend on the noun."""
    def __init__(self, nouns, by_noun=False):
        super().__init__(nouns)
        self.turn = nn.Linear(256, 4 * 256) if by_noun else None
        self.sides = nn.Linear(256, 4)
        nn.init.constant_(self.sides.bias, -1.8)                                    # start: .15 of the photo to each side
        self.register_buffer('mid', (self.pos[:, [1, 0]] + 1) / 2 * L)              # patch centres (x, y)

    def scores(self, raw, det, k, n):
        h = self.states(F.normalize(raw, dim=-1).flatten(2))
        d = self.sides(h)[k]
        if self.turn: d = d + h[k] @ self.turn(self.E(n)).unflatten(1, (256, 4))
        d = F.softplus(d) * L
        return self.noun_scores(h, k, n), None, torch.cat([self.mid - d[..., :2], self.mid + d[..., 2:]], -1).clamp(0, L)

    def loss(self, raw, det, k, n, box):
        """noun: mass on the patches in the middle half of the box; sides: L1 (fractions) + GIoU on the patches inside it"""
        S, _, b = self.scores(raw, det, k, n)
        t, centre, wh = box[:, None], (box[:, None, :2] + box[:, None, 2:]) / 2, box[:, None, 2:] - box[:, None, :2]
        off = (self.mid - centre).abs()
        own = (self.mid.floor() == centre.floor().clamp(max=L - 1)).all(-1)         # the patch that holds the centre
        middle, inside = (off <= wh / 4).all(-1) | own, (off <= wh / 2).all(-1) | own
        hull = area(torch.cat([torch.minimum(b[..., :2], t[..., :2]), torch.maximum(b[..., 2:], t[..., 2:])], -1))
        o = iou(b, t)
        union = (area(b) + area(t)) / (1 + o)
        side = (b - t).abs().sum(-1) / L + 1 - o + 1 - union / hull.clamp(min=1e-6)
        return region_loss(S, middle) + ((side * inside).sum(1) / inside.sum(1)).mean()


MODELS = {'R0': lambda v: Pointer(v, True), 'R0w': lambda v: Pointer(v, False), 'C': Dense, 'C2': lambda v: Dense(v, True), 'R2': Rects,
          'R2d': lambda v: Rects(v, det=True),
          'R3': lambda v: Rects(v, 'own'), 'R3x': lambda v: Rects(v, 'other'), 'R3d': lambda v: Rects(v, 'own', True)}


# ------------------------------------------------------------------------------------------------------ data
class Photos:
    """Patch states (memory-mapped fp16 on the node's own disk, shared between processes) and detector boxes, by photo row"""
    def __init__(self, det):
        self.feat = [torch.from_numpy(np.load(f'{FEATS}{k}.npy', mmap_mode='c')) for k in ('clip', 'dino')]
        self.det, rows = det, torch.load(FEATS + 'rows.pt', weights_only=False)['rows']
        self.at = torch.full((len(det['mask']),), -1)
        self.at[rows] = torch.arange(len(rows))

    def load(self, rows):
        """states [B, 784, 2, 128], [boxes in patch units, valid, detector score]"""
        i = self.at[rows]
        assert (i >= 0).all()
        det = [self.det['box'][rows] * L, self.det['mask'][rows], self.det['score'][rows]]
        return torch.stack([f[i] for f in self.feat], 2), det


def to_gpu(raw, det): return raw.to(dev).float(), [d.to(dev) for d in det]


def ahead(fn, xs, n=3):
    """fn(x) for x in xs, computed by threads up to n steps ahead"""
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        todo = collections.deque()
        for x in xs:
            todo.append(pool.submit(fn, x))
            if len(todo) > n: yield todo.popleft().result()
        while todo: yield todo.popleft().result()


def save(x, f):
    torch.save(x, f + '.tmp')
    os.replace(f + '.tmp', f)


def annotated(photos, clean):
    """VG photo -> [(name, box in fractions)] of all its annotated objects (VG attributes file)"""
    size = {int(r['image_id']): (r['width'], r['height']) for r in json.load(open(DATA + 'vg/raw/image_data.json'))}
    out = collections.defaultdict(list)
    for x in json.load(open(DATA + 'vg/raw/attributes.json')):
        i = int(x['image_id'])
        if i not in photos: continue
        W, H = size[i]
        for o in x['attributes']:
            b = (o['x'] / W, o['y'] / H, (o['x'] + o['w']) / W, (o['y'] + o['h']) / H)
            out[i] += [(m, b) for m in {clean(z.lower().strip()) for z in o['names']}]
    return out


def items():
    """builds items.pt once and prints what was excluded.  Relations, vocabulary and old items come from whole.py."""
    if os.path.exists(OUT + 'items.pt'): return print('have items.pt')
    os.makedirs(OUT, exist_ok=True)
    W, sys.argv = dict(__file__=HERE + '/whole.py', __name__='whole'), ['whole.py', 'gd_e30d64_s0']
    exec(open(HERE + '/whole.py').read().split('row = torch.tensor(')[0], W)
    index, clean, coco, old, held = W['V']['n'], W['N'], W['meta'], W['ok'], W['ho']
    row = lambda i: W['imtr'][coco[i]]                                              # VG photo -> photo row
    feats, regions = torch.load(FEATS + 'rows.pt', weights_only=False), pickle.load(open('out/gg/reg/regions.pkl', 'rb'))
    have, texted = set(feats['rows'].tolist()), {x[0] for x in regions}
    used = {coco[i] for i in json.load(open('out/gg/probe/whole_g2_e30d64_s0.json'))['img']}
    assert set(feats['held']) == held and used == {coco[r[5]] for r in old}

    geom = W['P']['G']                                                              # centre, width, height as fractions
    box = torch.cat([geom[:, :2] - geom[:, 2:4] / 2, geom[:, :2] + geom[:, 2:4] / 2], 1).clamp(0, 1)
    whole_photo = (geom[:, 2:4] >= 1).all(1).tolist()                               # probe.py's stand-in for a bad box
    names = lambda r: (clean(r[3]), clean(r[4]))
    by, dropped = collections.defaultdict(list), collections.Counter()
    for r in W['rel']:                                                              # (box, box, predicate, name, name, VG id)
        if r[5] not in held: continue
        a, b = names(r)
        if coco[r[5]] in used: dropped['photo used before'] += 1
        elif row(r[5]) in texted: dropped['photo has region text'] += 1
        elif a == b or not index(a) or not index(b): dropped['same or unknown names'] += 1
        elif whole_photo[r[0]] or whole_photo[r[1]]: dropped['bad box'] += 1
        else: by[coco[r[5]]].append(r)
    rng = random.Random(0)
    fresh = [rng.choice(by[c]) for c in sorted(by)]
    rng.shuffle(fresh)
    val = {int(i) for i in pickle.load(open(DATA + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))['image_id']}
    aro = set(json.load(open('out/gg/aro_overlap_coco_ids.json')))
    print('held-back VG photos', len(held), '| relations dropped', dict(dropped), '| fresh COCO photos', len(fresh))
    print('fresh photos in the caption validation set', len(val & set(by)), '| in the ARO overlap list', len(aro & set(by)))

    objects = annotated({r[5] for r in fresh + old}, clean)

    def table(rel):
        """twin = other annotated objects of the same name; a second box of the target itself (IoU >= .5) does not count"""
        b = torch.stack([box[[r[j] for r in rel]] for j in (0, 1)], 1)
        same = [[torch.tensor([z for m, z in objects[r[5]] if m == a]).view(-1, 4) for a in names(r)] for r in rel]
        twin = [[z[iou(z, t) < .5] for z, t in zip(s, ts)] for s, ts in zip(same, b)]
        listed = torch.tensor([all(len(z) for z in s) for s in same])
        return dict(noun=torch.tensor([[index(a) for a in names(r)] for r in rel]), box=b, names=[names(r) for r in rel],
                    row=torch.tensor([row(r[5]) for r in rel]), vg=[r[5] for r in rel], pred=[r[2] for r in rel], twin=twin,
                    listed=listed, once=listed & torch.tensor([not any(len(z) for z in t) for t in twin]))
    out = dict(select=table(fresh[:4000]), sealed=table(fresh[4000:]), old=table(old), nouns=len(index))
    for k in ('select', 'sealed', 'old'):
        t = out[k]
        assert have >= set(t['row'].tolist())
        print(f'{k}: {len(t["row"])} items, {len(set(t["row"].tolist()))} photos | both names once {t["once"].float().mean():.3f}',
              f'| names found among the annotated objects {t["listed"].float().mean():.3f}',
              '| object size quartiles', area(t['box']).flatten().quantile(torch.tensor([.25, .5, .75])).tolist())

    test = {row(i) for i in held if coco[i] in W['imtr']}                           # contains the 831 old photos
    assert test >= set(out['old']['row'].tolist())
    single = [x for x in regions if len(x[1]['nouns']) == 1 and not x[1]['frames'] and index(x[1]['nouns'][0])]
    keep = sorted((x for x in single if x[0] not in test), key=lambda x: x[0])
    photos = sorted({x[0] for x in keep})
    random.Random(5).shuffle(photos)                                                # as point.py
    assert have >= set(photos)
    out['phrases'] = dict(row=torch.tensor([x[0] for x in keep]), noun=torch.tensor([index(x[1]['nouns'][0]) for x in keep]),
                          box=torch.tensor([x[2] for x in keep]).float())
    out['held'], out['train'] = photos[:len(photos) // 20], photos[len(photos) // 20:]
    print('single-noun phrases', len(single), '-> without test photos', len(keep), '| training photos', len(out['train']),
          '| held out, reported only', len(out['held']))
    S = W['G'].grid_sites('train', ())
    out['det'] = dict(box=S['box'], mask=S['mask'], score=S['geom'][..., 5].clone())
    save(out, OUT + 'items.pt')
    print('ITEMS DONE')


# ------------------------------------------------------------------------------------------------ training
def batches(photos, D, order):
    """full batches of photos with all their phrases: states, detector boxes, photo k and noun of each phrase, its box"""
    t = D['phrases']

    def make(rows):
        a, e = torch.searchsorted(t['row'], rows), torch.searchsorted(t['row'], rows, right=True)
        j = torch.cat([torch.arange(x, y) for x, y in zip(a, e)])
        return *photos.load(rows), torch.arange(len(rows)).repeat_interleave(e - a), t['noun'][j], t['box'][j] * L
    return ahead(make, [r for r in torch.tensor(order).split(BATCH) if len(r) == BATCH])


def batch_loss(M, b): return M.loss(*to_gpu(*b[:2]), *[x.to(dev) for x in b[2:]])


def train(arm, seed, photos, D, epochs=10, limit=None):
    """last epoch, no selection; held-out phrases are only printed.  limit = stop after so many batches (smoke test)"""
    torch.manual_seed(seed)
    M, rng, t0 = MODELS[arm](D['nouns']).to(dev), random.Random(seed), time.time()
    steps = len(D['train']) // BATCH
    opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * steps)
    for e in range(epochs):
        order, total = D['train'][:], 0.
        rng.shuffle(order)
        M.train()
        for i, b in enumerate(batches(photos, D, order[:BATCH * (limit or steps)])):
            loss = batch_loss(M, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.detach()
            if limit and i in (4, limit - 1):
                torch.cuda.synchronize()
                if i == 4: t0 = time.time()
        if limit:
            print(f'{arm}: mean loss {total.item() / limit:.3f}, {(time.time() - t0) / (limit - 5):.3f} s per batch,',
                  f'peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB', flush=True)
            break
        M.eval()
        with torch.no_grad(): v = torch.stack([batch_loss(M, b) for b in batches(photos, D, D['held'])]).mean()
        print(f'{arm}:{seed} epoch {e} loss {total.item() / steps:.3f} held-out {v.item():.3f} {time.time() - t0:.0f}s', flush=True)
    return M.eval()


# ------------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def evaluate(score, it):
    """score(photo rows, k, n) -> (S, grid, extra boxes).  Returns per item, for both decoding rules: the picks (fractions),
    their overlap with the right object, centre inside it, one right, both right (and two different regions)."""
    rows, inv = torch.unique(it['row'], return_inverse=True)
    done, got, out = [], collections.defaultdict(list), {}
    for c in torch.arange(len(rows)).split(64):
        i = ((inv >= c[0]) & (inv <= c[-1])).nonzero().flatten()
        done.append(i)
        k = (inv[i] - c[0]).repeat_interleave(2)
        for rule, (region, box, mass) in decode(*score(rows[c], k.to(dev), it['noun'][i].flatten().to(dev))).items():
            for name, v in (('region', region), ('pick', box / L), ('mass', mass)):
                got[rule, name].append(v.cpu().unflatten(0, (-1, 2)))
    back = torch.cat(done).argsort()
    for rule in ('mass', 'best'):
        z, t = {k: torch.cat(got[rule, k])[back] for k in ('region', 'pick', 'mass')}, it['box']
        centre = (z['pick'][..., :2] + z['pick'][..., 2:]) / 2
        z['iou'], z['inside'] = iou(z['pick'], t), ((centre >= t[..., :2]) & (centre <= t[..., 2:])).all(-1)
        z['one'] = (z['iou'] >= .5).float().mean(1)
        z['both'] = ((z['iou'] >= .5).all(1) & (z['region'][:, 0] != z['region'][:, 1])).float()
        z['size'] = area(t)
        out[rule] = z
    return out


@functools.lru_cache(None)
def caption_sites(arm):
    """board.py, vocabularies and stored detector-box states of the caption models (GD: photo pass, G2: separate crops)"""
    sys.argv = ['board.py', 'none']
    import board
    import gg
    S = gg.grid_sites('train', ('box', 'glob')) if arm == 'GD' else gg.load_sites('train', '')
    return board, board.vocab(pickle.load(open(gg.ST, 'rb'))), S


def caption_score(arm, seed, D):
    """today's pointers (point.py): log pi + noun log prob over the 12 detector boxes"""
    board, V, S = caption_sites(arm)
    m = board.load(f'{arm.lower()}_e30d64_s{seed}', V)

    def score(rows, k, n):
        z, box, valid = m.image_state(S, rows, dev), D['det']['box'][rows].to(dev) * L, D['det']['mask'][rows].to(dev)
        lp = z['logpi'][:, 2:, None] + m.born_logp(z['phi'], 'n')[:, 2:]
        return lp[k, :, n].masked_fill(~valid[k], NEG), None, box[k]
    return score


def model_score(M, photos): return lambda rows, k, n: M.scores(*to_gpu(*photos.load(rows)), k, n)


def saved_model(arm, seed, D):
    M = MODELS[arm](D['nouns']).to(dev)
    M.load_state_dict(torch.load(f'{OUT}{arm}_s{seed}_model.pt', map_location=dev))
    return M.eval()


def scorer(arm, seed, photos, D):
    return caption_score(arm, seed, D) if arm in TODAY else model_score(saved_model(arm, seed, D), photos)


@torch.no_grad()
def link_size(M, photos, it, pick):
    """rms of links and evidence, and their mean absolute parts (nats) in the scores of the picks; first 1,024 photos"""
    out = []
    for i in torch.arange(min(1024, len(it['row']))).split(64):
        k = torch.arange(len(i), device=dev).repeat_interleave(2)
        u, tv, th = M.fields(to_gpu(*photos.load(it['row'][i]))[0], k, it['noun'][i].flatten().to(dev))
        x0, y0, x1, y1 = (pick[i].flatten(0, 1).to(dev) * L)[:, None].unbind(-1)
        rows, cols = profile(y0, y1, L), profile(x0, x1, L)
        h, w = [(q[:, 0].round().long().clamp(1, L) - 1) for q in (y1 - y0, x1 - x0)]
        alone, linked = [evidence(rows, cols, u, tv * s, th * s).flatten() for s in (0, 1)]
        alpha, links = M.log_alpha.exp()[h, w], torch.cat([tv.flatten(), th.flatten()])
        parts = links.pow(2), u.pow(2), (alpha * (linked - alone)).abs(), (alpha * alone).abs()
        out.append(torch.stack([p.mean() for p in parts]))
    a, b, c, d = torch.stack(out).mean(0).tolist()
    return dict(link_rms=a ** .5, evidence_rms=b ** .5, link_part=c, evidence_part=d)


def rates(res): return {rule: (round(z['one'].mean().item(), 3), round(z['both'].mean().item(), 3)) for rule, z in res.items()}


def run(jobs):
    D = torch.load(OUT + 'items.pt', weights_only=False)
    photos = Photos(D['det'])
    for arm, seed in (j.split(':') for j in jobs):
        f, t0 = f'{OUT}{arm}_s{seed}', time.time()
        if os.path.exists(f + '.pt'):
            print('have', f)
            continue
        if arm in ARMS and not os.path.exists(f + '_model.pt'):
            save(train(arm, int(seed), photos, D).state_dict(), f + '_model.pt')
        score = scorer(arm, seed, photos, D)
        res = {k: evaluate(score, D[k]) for k in ('select', 'old')}
        if arm.startswith('R3'):
            res['links'] = link_size(saved_model(arm, seed, D), photos, D['select'], res['select']['mass']['pick'])
        save(res, f + '.pt')
        print(f, '(one, both right) select', rates(res['select']), 'old', rates(res['old']), res.get('links', ''),
              f'{time.time() - t0:.0f}s', flush=True)
    print('RUN DONE')


def smoke(limit=25, n=192):
    """every arm for a few batches; scoring uses old items only, never the fresh ones"""
    D = torch.load(OUT + 'items.pt', weights_only=False)
    photos, it = Photos(D['det']), {k: v[:n] for k, v in D['old'].items()}
    for arm in ARMS:
        torch.cuda.reset_peak_memory_stats()
        M, t0 = train(arm, 0, photos, D, limit=limit), time.time()
        r = rates(evaluate(model_score(M, photos), it))
        print(f'   old items (one, both right) {r}, {(time.time() - t0) / n:.3f} s per item,',
              f'peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB', flush=True)
    print('SMOKE DONE')


# ------------------------------------------------------------------------------------------------- reports
def boot(d, n=10000):
    """photo bootstrap of a mean difference (one item per photo): mean, 95% limits, two-sided p"""
    g = torch.Generator().manual_seed(0)
    m = torch.cat([d[torch.randint(len(d), (500, len(d)), generator=g)].mean(1) for _ in range(n // 500)])
    lo, hi = m.quantile(torch.tensor([.025, .975])).tolist()
    tail = min((m <= 0).float().mean().item(), (m >= 0).float().mean().item())
    return dict(diff=d.mean().item(), lo=lo, hi=hi, p=min(1., 2 * max(tail, 1 / n)))


def show(name, b, extra=''): print(f'  {name}: {b["diff"]:+.3f} [{b["lo"]:+.3f}, {b["hi"]:+.3f}] {extra}')


def seed_mean(rs, f): return torch.stack([f(r) for r in rs]).float().mean(0)


def table(R, it):
    """R[arm] = results of its seeds.  Prints and returns seed means: one / both right, once-only names, by size, kinds of miss"""
    size, once, edges, out = area(it['box']), it['once'], (0, .0025, .01, .05, .2, 1.01), {}

    def on_twin(z):
        """the pick covers another annotated object of the same name"""
        return torch.tensor([[bool((iou(t, p) >= .5).any()) for t, p in zip(*x)] for x in zip(it['twin'], z['pick'])])
    print('  arm seeds | one  both (range over seeds) | highest score: one both |', f'each name once (n {int(once.sum())}): one both |',
          'one by object size <.25% <1% <5% <20% rest | misses: same name, right centre, elsewhere')
    for arm, rs in R.items():
        z = [r['mass'] for r in rs]
        hit, both = seed_mean(z, lambda r: r['iou'] >= .5), seed_mean(z, lambda r: r['both'])
        twin = seed_mean(z, lambda r: on_twin(r) & (r['iou'] < .5)).mean()
        extent = seed_mean(z, lambda r: ~on_twin(r) & r['inside'] & (r['iou'] < .5)).mean()
        best = [seed_mean(rs, lambda r: r['best'][k]).mean() for k in ('one', 'both')]
        o = dict(one=hit.mean(), both=both.mean(), both_seeds=[r['both'].mean().item() for r in z], best_one=best[0], best_both=best[1],
                 once_one=hit[once].mean(), once_both=both[once].mean(),
                 by_size=[hit[(size >= a) & (size < b)].mean().item() for a, b in zip(edges, edges[1:])],
                 misses=[twin.item(), extent.item(), (1 - hit.mean() - twin - extent).item()])
        out[arm] = o = {k: v.item() if torch.is_tensor(v) else v for k, v in o.items()}
        row = lambda xs: ' '.join(f'{x:.3f}' for x in xs)
        print(f'  {arm:4s} {len(rs)} |', row([o['one'], o['both']]), f'({min(o["both_seeds"]):.3f}-{max(o["both_seeds"]):.3f})',
              *[f'| {row(x)}' for x in ([o['best_one'], o['best_both']], [o['once_one'], o['once_both']], o['by_size'], o['misses'])])
    return out


def results(arms):
    R = {a: [torch.load(f'{OUT}{a}_s{s}.pt') for s in SEEDS if os.path.exists(f'{OUT}{a}_s{s}.pt')] for a in arms}
    return {a: rs for a, rs in R.items() if rs}


def select_both(R): return {a: seed_mean(rs, lambda r: r['select']['mass']['both']) for a, rs in R.items()}


def secondary(R):
    """the plan's three differences on SELECT with Holm's correction, and mark 2 (True / False, None = arms missing)"""
    both = select_both(R)
    pairs = [p for p in (('R3', 'R2'), ('R3', 'R3x'), ('R2', 'R0w')) if both.keys() >= set(p)]
    q, worst = {p: boot(both[p[0]] - both[p[1]]) for p in pairs}, 0.
    for i, p in enumerate(sorted(pairs, key=lambda p: q[p]['p'])):
        q[p]['holm'] = worst = max(worst, min(1., q[p]['p'] * (3 - i)))
        q[p]['ok'] = q[p]['lo'] > 0 and worst < .05
    if len(pairs) < 3: return q, None
    return q, q['R3', 'R2']['diff'] >= .015 and q['R3', 'R2']['ok'] and q['R3', 'R3x']['ok']


def choose(R, bonds):
    """highest both right on SELECT among the arms that are not controls; if mark 2 failed, the links are dropped"""
    both = select_both(R)
    return max((a for a in (('R2', 'R2d', 'R3', 'R3d') if bonds else ('R2', 'R2d')) if a in R), key=lambda a: both[a].mean())


def alpha_slope(arm, seed, D):
    """slope of log alpha against log area, sizes weighted by the training boxes"""
    t = D['phrases']
    b = t['box'][torch.isin(t['row'], torch.tensor(D['train']))] * L
    w, h = [(b[:, i + 2] - b[:, i]).round().long().clamp(1, L) - 1 for i in (0, 1)]
    q, k = torch.bincount(h * L + w, minlength=L * L) / len(b), torch.arange(1, L + 1).float()
    x = (k[:, None] * k).log().flatten()
    x = x - (q * x).sum()
    y = torch.load(f'{OUT}{arm}_s{seed}_model.pt', map_location='cpu')['log_alpha'].flatten()
    return ((q * x * y).sum() / (q * x * x).sum()).item()


def summary():
    D, R = torch.load(OUT + 'items.pt', weights_only=False), results(ARMS + TODAY)
    for k in ('select', 'old'):
        print(f'\n{k.upper()}, {len(D[k]["row"])} items')
        table({a: [r[k] for r in rs] for a, rs in R.items()}, D[k])
    missing = [a for a in ARMS + TODAY if len(R.get(a, [])) < len(SEEDS)]
    both, (q, bonds) = select_both(R), secondary(R)
    print('\nBOTH RIGHT on SELECT: photo bootstrap over seed means, Holm over these 3 differences')
    for (a, b), d in q.items(): show(f'{a} - {b}', d, f'p {d["p"]:.4f}, Holm {d["holm"]:.4f}')
    if bonds is not None:
        fam = q['R2', 'R0w']
        print('  mark 2, bonds (R3 - R2 >= .015, R3 - R3x > 0):', 'PASS' if bonds else 'FAIL')
        print('  mark 3, family (R2 - R0w >= .03):', 'PASS' if fam['diff'] >= .03 and fam['ok'] else 'FAIL')
    print('  not marks, no correction:')
    for a, b in (('R2', 'R0'), ('R2', 'C'), ('R2', 'C2'), ('R2d', 'R0'), ('R2d', 'R2'), ('R3d', 'R2d'), ('R2', 'GD'), ('R2d', 'GD'), ('C2', 'GD')):
        if a in both and b in both: show(f'{a} - {b}', boot(both[a] - both[b]))
    print('\nalpha ~ area^slope (start -.5; 0 = plain sum, -1 = mean); size of the links')
    for a in R:
        for s, r in zip(SEEDS, R[a] if a in RECTS else ()):
            print(f'  {a}:{s} slope {alpha_slope(a, s, D):+.3f}', {k: round(v, 3) for k, v in r.get('links', {}).items()})
    print('\nCHOSEN:', choose(R, bonds), f'(provisional, seeds missing: {missing})' if missing else '')


def final():
    """the only place that scores SEALED"""
    if os.path.exists(OUT + 'final.json'): sys.exit('final.json exists: SEALED was scored already')
    R = results(ARMS + ('GD',))
    assert all(len(R.get(a, [])) == len(SEEDS) for a in ARMS + ('GD',)), 'finish every arm and seed first'
    chosen, D = choose(R, secondary(R)[1]), torch.load(OUT + 'items.pt', weights_only=False)
    it, photos = D['sealed'], Photos(D['det'])
    print('chosen', chosen, '| SEALED items', len(it['row']), flush=True)
    if not os.path.exists(OUT + 'final_items.pt'):                                  # kept if the report below is interrupted
        sealed = {a: [evaluate(scorer(a, s, photos, D), it) for s in SEEDS] for a in (chosen, 'GD', 'R0', 'C', 'C2')}
        save(sealed, OUT + 'final_items.pt')
    sealed = torch.load(OUT + 'final_items.pt')
    assert chosen in sealed
    rows, both = table(sealed, it), {a: seed_mean(rs, lambda r: r['mass']['both']) for a, rs in sealed.items()}
    q = {b: boot(both[chosen] - both[b]) for b in ('GD', 'R0', 'C', 'C2')}
    for b in q: show(f'{chosen} - {b}', q[b])
    go = q['GD']['diff'] >= .10 and q['GD']['lo'] > 0 and q['R0']['lo'] > 0
    dense = q['C']['lo'] > 0 and q['C2']['lo'] > 0
    print('MARK 1, GO:', 'PASS' if go else 'FAIL', '| MARK 4, better than both dense heads:', 'yes' if dense else 'no')
    json.dump(dict(chosen=chosen, items=len(it['row']), table=rows, chosen_minus=q, go=go, better_than_dense=dense),
              open(OUT + 'final.json', 'x'), indent=1)
    print('FINAL DONE')


if __name__ == '__main__':
    command, args = sys.argv[1], sys.argv[2:]
    if command == 'run': run(args)
    elif command == 'smoke': smoke(*map(int, args))
    else: {'items': items, 'summary': summary, 'final': final}[command]()
