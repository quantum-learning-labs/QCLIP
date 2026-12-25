"""CPU.  1) word-free direction by predicate and by majority / minority direction of the noun pair in VG; 2) blind audit sheet: 48 random items, two boxes A / B in random order, the annotated direction hidden (key in a separate file)
3) how much the WORDS already say: direction given (predicate, noun pair), and which attribute goes with which noun, in the training text"""
import json, torch, random, collections, zipfile, io, math, pickle, os, sys
d = json.load(open('out/gg/probe/whole_gg_e30d64_s0.json')); W = d['W']; art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))
sys.path.insert(0, 'experiments/gg'); src = open('experiments/gg/whole.py').read()
P = torch.load('out/gg/probe/data.pt', weights_only=False); G = P['G']; rel = [(a, b, art(p), s, o, i) for a, b, p, s, o, i in P['rel']]
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
pc = collections.Counter(r[2] for r in rel); PV = {w for w, _ in pc.most_common(600)}; im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); ho = set(im[:len(im) // 2]); grp = collections.defaultdict(lambda: ([], [])); N = collections.Counter((r[2], r[3], r[4]) for r in rel)
for r in rel:
    if r[5] in ho and r[3] != r[4] and r[2] in PV and r[2] not in SYM: k = tuple(sorted(r[3:5])); grp[(r[2], *k)][int(r[3] != k[0])].append(r)
te = []
for g in grp.values(): n = min(map(len, g)); te += [r for h in g for r in random.Random(1).sample(h, n)]
# the 1044 scored items = te with all words known, same order: align by (photo, predicate)
j = 0; ok = []
for i, p in zip(d['img'], d['pred']):
    while not (te[j][5] == i and te[j][2] == p): j += 1
    ok.append(te[j]); j += 1
n1 = torch.tensor([N[(r[2], r[3], r[4])] for r in ok]).float(); n2 = torch.tensor([N[(r[2], r[4], r[3])] for r in ok]).float(); acc = lambda p, k: torch.stack([torch.tensor(W[f'{p}_e30d64_s{s}|{k}']) for s in range(3)]).mean(0); T, F_ = acc('g2', 'true'), acc('g2', 'free')
sh = lambda m: f'n {int(m.sum()):4d}  true boxes {T[m].mean():.3f}  whole photo {F_[m].mean():.3f}'
print('all', sh(n1 > 0)); print('annotated direction is the commoner one ', sh(n1 > n2)); print('annotated direction is the rarer one   ', sh(n1 < n2)); print('equally common                          ', sh(n1 == n2))
r_ = torch.minimum(n1, n2) / torch.maximum(n1, n2); [print(f'rare / common count ratio {a:.2f}-{b:.2f}', sh((r_ >= a) & (r_ < b)), '| commoner', '%.3f' % T[(r_ >= a) & (r_ < b) & (n1 > n2)].mean(), 'rarer', '%.3f' % T[(r_ >= a) & (r_ < b) & (n1 < n2)].mean()) for a, b in ((0, .1), (.1, .3), (.3, .6), (.6, 1.01))]
pr = [r[2] for r in ok]; [print(f'   {p:14s}', sh(torch.tensor([x == p for x in pr])), ' rarer-direction acc %.3f' % T[torch.tensor([x == p for x in pr]) & (n1 < n2)].mean()) for p, _ in collections.Counter(pr).most_common(8)]
# --- audit sheets
from PIL import Image, ImageDraw, ImageFont
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open('data/vg/raw/image_data.json')) if r.get('coco_id')}; z = zipfile.ZipFile('data/mscoco/raw/images/train2017.zip'); rng = random.Random(7); S = rng.sample(range(len(ok)), 48); key = []; font = ImageFont.load_default(size=17); C = 330
for sheet in range(4):
    can = Image.new('RGB', (4 * C, 3 * (C + 48)), 'white'); dr = ImageDraw.Draw(can)
    for c in range(12):
        q = S[sheet * 12 + c]; a, b, p, s, o, i = ok[q]; flip = rng.random() < .5; X = [(b, o), (a, s)] if flip else [(a, s), (b, o)]; I = Image.open(io.BytesIO(z.read(f'train2017/{meta[i]:012d}.jpg'))).convert('RGB'); Wd, H = I.size; f = C / max(I.size); I = I.resize((int(Wd * f), int(H * f))); g = ImageDraw.Draw(I)
        for (x, _), col in zip(X, ('red', 'deepskyblue')): cx, cy, w, h = G[x][:4].tolist(); g.rectangle([(cx - w / 2) * I.width, (cy - h / 2) * I.height, (cx + w / 2) * I.width - 1, (cy + h / 2) * I.height - 1], outline=col, width=3)
        ox, oy = (c % 4) * C, (c // 4) * (C + 48); can.paste(I, (ox, oy + 44)); dr.text((ox + 4, oy + 2), f'{sheet * 12 + c}: "{p}"', fill='black', font=font); dr.text((ox + 4, oy + 21), f'A={X[0][1]}', fill='red', font=font); dr.text((ox + C // 2, oy + 21), f'B={X[1][1]}', fill='blue', font=font)
        key.append(dict(n=sheet * 12 + c, item=q, pred=p, truth='B' if flip else 'A', majority=bool(n1[q] > n2[q]), rare=bool(n1[q] < n2[q]), model=T[q].item()))
    can.save(f'out/gg/viz/audit{sheet}.png')
json.dump(key, open('out/gg/viz/audit_key.json', 'w'))
# --- information in the words
st = pickle.load(open('out/gg/struct.pkl', 'rb'))['train']; rg = pickle.load(open('out/gg/reg/regions.pkl', 'rb'))
def ent(c):   # c: context -> Counter(outcome): plug-in entropy in bits with Miller-Madow correction, contexts seen >= 5 times
    t = h = 0
    for v in c.values():
        n = sum(v.values())
        if n >= 5: h += n * min(-sum(x / n * math.log2(x / n) for x in v.values()) + (len(v) - 1) / (2 * n * math.log(2)), 1.); t += n
    return h / max(t, 1), t
for nm, caps in (('COCO captions', [s for ss in st for s in ss]), ('VG region text', [x[1] for x in rg])):
    D, A = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter); nf = na = 0; md = collections.Counter((s['nouns'][k], m) for s in caps for k, ms in enumerate(s['mods']) for m in ms); nn = collections.Counter(k for (k, m), v in md.items() for _ in range(v)); hs = 0; ws = 0
    for s in caps:
        for a, p, b in s['frames']:
            x, y = s['nouns'][a], s['nouns'][b]
            if x != y and p not in SYM: nf += 1; D[(p, *sorted((x, y)))][x < y] += 1
        K = [(n, m[0]) for n, m in zip(s['nouns'], s['mods']) if m]
        for q in range(len(K)):
            for w in range(q + 1, len(K)):
                (a, u), (b, v) = K[q], K[w]
                if a != b and u != v:
                    na += 1; f = lambda n, m: (md[(n, m)] - ((n, m) in ((a, u), (b, v))) + .1) / (nn[n] - (n in (a, b)) + 20); l = math.log(f(a, u) * f(b, v)) - math.log(f(a, v) * f(b, u)); hs += math.log2(1 + math.exp(-l)); ws += l > 0
    h, t = ent(D); print(f'{nm}: relations {nf}; bits of direction left once predicate and nouns are known {h:.3f} (contexts seen >= 5 times cover {t / nf:.2f}) | attribute pairs {na}; bits of "which attribute on which noun" left {hs / na:.3f}, words alone get {ws / na:.3f} right; captions {len(caps)}')
