"""Blind sheets (follow-up 2): the picked region alone with its noun; key saved apart.  audit.py <out>"""
import sys, io, json, random, zipfile, torch, glob
from PIL import Image, ImageDraw, ImageFont
GG = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; E = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; sys.path.insert(0, GG + 'experiments/gg'); import mask as K, os; O = sys.argv[1]; os.makedirs(O, exist_ok=True)
D = torch.load(GG + 'out/gg/mask/items.pt', weights_only=False); it = D['old']; R = torch.load(E + 'encptr/F_s0.pt', weights_only=False, map_location='cpu')['res']['best']; ex = torch.load(E + 'ptr/sam_s0.pt', weights_only=False, map_location='cpu')['res']['exists']
reg = {}; [reg.update(torch.load(f, weights_only=False)) for f in sorted(glob.glob(E + 'regs/part_0[01].pt'))]; coco = {int(r): int(c) for c, r in torch.load(GG + 'data/react/img_coco_train2017.pt', weights_only=False).items()}; z = zipfile.ZipFile(GG + 'data/mscoco/raw/images/train2017.zip')
rng = random.Random(3); al = [(i, j) for i in range(len(it['row'])) for j in (0, 1)]; rng.shuffle(al); used, T = set(), []
def take(kind, n, ok, box):
    for i, j in al:
        r = int(it['row'][i])
        if n == 0: break
        if r in used or not ok(i, j): continue
        b = box(i, j)
        if b is None: continue
        used.add(r); n -= 1; T.append(dict(kind=kind, item=i, j=j, noun=it['names'][i][j], coco=coco[r], box=[float(v) for v in b], target=[float(v) for v in it['box'][i, j]], iou=float(R['iou'][i, j])))
hit = R['iou'] >= .5
def rnd(i, j): b = reg[int(it['row'][i])]['box'][:38]; q = K.iou(it['box'][i, j][None], b); k = (q < .05).nonzero().flatten().tolist(); return b[rng.choice(k)] if k else None
take('miss', 48, lambda i, j: bool(ex[i, j] and not hit[i, j]), lambda i, j: R['pick'][i, j]); take('hit', 24, lambda i, j: bool(hit[i, j]), lambda i, j: R['pick'][i, j]); take('random', 24, lambda i, j: True, rnd); rng.shuffle(T)
try: F = ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf', 20)
except OSError: F = ImageFont.load_default(20)
for s in range(0, 96, 12):
    S = Image.new('RGB', (4 * 400, 3 * 440), 'white'); d = ImageDraw.Draw(S)
    for k, t in enumerate(T[s:s + 12]):
        p = Image.open(io.BytesIO(z.read(f"train2017/{t['coco']:012d}.jpg"))).convert('RGB'); f = 392 / max(p.size); p = p.resize((int(p.width * f), int(p.height * f))); b = [t['box'][0] * p.width, t['box'][1] * p.height, t['box'][2] * p.width, t['box'][3] * p.height]; g = ImageDraw.Draw(p); g.rectangle(b, outline='black', width=5); g.rectangle(b, outline='yellow', width=3); x, y = k % 4 * 400 + 4, k // 4 * 440; S.paste(p, (x, y + 30)); d.text((x, y + 3), f"{s + k}: {t['noun']}", fill='black', font=F)
    S.save(f'{O}/sheet_{s // 12}.jpg', quality=88)
json.dump(T, open(O + '/key.json', 'w')); print('AUDIT DONE', len(T))
