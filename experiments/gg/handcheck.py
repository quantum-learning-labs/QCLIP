"""Blind hand-check sheet for the word-free direction test: 120 'reliable' items (rarer direction >= 30% as common, not "on") + 40 others, random order, photos with both true boxes.  The sheet file holds NO label; the key goes to a separate file.  CPU only, light."""
import os, sys, json, io, zipfile, random, collections, torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); s = open(here + '/whole.py').read(); sys.argv = ['whole.py', 'gd_e30d64_s0']; exec(s.split("meta = {int(")[0]); from PIL import Image; O = 'out/gg/hand/'; os.makedirs(O + 'img', exist_ok=True); assert not os.path.exists(O + 'key.json'), 'sheet exists'
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; cnt = collections.Counter((r[2], r[3], r[4]) for r in rel); g = P['G']
rl = [min(cnt[(r[2], r[3], r[4])], cnt[(r[2], r[4], r[3])]) / max(cnt[(r[2], r[3], r[4])], cnt[(r[2], r[4], r[3])]) >= .3 and r[2] != 'on' for r in ok]; R = random.Random(20261225); A, B = [k for k, x in enumerate(rl) if x], [k for k, x in enumerate(rl) if not x]; print('reliable', len(A), 'others', len(B))
pick = R.sample(A, 120) + R.sample(B, 40); R.shuffle(pick); z = zipfile.ZipFile(D + 'mscoco/raw/images/train2017.zip'); sheet, key = [], []
def box(q): x, y, w, h = g[q][:4].tolist(); return [round(max(0, min(1, v)), 4) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)]
for n, k in enumerate(pick):
    r = ok[k]; I_ = Image.open(io.BytesIO(z.read(f'train2017/{meta[r[5]]:012d}.jpg'))).convert('RGB'); I_.thumbnail((640, 640)); I_.save(O + f'img/{n:03d}.jpg', quality=80); f = R.random() < .5; e = [(r[3], box(r[0])), (r[4], box(r[1]))]; x, y = (e if f else e[::-1])      # x is named first in sentence 1
    sheet.append(dict(n=n, w=I_.width, h=I_.height, p=r[2], x=x[0], xb=x[1], y=y[0], yb=y[1])); key.append(dict(n=n, item=k, vg=r[5], label=1 if f else 2, reliable=rl[k], s=r[3], p=r[2], o=r[4]))
json.dump(sheet, open(O + 'sheet.json', 'w')); json.dump(key, open(O + 'key.json', 'w')); print('HAND DONE', len(sheet), 'photos', len({k['vg'] for k in key}), 'label 1:', sum(k['label'] == 1 for k in key), sheet[0])
