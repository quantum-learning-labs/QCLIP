"""Photos, stored SAM boxes and positions in comb.pt of the training photos that have SAM regions (rows as in scale.py)"""
import glob, json, os, pickle, sys, zipfile, torch
HERE = os.path.dirname(os.path.abspath(__file__)); S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; os.environ.update(DEV='cpu', ENC_FEATS='/tmp/'); sys.path.insert(0, HERE); sys.argv = ['x', S + 'regs', S + 'joint', 'x']; import ptr, gg as G; from ptr import K
imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; coco = {r: c for c, r in imtr.items()}; full = torch.load(K.OUT + 'items.pt', weights_only=False); st = pickle.load(open(G.ST, 'rb')); C = set()
for f, k in (('train', 'train'), ('val_holdout', 'val')): ids = [int(i) for i in pickle.load(open(f'data/mscoco/processed/tn/{f}.pkl', 'rb'))['image_id']]; assert len(ids) == len(st[k]); C |= {imtr[i] for i in ids if i in imtr}
first, held = [r for r in full['train'][:9500] if r in C], [r for r in full['held'][:500] if r in C]; rg = {}; [rg.update({r: v['box'].float() for r, v in torch.load(f, weights_only=False).items() if v is not None}) for f in sorted(glob.glob(S + 'regs/part_*.pt'))]
rows = [(i, r) for i, r in enumerate(first) if r in rg] + [(i - len(held), r) for i, r in enumerate(held) if r in rg]; n = len(rows); B, V = torch.zeros(n, 60, 4), torch.zeros(n, 60, dtype=torch.bool)
for j, (_, r) in enumerate(rows): b = rg[r][:60]; B[j, :len(b)], V[j, :len(b)] = b.clamp(0, 1), True
rt = torch.tensor([r for _, r in rows]); torch.save(dict(pos=torch.tensor([i for i, _ in rows]), coco=[coco[r] for _, r in rows], B=B, V=V, det=full['det']['box'][rt].float(), dm=full['det']['mask'][rt]), S + 'dis_in.pt'); z = zipfile.ZipFile('data/mscoco/raw/images/train2017.zip')
with zipfile.ZipFile(S + 'dis_photos.zip', 'w') as o: [o.writestr(f'{coco[r]}.jpg', z.read(f'train2017/{coco[r]:012d}.jpg')) for _, r in rows]
print('DIS PACK DONE', n, 'first', len(first), 'held', len(held), 'regions', V.sum(1).float().mean().item())
