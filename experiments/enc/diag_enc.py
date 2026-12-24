"""Why single patch states differ from the stored ones: number format vs JPEG store.  Reference = float32 on the original photo.  Also: does it matter for log p, and how fast can original photos be read directly."""
import sys, os, io, time, pickle, zipfile, collections, threading, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), '../gg')]
import gg as G, train as T, encoder as Enc
from photos import Photos, ZP
from PIL import Image
D = 'data/'; dev = 'cuda'; ph = Photos('train_8000'); BS = torch.load('out/gg/grid/basis.pt'); P0 = torch.load('out/gg/grid/train_0of2.pt', mmap=True); at = {int(r): k for k, r in enumerate(P0['rows'])}
allr = ph.len.nonzero().squeeze(1).tolist(); rows = torch.tensor([r for r in allr if r in at][:96]); k = torch.tensor([at[int(r)] for r in rows]); key = torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False)['key']
loc = threading.local()
def rd(r):
    if not hasattr(loc, 'z'): loc.z = zipfile.ZipFile(D + ZP['coco_train2017'])
    return np.asarray(Image.open(io.BytesIO(loc.z.read(f'train2017/{int(key[r]):012d}.jpg'))).convert('RGB').resize((448, 448), Image.BICUBIC))
ex = ThreadPoolExecutor(8); list(ex.map(rd, allr[:16])); t = time.time(); n = 1500; list(ex.map(rd, allr[2000:2000 + n])); print('original photos read + resized directly: %.0f/s with 8 threads (first read, not cached by us)' % (n / (time.time() - t)), flush=True)
imgs = [rd(r) for r in rows.tolist()]; raw = torch.from_numpy(np.stack(imgs)).to(dev)
def jq(q): o = []; [o.append(np.asarray(Image.open((lambda b: (Image.fromarray(x).save(b, 'JPEG', quality=q, subsampling=0), b.seek(0), b)[-1])(io.BytesIO())))) for x in imgs]; return torch.from_numpy(np.stack(o)).to(dev)
e = Enc.PhotoEncoder(BS, 0, False).to(dev); AC = torch.autocast
def run(x, mode):
    class C(AC):
        def __init__(s, d, dtype=None): super().__init__(d, dtype=torch.float16 if mode == 'fp16' else torch.bfloat16, enabled=mode != 'fp32')
    torch.autocast = C
    try:
        with torch.no_grad(): return torch.cat([e.tokens(q) for q in x.split(32)])
    finally: torch.autocast = AC
ref = run(raw, 'fp32'); nr = ref.norm(dim=-1); print('patch norm quantiles .01 .5 .99:', [round(v, 2) for v in nr.flatten().quantile(torch.tensor([.01, .5, .99], device=dev)).tolist()]); pool = lambda t: t.reshape(-1, 14, 2, 14, 2, 128).mean((2, 4)); STO = P0['grid'][k].to(dev).float()
c = [collections.Counter() for _ in 'nmt']; st = pickle.load(open(G.ST, 'rb'))
for ss in st['train']:
    for s in ss: c[0].update(s['nouns']); c[1].update(w for ms in s['mods'] for w in ms); c[2].update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(c[0], 3000), 'm': G.Vocab(c[1], 2000), 't': G.Vocab(c[2], 2000)}; m = G.GG(V, 'gg', d=64, geo=True, grid='win').to(dev); m.load_state_dict(torch.load(sys.argv[1] + '/best.pt', map_location=dev)); m.eval(); B = T.boxes('train')
im = {int(a): int(b) for a, b in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}; pos = {r: q for q, r in enumerate(rows.tolist())}; caps = [(s, pos[im[int(i)]]) for i, s5 in zip(pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb'))['image_id'], st['train']) if im.get(int(i)) in pos for s in s5]
C_ = [x.to(dev) for x in G.encode_all([s for s, _ in caps], V)]; io_ = torch.tensor([q for _, q in caps], device=dev); feat = P0['box'][k].to(dev).float()
@torch.no_grad()
def ll(gr, gl): return m.loglik(m.image_state(dict(feat=feat, grid=gr, glob=gl, geom=B['geom'][rows].to(dev), mask=B['mask'][rows].to(dev)), torch.arange(len(rows), device=dev), dev), C_, io_)
L0 = ll(pool(ref), ref.mean(1)); LW = ll(pool(ref).roll(1, 0), ref.mean(1).roll(1, 0)); print('captions', len(caps), 'log p float32 %.3f, wrong photo %.3f' % (L0.mean(), LW.mean()))
def show(n, g, gl): a = pool(ref); cs = F.cosine_similarity(g, a, dim=-1); l = ll(g, gl); print(f'{n:34s} cos mean {cs.mean():.4f}  share < .9 {(cs < .9).float().mean():.4f}  error/size {((g - a).norm(dim=-1) / a.norm(dim=-1).mean()).mean():.4f}  log p {l.mean():.3f}  mean |diff| {(l - L0).abs().mean():.3f}', flush=True)
show('stored (gridfeat, all half)', STO, P0['glob'][k].to(dev).float())
for n, x, md in [('fp16 autocast, original', raw, 'fp16'), ('bf16 autocast, original', raw, 'bf16')] + [(f'float32, JPEG {q}', jq(q), 'fp32') for q in (92, 97, 100)]: t_ = run(x, md); show(n, pool(t_), t_.mean(1))
print('DIAG DONE')
