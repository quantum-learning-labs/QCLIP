"""Control: plain CLIP B/16 (whole-image embedding, standard preprocessing) on the text-choice tests and COCO5k, beside CLIP B/32 and the GG runs whose features come from B/16.  Raw score and right-vs-wrong-photo control with the same
derangements as board.py; paired, image-clustered intervals GG - CLIP B/16.  -> out/gg/board/clip16.pt"""
import sys, os, io, json, pickle, zipfile, collections, torch, torch.nn.functional as F, multiprocessing as mp
sys.argv = ['board.py', 'none']; sys.path.insert(0, os.path.dirname(__file__)); import board as Bo, gg as G, clip; from PIL import Image
D = 'data/'; dev = 'cuda'; GR = torch.load(D + 'react/graphs_eval.pt', map_location='cpu', weights_only=False); ds, key = GR['dataset'], GR['key'].tolist(); st = pickle.load(open(G.ST, 'rb')); IT = Bo.items(st); df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb')); mm = Bo.imgmap('img_coco_val2017.pt'); ci5 = [mm[int(k)] for k in df['image_id']]
ZP = {'coco_val2017': 'mscoco/raw/images/val2017.zip', 'aro': 'aro/raw/images.zip', 'svo': 'svo-probes/raw/images.zip'}; NM = {d: {int(x.rsplit('/', 1)[-1].rsplit('.', 1)[0]): x for x in zipfile.ZipFile(D + z).namelist() if x.rsplit('/', 1)[-1].rsplit('.', 1)[0].isdigit() and '__MACOSX' not in x} for d, z in ZP.items()}
rows = sorted({i for v in IT.values() for i in v[0]} | set(ci5)); m, pp = clip.load('ViT-B/16', device='cpu'); _z = {}
def work(r):
    torch.set_num_threads(1); d = ds[r]; k = (os.getpid(), d)
    if k not in _z: _z[k] = zipfile.ZipFile(D + ZP[d])
    return pp(Image.open(io.BytesIO(_z[k].read(NM[d][int(key[r])])))).half().numpy()
E = torch.zeros(len(key), 512); pool = mp.get_context('fork').Pool(14); it = pool.imap(work, rows, chunksize=16); buf = []; m, _ = clip.load('ViT-B/16', device=dev); m.eval(); p = 0
with torch.no_grad():
    for i, x in enumerate(it):
        buf.append(torch.from_numpy(x))
        if len(buf) == 256 or i == len(rows) - 1: E[rows[p:p + len(buf)]] = F.normalize(m.encode_image(torch.stack(buf).to(dev)).float(), dim=-1).cpu(); p += len(buf); buf = []
    E = E.to(dev)
    def tx(xs): return torch.cat([F.normalize(m.encode_text(clip.tokenize([str(x) for x in xs[i:i + 512]], truncate=True).to(dev)).float(), dim=-1) for i in range(0, len(xs), 512)])
    P16 = {}
    for k, (I, _, _, tp, tn) in IT.items():
        I = torch.tensor(I); d = tx(tp) - tx(tn); f = lambda j: 100 * (E[j.to(dev)] * d).sum(-1).cpu(); P16[k] = dict(img=I, true=f(I), other=torch.stack([f(Bo.derange(I, s)) for s in range(3)]))
    caps, own = zip(*[(c, i) for i, cs in enumerate(df['captions']) for c in cs]); T = tx(list(caps)); S = E[torch.tensor(ci5, device=dev)] @ T.t(); o = torch.tensor(own, device=dev); n = len(o); gt = S[o, torch.arange(n, device=dev)]; a = (S > gt).sum(0); b = (S > torch.full((len(S),), -9., device=dev).scatter_reduce_(0, o, gt, 'amax')[:, None]).sum(1); print('CLIP B/16 COCO5k', [round((q < k).float().mean().item() * 100, 1) for q in (a, b) for k in (1, 5, 10)], 'rsum %.1f' % sum((q < k).float().mean().item() * 100 for q in (a, b) for k in (1, 5, 10)))
torch.save(P16, Bo.OUT + 'clip16.pt'); L = lambda r: torch.load(f'{Bo.OUT}text2_{r}.pt', weights_only=False); C32 = L('clip'); R = {n: [L(f'{p}_e30d64_s{s}') for s in range(3)] for n, p in (('G2', 'g2'), ('GD', 'gd'), ('HD', 'hd'))}; w = Bo.win
for k in P16:
    assert torch.equal(P16[k]['img'], C32[k]['img']); im = P16[k]['img']
    for nm, f in (('raw', lambda q: w(q[k]['true'])), ('right > wrong photo', lambda q: w(q[k]['true'][None] - q[k]['other']).mean(0))):
        c = f(P16); g = {n: torch.stack([f(q) for q in v]).mean(0) for n, v in R.items()}; print(f'{k:22s} {nm:20s} CLIP B/32 {f(C32).mean():.3f}  B/16 {c.mean():.3f} | ' + '  '.join(f'{n} {v.mean():.3f}' for n, v in g.items()) + '  | GD - B/16 %+.3f [%+.3f, %+.3f]  HD - B/16 %+.3f [%+.3f, %+.3f]' % (*Bo.boot(g['GD'] - c, im), *Bo.boot(g['HD'] - c, im)))
print('CLIP16 DONE')
