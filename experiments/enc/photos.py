"""Original photos, decoded and resized to 448 x 448 on the fly (exactly as gridfeat.py; about 1,700/s with 8 threads).  No JPEG copy is stored: re-compression, even at quality 100, changes single CLIP patch states (diag_enc.py)."""
import io, threading, zipfile, collections, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
D = 'data/'
ZP = {'coco_train2017': 'mscoco/raw/images/train2017.zip', 'coco_val2017': 'mscoco/raw/images/val2017.zip', 'aro': 'aro/raw/images.zip', 'svo': 'svo-probes/raw/images.zip', 'winoground': 'winoground/raw/images.zip'}


class Photos:
    """rows = rows of data/react/graphs_<split>.pt"""
    def __init__(s, split, threads=8):
        G = torch.load(D + f'react/graphs_{split}.pt', map_location='cpu', weights_only=False); s.key, s.ds, s.n = G['key'], G['dataset'], len(G['obj_start']) - 1; s.loc, s.pool, s.name = threading.local(), ThreadPoolExecutor(threads), {}
        for d in ([s.ds] if isinstance(s.ds, str) else sorted(set(s.ds))): s.name[d] = {int(b): x for x in zipfile.ZipFile(D + ZP[d]).namelist() for b in [x.rsplit('/', 1)[-1].rsplit('.', 1)[0]] if b.isdigit() and '__MACOSX' not in x}
    def one(s, r):
        from PIL import Image
        d = s.ds if isinstance(s.ds, str) else s.ds[r]; z = s.loc.__dict__.setdefault('z', {})
        if d not in z: z[d] = zipfile.ZipFile(D + ZP[d])                                         # one handle per thread
        return np.asarray(Image.open(io.BytesIO(z[d].read(s.name[d][int(s.key[r])]))).convert('RGB').resize((448, 448), Image.BICUBIC))
    def submit(s, rows): return [s.pool.submit(s.one, int(r)) for r in rows]
    @staticmethod
    def get(fs): return torch.from_numpy(np.stack([f.result() for f in fs]))                      # [B, 448, 448, 3] uint8
    def stream(s, batches, ahead=4, rows=None):
        """yields (batch, photos) in order, decoding `ahead` batches in advance; with rows, a batch indexes into rows"""
        q = collections.deque()
        for b in batches:
            q.append((b, s.submit(b if rows is None else rows[b])))
            if len(q) > ahead: b0, f = q.popleft(); yield b0, s.get(f)
        while q: b0, f = q.popleft(); yield b0, s.get(f)
