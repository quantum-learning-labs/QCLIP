"""Scores one run of train.py; photos are encoded on the fly with the run's own encoder, so nothing is exported.      score.py <run> [--coco]  -> out/enc/score_<run>.json
  direction: whole.py's word-free test on the whole photo, unchanged code (free = the model finds the objects | forced = best windows | true = true boxes)
  naming (true boxes of the same items): top = right name first among all nouns | partner = the OTHER object's name first | pair = names the right way round (.5 = chance; below = swapped, T1b)
  --coco: COCO5k rsum of the model alone (gg.coco5k)"""
import sys, os, json, pickle, torch, torch.nn.functional as F
sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), '../gg')]
import gg as G, train as T
from encoder import PhotoEncoder
from photos import Photos
run, coco, dev = sys.argv[1], '--coco' in sys.argv, 'cuda'; RD = f'out/gg/runs/{run}/'; args = json.loads(open(RD + 'log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
enc = PhotoEncoder(torch.load('out/gg/grid/basis.pt'), args['blocks'], not args['freeze_proj']).to(dev); enc.load_state_dict(torch.load(RD + 'encoder.pt', map_location=dev)); enc.eval()


class Sites(dict):
    """looks like gg.grid_sites(split): S[field][rows], but photo-pass fields are computed when read"""
    def __init__(s, split): super().__init__(T.boxes(split)); s.ph, s.last = Photos(split), (None, None)
    def __getitem__(s, k): return super().__getitem__(k) if k in ('geom', 'mask', 'box') else Field(s, k)
    @torch.no_grad()
    def encode(s, rows, box=None):
        key = tuple(rows.tolist())
        if box is not None or s.last[0] != key:
            o = []
            for q, x in s.ph.stream(torch.arange(len(rows)).split(128), rows=rows): b, m = (s['box'][rows[q]], s['mask'][rows[q]]) if box is None else (box[q], torch.ones(box[q].shape[:2], dtype=torch.bool)); o.append(enc(x.to(dev), b.to(dev), m.to(dev)))
            o = {k: torch.cat([p[k] for p in o]) for k in o[0]}
            if box is not None: return o
            s.last = (key, o)
        return s.last[1]


class Field:
    def __init__(s, S, k): s.S, s.k = S, k
    def __getitem__(s, rows): return s.S.encode(rows.cpu())[s.k]


SITES = {}
def load_sites(split, grid=''):
    assert grid == 'win'
    if split not in SITES: SITES[split] = Sites(split)
    return SITES[split]
G.load_sites = load_sites; R = dict(run=run, args=args)
src = open('experiments/gg/whole.py').read(); cut = "gl = F.normalize(S['glob']"; assert src.count(cut) == 1; E = dict(__name__='whole', __file__='experiments/gg/whole.py'); sys.argv = ['whole.py', run]; exec(compile(src.split(cut)[0], 'whole.py', 'exec'), E)
ok, inv, u, m, V, N = (E[k] for k in ('ok', 'inv', 'u', 'm', 'V', 'N')); R['W'] = {k.split('|')[1]: v.tolist() for k, v in E['W'].items()}; R['Q'] = E['Q'][run]; R['img'] = [r[5] for r in ok]; R['pred'] = [r[2] for r in ok]; R['cov'] = E['cov'].tolist()
box = torch.stack([E['tb'](0), E['tb'](1)], 1).clamp(0, 1); f = load_sites('train', 'win').encode(u[inv], box)['feat']; g = torch.cat([G.box_geom(box), torch.ones(len(box), 2, 1)], -1).to(dev)
with torch.no_grad(): L = m.born_logp(F.normalize(m.enc(torch.cat([F.normalize(f, dim=-1), g], -1)) + m.kind[0], dim=-1), 'n', null_first=False).cpu()                      # [items, 2, nouns]
n = torch.tensor([[V['n'](N(r[3])), V['n'](N(r[4]))] for r in ok]); a = torch.arange(len(n)); top = L[..., 1:].argmax(-1) + 1; pair = L[a, 0, n[:, 0]] + L[a, 1, n[:, 1]] - L[a, 0, n[:, 1]] - L[a, 1, n[:, 0]]
R['naming'] = dict(top=(top == n).float().mean(1).tolist(), partner=(top == n.flip(1)).float().mean(1).tolist(), pair=E['win'](pair).tolist()); mean = lambda x: round(sum(x) / len(x), 4)
R['mean'] = {**{k: mean(v) for k, v in R['W'].items()}, **{'naming_' + k: mean(v) for k, v in R['naming'].items()}}; print(run, len(ok), 'items', R['mean'], flush=True)
if coco:
    st = pickle.load(open(G.ST, 'rb')); im = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); tr = pickle.load(open('data/mscoco/processed/tn/train.pkl', 'rb'))
    tri = torch.tensor([im[int(i)] for i in tr['image_id'] if int(i) in im and int(i) not in ex]); R['coco5k'] = G.coco5k(m, V, st, load_sites('eval', 'win'), load_sites('train', 'win'), tri, G.encode_all, print, False)
json.dump(R, open(f'out/enc/score_{run}.json', 'w')); print('SCORE DONE')
