"""Scores for the full natural-pairs test (plan: 2026-12-28_natural_pairs_full_plan).  Every reader gives, per pair (A, B) and captions x (true of A), y (true of B), the cells Ax, Ay, Bx, By.
  sets      new_colour, new_direction (vgx items)  |  old_colour, old_direction (first test, same photos through the NEW features: pipeline check)
  wordings  0 as in the first test  |  1 reversed order ('a black fence and a white cap'; direction: the converse 'a tree in front of a house')  |  2 'a photo of ...' / 'there is ...'
  vgx_score.py c256 | clip | blip | ladder <unit> [crops]        -> out/gg/vgx/cells/<reader>.pt {set: [wordings, pairs, 4]}"""
import json, math, os, pickle, sys, time, torch, torch.nn.functional as F
MODE, REST = sys.argv[1], sys.argv[2:]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); O = 'out/gg/vgx/'; CE = O + 'cells/'; os.makedirs(CE, exist_ok=True); dev = 'cuda'; t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True)
import structure as ST; ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); I = json.load(open(O + 'items.json')); SETS = dict(new_colour=I['colour'], new_direction=I['direction'], old_colour=json.load(open('out/gg/arr/pairs_items.json'))['swap'], old_direction=json.load(open('out/gg/arr/pairs_rel_items.json'))['items'])
img = {int(k): int(v) for k, v in torch.load('data/react/img_vgx.pt', weights_only=False).items()}; CONV = {'behind': 'in front of', 'under': 'above'}
def cap(x, flip, w):
    if 'c' in x:
        c = x['c'][::-1] if flip else x['c']; o = [(c[0], x['n'][0]), (c[1], x['n'][1])]; o = o[::-1] if w == 1 else o; t = f'a {o[0][0]} {o[0][1]} and a {o[1][0]} {o[1][1]}'
        return ('a photo of ' if w == 2 else '') + t, dict(nouns=[n for _, n in o], mods=[[k] for k, _ in o], frames=[])
    s, o = x['n'][::-1] if flip else x['n']; p = x['p']
    if w == 1 and p in CONV: s, o, p = o, s, CONV[p]
    return ('there is ' if w == 2 else '') + f'a {s} {p} a {o}', dict(nouns=[s, o], mods=[[], []], frames=[(0, ' '.join(ST.lem(q, 'p') for q in p.split()), 1)])
J, texts, strs, at = {}, [], [], {}                                  # J[set] [wordings, pairs, 4]: (photo row, caption) of each cell
def add(ts):
    if ts[0] not in at: at[ts[0]] = len(texts); texts.append(ts[0]); strs.append(ts[1])
    return at[ts[0]]
for n, q in SETS.items():
    ok = [x['a'] in img and x['b'] in img for x in q]; ph = [(img.get(x['a'], 0), img.get(x['b'], 0)) for x in q]; J[n] = (torch.tensor([[[(a, u), (a, v), (b, u), (b, v)] for x, (a, b) in zip(q, ph) for u, v in [(add(cap(x, False, w)), add(cap(x, True, w)))]] for w in range(3)]), torch.tensor(ok))
tell({n: (tuple(j.shape), int(o.sum())) for n, (j, o) in J.items()}, 'captions', len(texts), texts[:2])
CELLS = lambda f, ws=(0, 1, 2): {n: torch.stack([f(j[w].reshape(-1, 2)).reshape(-1, 4).float().cpu() if w in ws else torch.full((j.shape[1], 4), float('nan')) for w in range(3)]).masked_fill(~o[None, :, None], float('nan')) for n, (j, o) in J.items()}
def keep(name, C):
    torch.save(C, f'{CE}{name}.pt'); b = lambda s: ((s[:, 0] + s[:, 3] > s[:, 1] + s[:, 2]).float() + .5 * (s[:, 0] + s[:, 3] == s[:, 1] + s[:, 2]).float())[~s[:, 0].isnan()].mean().item(); tell('saved', name, 'old sets only:', {n: '%.3f' % b(c[0]) for n, c in C.items() if n[:3] == 'old'})
if MODE == 'c256':
    torch.set_grad_enabled(False); sc = open(os.path.join(here, 'arr_score.py')).read(); E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', '0']; exec(compile(sc[:sc.index('n, md, _, tok, _ = data.enc')], 'score_prefix', 'exec'), E); X, G, data = E['X'], E['G'], E['data']; S = G.load_sites('vgx', 'both'); C = G.encode_all(strs, data.V); assert (C[0][:, :2] > 0).all(), 'unknown noun'; tell('sites', len(S['mask']))
    def blocks(score, k):
        """score only the photo-caption cells that are needed: blocks of k photos x the captions they need"""
        def f(pc):
            u, inv = torch.unique(pc, dim=0, return_inverse=True); out = torch.empty(len(u)); pr, cnt = torch.unique_consecutive(u[:, 0], return_counts=True); end = cnt.cumsum(0)
            for s in range(0, len(pr), k): lo, hi = int(end[s - 1]) if s else 0, int(end[min(s + k, len(pr)) - 1]); z = u[lo:hi]; cs, ci = torch.unique(z[:, 1], return_inverse=True); P = score(pr[s:s + k], cs); out[lo:hi] = P[torch.searchsorted(pr[s:s + k], z[:, 0]).to(P.device), ci.to(P.device)].cpu()
            return out[inv]
        return f
    for s in range(3):
        rd = data.reader('c256', s).set(tau=.1); E['rd'] = rd; keep(f'c256_s{s}', CELLS(blocks(lambda r, c: X.cross(rd, S, r, [t[c] for t in C]), 20)))
        def words(r, c):
            T = E['tables'](S, r); d = lambda h, i: T[h][:, i[c].clamp(min=0).to(dev)].double() * (i[c] > 0).to(dev)[None]; return d(0, C[0][:, 0]) + d(0, C[0][:, 1]) + (d(1, C[1][:, 0, 0]) + d(1, C[1][:, 1, 0]))
        if s == 0: W = {n: c for n, c in CELLS(blocks(words, 100), (0,)).items() if 'colour' in n}; torch.save(W, CE + 'words_s0.pt'); tell('words one by one, old colour set: |evidence| max', (W['old_colour'][0] @ torch.tensor([1., -1., -1., 1.])).nan_to_num().abs().max().item())
if MODE == 'clip':
    import clip; torch.set_grad_enabled(False); g = {int(k): v for k, v in torch.load('data/vg/natural_pairs_clip.pt').items()}; h = {int(k): v for k, v in torch.load(O + 'clip16.pt').items()}; o = sorted(img, key=img.get); A = []
    for name, d in (('ViT-B/32', g), ('ViT-B/16', h)): m = clip.load(name, device=dev)[0].eval(); T = torch.cat([F.normalize(m.encode_text(clip.tokenize(texts[k:k + 512]).to(dev)).float(), dim=-1) for k in range(0, len(texts), 512)]); V = F.normalize(torch.stack([d[i].float() for i in o]).to(dev), dim=-1); A.append(lambda pc, V=V, T=T: 100 * (V[pc[:, 0].to(dev)] * T[pc[:, 1].to(dev)]).sum(-1))
    sys.path.insert(0, here); import gg as G; S = G.sites('data/react/graphs_vgx.pt', 'data/react/crops_vgx.pt'); m = clip.load('ViT-B/32', device=dev)[0].eval(); ph, pa, pi = {}, [], torch.zeros(len(texts), 2, dtype=torch.long)
    for i, z in enumerate(strs):
        if len(z['mods'][0]):
            for k in (0, 1): w = f"a photo of a {z['mods'][k][0]} {z['nouns'][k]}"; pi[i, k] = ph.setdefault(w, len(ph))
    pa = list(ph); T = torch.cat([F.normalize(m.encode_text(clip.tokenize(pa[k:k + 512]).to(dev)).float(), dim=-1) for k in range(0, len(pa), 512)]); X_ = F.normalize(torch.cat([S['feat'], S['glob'][:, None]], 1).to(dev).float(), dim=-1); M_ = torch.cat([S['mask'], torch.ones(len(S['mask']), 1, dtype=torch.bool)], 1).to(dev); has = torch.tensor([len(z['mods'][0]) > 0 for z in strs])
    def best(pc):
        o = []
        for q in pc.split(8192): c = torch.einsum('bsd,bkd->bsk', X_[q[:, 0].to(dev)], T[pi[q[:, 1]].to(dev)]).masked_fill(~M_[q[:, 0].to(dev)][..., None], -9); o.append(100 * c.amax(1).sum(-1).cpu().masked_fill(~has[q[:, 1]], 0.))
        return torch.cat(o)
    keep('clip_best_crop', CELLS(best)); keep('clip_b32', CELLS(A[0])); keep('clip_b16', CELLS(A[1])); keep('clip_both', CELLS(lambda pc: A[0](pc) + A[1](pc)))
if MODE == 'ladder':                                                 # the fair controls of arr_pairs_ctl.py ('regions'), retrained with the same seeds, because only their scores had been kept
    unit, crops = REST[0], 'crops' in REST[1:]; tag = '_crops' if crops else ''; cs = open(os.path.join(here, 'arr_pairs_ctl.py')).read(); a, b = cs.index("if MODE == 'ladder':"), cs.index("    aro = E['X'].Bo.imgmap('img_aro.pt')"); K = dict(REST=[f'{unit}:sum', 'regions'], here=here, os=os, sys=sys, json=json, pickle=pickle, torch=torch, F=F, dev=dev, tell=tell, OUT='out/gg/arr/', MODE='ladder'); exec(compile(cs[a:b], 'ladder', 'exec'), K); E = K['E']
    G = E['X'].G; S = G.grid_sites('vgx', ('glob',)); r32 = torch.load('data/react/graphs_vgx.pt', map_location='cpu', weights_only=False)['glob'].to(torch.float16); un = E['E']['unit']; GX = torch.cat([un(r32), un(S['glob'])], -1).to(dev); assert GX.shape[1] == E['GL'].shape[1]
    if crops:                                                            # + the 12 detector sites C256 reads, attention-pooled into the ONE photo vector (no phrase is ever assigned to a site); everything else as in the fair control
        def flat(gl, A, B, rows=None):
            r = slice(None) if rows is None else rows; return torch.cat([gl.half().cpu(), un(A['feat'][r]).half().flatten(1), un(B['feat'][r]).half().flatten(1), B['geom'][r].half().flatten(1), B['mask'][r].half()], 1)
        both = lambda sp: (G.sites(f'data/react/graphs_{sp}.pt', f'data/react/crops_{sp}.pt'), G.grid_sites(sp, ('box',))); d_ = E['data']; pr = lambda w, r: (d_.S[w]['g2'], d_.S[w]['gd'], r); GX = flat(GX, *both('vgx')).to(dev); E['GL'] = flat(E['GL'], *both('train')).to(dev); tell('train sites', tuple(E['GL'].shape))
        for k, v in list(E['sets'].items()): E['sets'][k] = (flat(v[0], *pr(*d_.sets[k][:2])).to(dev), *v[1:])
        E['bank'] = flat(E['bank'], *pr('bank', torch.arange(1000))).to(dev); Base, nn = E['Net'], torch.nn
        class CropNet(Base):
            def __init__(s, **k):
                w = E['GL']; E['GL'] = w[:1, :640]; super().__init__(**k); E['GL'] = w; s.si = nn.Sequential(nn.Linear(646, 512), nn.LayerNorm(512)); s.q0 = nn.Parameter(torch.randn(4, 512) * .5); s.at = nn.MultiheadAttention(512, 8, dropout=.1, batch_first=True); s.out = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 512))
            def img(s, g):
                g = g.float(); n = len(g); a, f32, f16, ge, m = g.split([640, 12 * 512, 12 * 128, 72, 12], 1); x = s.si(torch.cat([f32.view(n, 12, 512), f16.view(n, 12, 128), ge.view(n, 12, 6)], -1)); x = torch.cat([x, x.new_zeros(n, 1, 512)], 1); pad = torch.cat([m < .5, torch.zeros(n, 1, dtype=torch.bool, device=g.device)], 1); return F.normalize(s.f(a) + s.r(a) + s.out(s.at(s.q0.expand(n, -1, -1), x, x, key_padding_mask=pad, need_weights=False)[0].flatten(1)), dim=-1)
        E['Net'] = CropNet
    U = [[E['clean'](u) for u in E['units'](s, t, unit)] for t, s in zip(texts, strs)]; voc = {}; [voc.setdefault(u, len(voc)) for us in U for u in us]; ix = torch.full((len(U), max(map(len, U))), -1, dtype=torch.int32)
    for k, us in enumerate(U): ix[k, :len(us)] = torch.tensor([voc[u] for u in us], dtype=torch.int32)
    ix = ix.to(dev); Zc = E['ctext'](list(voc)); Z, Utr = E['build'](unit)
    for s in range(3):
        r = E['train'](Z, Utr, f'sum', s); m = r.pop('model'); tell(unit, 'seed', s, 'COCO5k rsum %.1f' % r['rsum']); torch.save(m.state_dict(), f'{O}{unit}{tag}_reg_s{s}.weights.pt')
        with torch.no_grad(): V, T = torch.cat([m.img(q) for q in GX.split(4096)]), torch.cat([m.txt(Zc, q) for q in ix.split(4096)]); e = m.ls.exp().clamp(max=100); keep(f'{unit}{tag}_reg_s{s}', CELLS(lambda pc: e * (V[pc[:, 0].to(dev)] * T[pc[:, 1].to(dev)]).sum(-1)))
if MODE == 'blip':
    import threading; from concurrent.futures import ThreadPoolExecutor; from arr_blip import load_photo; from transformers import BlipForImageTextRetrieval, AutoTokenizer; import zipfile; import numpy as np; import io; from PIL import Image; torch.set_grad_enabled(False)
    hub = '/cs/research/pplv/comp_bridge/qclip_wt/.hf/hub/models--Salesforce--blip-itm-base-coco/snapshots/'; path = hub + os.listdir(hub)[0]; m = BlipForImageTextRetrieval.from_pretrained(path).to(dev).half().eval(); tk = AutoTokenizer.from_pretrained(path); e = tk(texts, padding=True, return_tensors='pt'); ids, am = e.input_ids.to(dev), e.attention_mask.to(dev); names = {v: f'{k}.jpg' for k, v in img.items()}; loc = threading.local(); mu, sd = np.array([.48145466, .4578275, .40821073], 'float32'), np.array([.26862954, .26130258, .27577711], 'float32')
    def work(r):
        if not hasattr(loc, 'z'): loc.z = zipfile.ZipFile('data/vg/natural_pairs.zip')
        x = np.asarray(Image.open(io.BytesIO(loc.z.read(names[r]))).convert('RGB').resize((384, 384), Image.BICUBIC), dtype='float32') / 255; return torch.from_numpy(((x - mu) / sd).transpose(2, 0, 1).astype('float16'))
    need = torch.unique(torch.cat([j[0].reshape(-1, 2)[o.repeat_interleave(4)] for j, o in J.values()]), dim=0); pr, inv = torch.unique(need[:, 0], return_inverse=True); out = torch.empty(len(need))
    with ThreadPoolExecutor(8) as ex:
        for s in range(0, len(pr), 128):
            V = m.vision_model(pixel_values=torch.stack(list(ex.map(work, pr[s:s + 128].tolist()))).to(dev)).last_hidden_state
            for z in ((inv >= s) & (inv < s + 128)).nonzero()[:, 0].split(256): c = need[z, 1].to(dev); h = m.text_encoder(input_ids=ids[c], attention_mask=am[c], encoder_hidden_states=V[(inv[z] - s).to(dev)], encoder_attention_mask=torch.ones(len(z), V.shape[1], dtype=torch.long, device=dev), return_dict=True).last_hidden_state[:, 0]; q = m.itm_head(h).float(); out[z] = (q[:, 1] - q[:, 0]).cpu()
    key = need[:, 0] * len(texts) + need[:, 1]; keep('blip', CELLS(lambda pc: out[torch.searchsorted(key, pc[:, 0] * len(texts) + pc[:, 1]).clamp(max=len(key) - 1)], (0,)))
print('SCORE DONE', MODE, *REST)
