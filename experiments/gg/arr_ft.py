"""The fair test of word order in COCO retrieval: CLIP B/32's TEXT encoder fine-tuned contrastively on frozen photo vectors (+ a linear map on them), on five kinds of captions:
  normal; both / holder / phrases = only the arrangement erased (arr_words.py, 8 versions, one drawn at every step); shuffled = all words in a fresh random order at every step.
Every model is trained and tested on its own kind of input, so a difference is what the erased part is worth to a strong scorer.  Order-free reading at test time = mean vector of 8 versions.
  arr_ft.py <seeds, e.g. 0,1,2>   -> out/gg/arr/ft_<kind>_s<seed>.json"""
import os, re, sys, json, random, collections, math, time, torch, torch.nn as nn, torch.nn.functional as F
seeds = [int(x) for x in sys.argv[1].split(',')]; KINDS_ = sys.argv[2].split(',') if len(sys.argv) > 2 else ('normal', 'both', 'shuffled', 'holder', 'phrases'); here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, 'ctrl.py')).read(); sys.path.insert(0, here); C = {'__name__': 'ctrl', '__file__': os.path.abspath(__file__)}
exec(compile(src[:src.index('# ---------------- evaluation sets')], 'ctrl_a', 'exec'), C); a, b = src.index('# ---------------- evaluation sets'), src.index('lme = lambda L'); exec(compile(src[a:b], 'ctrl_b', 'exec'), C)
G, dev, say, sets, GL, trT, trI, rec, clip = (C[k] for k in ('G', 'dev', 'say', 'sets', 'GL', 'trT', 'trI', 'rec', 'clip')); OUT = 'out/gg/arr/'; LEN = 40; EP = 12; BS = 1024
toks = lambda t: re.sub(r'[^\w\s]', ' ', str(t).lower()).split(); keep = [j for j, t in enumerate(trT) if t is not None]; Itr = trI[keep]
bpe = clip.simple_tokenizer.SimpleTokenizer(); cache = {}
def enc(w):
    if w not in cache: cache[w] = bpe.encode(w)
    return cache[w]
def table(texts, W=24):
    """word-level token table, so that a random word order is one gather on the GPU: ids [N, W, 4] (pieces of each word), n words"""
    ids = torch.zeros(len(texts), W, 4, dtype=torch.long); n = torch.zeros(len(texts), dtype=torch.long)
    for i, t in enumerate(texts):
        ws = toks(t)[:W]; n[i] = len(ws)
        for j, w in enumerate(ws): p = enc(w)[:4]; ids[i, j, :len(p)] = torch.tensor(p)
    return ids.to(dev), n.to(dev)
SOT, EOT = bpe.encoder['<|startoftext|>'], bpe.encoder['<|endoftext|>']
PM = torch.load('out/gg/arr/perm.pt', weights_only=False); PK = PM['kinds']
def tokens(tab, ix, kind, gen=None, v=None):
    """token matrix [B, LEN] of the chosen captions, words in normal or in random order"""
    ids, n = tab[0][ix], tab[1][ix]; B, W, P = ids.shape
    if kind in PK: v = torch.randint(8, (B,), device=dev, generator=gen) if v is None else torch.full((B,), v, device=dev); ids = ids.gather(1, tab[2][ix, PK.index(kind), v].long()[..., None].expand(-1, -1, P))
    if kind == 'shuffled': key = torch.rand(B, W, device=dev, generator=gen).masked_fill(torch.arange(W, device=dev)[None] >= n[:, None], 9.); ids = ids.gather(1, key.argsort(1)[..., None].expand(-1, -1, P))
    flat = ids.flatten(1); order = torch.sort((flat == 0).long(), dim=1, stable=True).indices; flat = flat.gather(1, order)[:, :LEN - 2]; k = (flat > 0).sum(1); x = torch.zeros(B, LEN, dtype=torch.long, device=dev); x[:, 0] = SOT; x[:, 1:LEN - 1] = flat; x[torch.arange(B, device=dev), k + 1] = EOT; return x
class Text(nn.Module):
    def __init__(s):
        super().__init__(); m, _ = clip.load('ViT-B/32', device=dev); m = m.float(); s.te, s.tr, s.ln = m.token_embedding, m.transformer, m.ln_final; s.pos, s.proj = nn.Parameter(m.positional_embedding[:LEN].detach().clone()), nn.Parameter(m.text_projection.detach().clone()); s.ls = nn.Parameter(torch.tensor(math.log(100.), device=dev)); s.im = nn.Linear(512, 512).to(dev); nn.init.zeros_(s.im.weight); nn.init.zeros_(s.im.bias)
        for r in s.tr.resblocks: r.attn_mask = m.transformer.resblocks[0].attn_mask[:LEN, :LEN].clone()
    def txt(s, x): h = s.te(x) + s.pos; h = s.ln(s.tr(h.permute(1, 0, 2)).permute(1, 0, 2)); return F.normalize(h[torch.arange(len(x), device=dev), x.argmax(-1)] @ s.proj, dim=-1)
    def img(s, g): return F.normalize(g + s.im(g), dim=-1)
tr = table([trT[j] for j in keep]); ev = {s: table(v[2][1]) for s, v in sets.items()}; tr, ev = (*tr, PM['perm']['train'].to(dev)), {s: (*t, PM['perm'][s].to(dev)) for s, t in ev.items()}; assert all(torch.equal(t[1].cpu().byte(), PM['words'][s]) for s, t in dict(ev, train=tr).items()); img = {s: F.normalize(v[0]['glob'][v[1]].float(), dim=-1).to(dev) for s, v in sets.items()}; ci = {s: v[2][2] for s, v in sets.items()}; GLd = GL.to(dev)
by = collections.defaultdict(list); [by[r].append(j) for j, r in enumerate(Itr.tolist())]; imgs = sorted(by); tab5 = torch.tensor([(by[r] * 5)[:5] for r in imgs], device=dev); imgs = torch.tensor(imgs, device=dev); say('tokens ready', len(keep), 'longest', int(tr[1].max()))
def vec(m, s, kind, draws):
    g = torch.Generator(device=dev).manual_seed(7); o = 0
    for d in range(draws): o = o + torch.cat([m.txt(tokens(ev[s], ix, kind, g, d if draws > 1 else None)).float() for ix in torch.arange(len(ci[s]), device=dev).split(2048)])
    return F.normalize(o, dim=-1)
def score(m, s, kind, draws=1):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): T, I = vec(m, s, kind, draws), m.img(img[s]).float()
    return rec(100 * I @ T.t(), ci[s])
for seed in seeds:
    for kind in KINDS_:
        f = f'{OUT}ft_{kind}_s{seed}.json'
        if os.path.exists(f): continue
        torch.manual_seed(seed); m = Text(); text = [p for k, p in m.named_parameters() if not k.startswith('im') and k != 'ls']; opt = torch.optim.AdamW([dict(params=text, lr=1e-5, weight_decay=.1), dict(params=[*m.im.parameters(), m.ls], lr=3e-4, weight_decay=1e-4)]); steps = EP * (len(imgs) // BS); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100) * .5 * (1 + math.cos(math.pi * min(1, i / steps)))); sc = torch.amp.GradScaler('cuda'); best = (-1, None); R = dict(zero={k: score(m, 'test', k) for k in ('normal', 'shuffled')})
        for e in range(EP):
            m.train(); tot = 0.
            for ix in torch.randperm(len(imgs), device=dev)[:len(imgs) // BS * BS].split(BS):
                cj = tab5[ix, torch.randint(5, (BS,), device=dev)]
                with torch.autocast('cuda', dtype=torch.float16): x, y = m.img(GLd[imgs[ix]]), m.txt(tokens(tr, cj, kind))
                lo = m.ls.exp().clamp(max=100) * x.float() @ y.float().t(); lab = torch.arange(BS, device=dev); l = (F.cross_entropy(lo, lab) + F.cross_entropy(lo.t(), lab)) / 2; opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); sch.step(); tot += l.item()
            m.eval(); v = score(m, 'val', kind)['rsum']; say(kind, 'seed', seed, 'epoch', e, 'loss %.3f' % (tot / (len(imgs) // BS)), 'val', v)
            if v > best[0]: best = (v, {k: z.detach().clone() for k, z in m.state_dict().items()})
        m.load_state_dict(best[1]); m.eval(); R.update(val=best[0], test={'normal order': score(m, 'test', 'normal'), 'own kind, one draw': score(m, 'test', kind), 'own kind, mean of 8': score(m, 'test', kind, 8), 'all words shuffled': score(m, 'test', 'shuffled')}); json.dump(R, open(f, 'w'), indent=1); say('RESULT trained', kind, 'seed', seed, 'CLIP before training', {k: x['rsum'] for k, x in R['zero'].items()}, {k: (x['rsum'], x['R']) for k, x in R['test'].items()}); del m, opt, best; torch.cuda.empty_cache()
print('FT DONE')
