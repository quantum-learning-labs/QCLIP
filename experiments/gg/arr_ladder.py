"""How should the TEXT be read?  Same photo vectors for every row (whole photo, B/32 + B/16 pass), same captions, same contrastive training as arr_obj.py's 'set'; only the text units change.
 units (each unit = the frozen CLIP B/32 text vector of its string, through one trained map shared by all units):
   words     nouns, modifiers, predicate words, one unit each                       (language knowledge of single words)
   phrases   noun phrases 'black couch' and whole predicates 'sitting on'           (+ meaning inside the phrase, + who holds the modifier)
   triples   phrases + 'black dog sitting on red couch'                             (+ who does what to whom)
   caption   the whole sentence as one unit
   raw       every word of the sentence on its own, also the ones the parser drops ('two', 'near', 'the')
 sum         unit vectors are added, the sum is normalised: every unit gives its own evidence
 set         a small net on top of the sum: units are read jointly, still without order
  arr_ladder.py <seeds> <unit:reader,...>   -> out/gg/arr/ladder_<unit>_<reader>.json"""
import os, sys, re, json, math, torch, torch.nn as nn, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); SEEDS_, RUNS = sys.argv[1], [x.split(':') for x in sys.argv[2].split(',')]; src = open(os.path.join(here, 'arr_obj.py')).read(); sys.argv = ['arr_obj.py', SEEDS_]; E = {'__name__': 'obj', '__file__': os.path.join(here, 'arr_obj.py')}
exec(compile(src[:src.index('Ctr = [c.to(dev)')], 'obj_a', 'exec'), E); B, X, data, dev, say, GL, inp, SEEDS, trS, trI = (E[k] for k in ('B', 'X', 'data', 'dev', 'say', 'GL', 'inp', 'SEEDS', 'trS', 'trI')); trT = B['trT']; clip = B['clip']
by = {}; [by.setdefault(r, []).append(j) for j, r in enumerate(trI.tolist())]; imgs = torch.tensor(sorted(by), device=dev); tab = torch.tensor([(by[int(r)] * 5)[:5] for r in imgs.tolist()], device=dev); sets = {k: (inp(v[0], v[1]), v[2], v[3], v[4]) for k, v in data.sets.items() if k in ('val', 'test')}; bank = inp('bank', torch.arange(1000))
cl = clip.load('ViT-B/32', device=dev)[0].eval(); bpe = clip.simple_tokenizer.SimpleTokenizer(); SOT, EOT = bpe.encoder['<|startoftext|>'], bpe.encoder['<|endoftext|>']; cache = {}
def enc(w):
    if w not in cache: cache[w] = bpe.encode(w)
    return cache[w]
@torch.no_grad()
def ctext(strings, bs=4096):
    """CLIP text vectors with a short context (the text encoder is causal, so dropping the padding changes nothing)"""
    ids = [[SOT] + [t for w in s.split() for t in enc(w)][:38] + [EOT] for s in strings]; n = torch.tensor([len(x) for x in ids]); order = n.argsort(); out = torch.empty(len(ids), 512, dtype=torch.half, device=dev)
    for r in order.split(bs):
        L = int(n[r].max()); x = torch.zeros(len(r), L, dtype=torch.long); [x.__setitem__((i, slice(0, len(ids[j]))), torch.tensor(ids[j])) for i, j in enumerate(r.tolist())]; x = x.to(dev); h = cl.token_embedding(x).half() + cl.positional_embedding[:L].half()
        for b in cl.transformer.resblocks: b.attn_mask = MASK[:L, :L]
        h = cl.ln_final(cl.transformer(h.permute(1, 0, 2)).permute(1, 0, 2)).half(); out[r.to(dev)] = F.normalize((h[torch.arange(len(r), device=dev), (n[r] - 1).to(dev)] @ cl.text_projection.half()).float(), dim=-1).half()
    return out
MASK = torch.full((77, 77), float('-inf'), device=dev, dtype=torch.half).triu(1); clean = lambda t: re.sub(r'[^\w\s]', ' ', str(t).lower()).strip()
chk = ['a red car on the road', 'black dog', 'sitting', 'a man riding a wave on top of a surfboard']; full_ = F.normalize(cl.encode_text(clip.tokenize(chk).to(dev)).float(), dim=-1).detach(); say('short text encoder against CLIP: smallest cosine %.5f' % (ctext(chk).float() * full_).sum(-1).min().item())
np_ = lambda s, k: ' '.join(list(s['mods'][k]) + [s['nouns'][k]])
def units(s, t, kind):
    if kind == 'caption': return [clean(t)]
    if kind == 'raw': return clean(t).split()
    if kind == 'words': return list(s['nouns']) + [w for ms in s['mods'] for w in ms] + [w for _, p, _ in s['frames'] for w in p.split()]
    u = [np_(s, k) for k in range(len(s['nouns']))] + [p for _, p, _ in s['frames']]
    return u + ([f"{np_(s, a)} {p} {np_(s, b)}" for a, p, b in s['frames']] if kind == 'triples' else [])
def build(kind, L=16):
    voc = {}; out = {}; L = 24 if kind == 'raw' else L
    for name, S, T in (('train', trS, trT), *((k, v[1], v[2]) for k, v in sets.items())):
        ix = torch.full((len(S), L), -1, dtype=torch.int32)
        for i, (s, t) in enumerate(zip(S, T)): u = [voc.setdefault(clean(x) or 'a', len(voc)) for x in units(s, t, kind)][:L]; ix[i, :len(u)] = torch.tensor(u, dtype=torch.int32)
        out[name] = ix.to(dev)
    Z = ctext(list(voc)); say(kind, 'distinct units', len(voc)); return Z, out
class Net(nn.Module):
    def __init__(s, w=512, d=512, joint=False):
        super().__init__(); s.f = nn.Sequential(nn.Linear(GL.shape[1], w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.r = nn.Linear(GL.shape[1], d); s.u = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Dropout(.1), nn.Linear(1024, 1024)); s.ur = nn.Linear(512, 1024); s.q = nn.Linear(1024, d); s.g = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)) if joint else None; s.ls = nn.Parameter(torch.tensor(math.log(20.)))
    def img(s, g): return F.normalize(s.f(g) + s.r(g), dim=-1)
    def txt(s, Z, ix): e = Z[ix.clamp(min=0).long()].float(); e = ((s.u(e) + s.ur(e)) * (ix >= 0)[..., None]).sum(1); return F.normalize(s.q(e) + (s.g(e) if s.g else 0.), dim=-1)
@torch.no_grad()
def evaluate(m, Z, U, k):
    g, _, _, ci = sets[k]; T = torch.cat([m.txt(Z, x) for x in U[k].split(8192)]); P = m.ls.exp().clamp(max=100) * m.img(g) @ T.t(); b = m.ls.exp().clamp(max=100) * m.img(bank) @ T.t(); return {'raw': X.recalls(X.ranks(P, P, ci)), 'pmi': X.recalls(X.ranks(Q := P - X.Bo.lme(b)[None], Q, ci))}
def train(Z, U, reader, seed, steps=6000, BS=1024):
    torch.manual_seed(seed); m = Net(joint=reader == 'set').to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + math.cos(math.pi * i / steps))); best = (-1, None, None); lab = torch.arange(BS, device=dev)
    for i in range(steps):
        r = torch.randperm(len(imgs), device=dev)[:BS]; j = tab[r, torch.randint(5, (BS,), device=dev)]
        with torch.autocast('cuda', dtype=torch.bfloat16): v, t = m.img(GL[imgs[r]]), m.txt(Z, U['train'][j])
        P = m.ls.exp().clamp(max=100) * v.float() @ t.float().t(); l = (F.cross_entropy(P, lab) + F.cross_entropy(P.t(), lab)) / 2; opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if (i + 1) % 750 == 0:
            m.eval(); v = evaluate(m, Z, U, 'val'); n = max(v, key=lambda k: sum(v[k])); m.train()
            if sum(v[n]) > best[0]: best = (sum(v[n]), n, {k: z.detach().clone() for k, z in m.state_dict().items()}, i + 1)
    m.load_state_dict(best[2]); m.eval(); t = evaluate(m, Z, U, 'test')[best[1]]; return dict(rsum=sum(t), R=t, val=best[0], norm=best[1], step=best[3])
last = None
for unit, reader in RUNS:
    if unit != last: Z = U = None; torch.cuda.empty_cache(); Z, U = build(unit); last = unit
    R = [train(Z, U, reader, s) for s in SEEDS]; r = torch.tensor([x['rsum'] for x in R]); say(f'== {unit:8s} {reader:4s} TEST rsum {r.mean():.1f} +- {r.std() if len(r) > 1 else 0:.1f}  ({" ".join("%.1f" % x for x in r)})  photo for caption {sum(sum(x["R"][:3]) for x in R) / len(R):.1f}  caption for photo {sum(sum(x["R"][3:]) for x in R) / len(R):.1f}  val {sum(x["val"] for x in R) / len(R):.1f} steps {[x["step"] for x in R]}'); json.dump(R, open(f'out/gg/arr/ladder_{unit}_{reader}.json', 'w'), indent=1)
print('LADDER DONE')
