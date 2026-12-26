"""A stronger text-only guess of the arrangement: GPT-2 fine-tuned on the COCO training captions (text only) scores each test caption against its own rearrangements (arr_blip.rearrange).
p(real arrangement | words) = softmax of the sentence log-probabilities.  Rearranged sentences can also be slightly ungrammatical, so this UNDER-states what the words leave open; the small word model of arr_text.py over-states it.
Then the perfect-reader computation of arr_score.py is repeated with these probabilities.    -> out/gg/arr/lm.pt, lm.json"""
import os, sys, json, math, random, time, collections, torch, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); OUT = 'out/gg/arr/'
src = open(os.path.join(here, 'arr_score.py')).read(); E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', '0']; exec(compile(src[:src.index("P = data.scores(rd, FAM, 'test')[1]")], 'score_prefix', 'exec'), E); torch.set_grad_enabled(True)
import pickle, re, structure as ST; sys.argv = ['arr_blip.py', 'none']; import arr_blip as AB
G, dev, data, X, W, ci, own = (E[k] for k in ('G', 'dev', 'data', 'X', 'W', 'ci', 'own')); W = W.cpu(); [E.pop(k, None) for k in ('W', 'T', 'Tb', 'L', 'b', 'T1', 'T1b', 'C', 'rd')]; torch.cuda.empty_cache(); ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); lem = lambda w: ST.lem(w, 'n'); rng = random.Random(0); S, T = data.sets['test'][2:4]
A = [AB.rearrange(t, s, lem, rng, cap=30) for s, t in zip(S, T)]; r5 = random.Random(0); A5 = [AB.rearrange(t, s, lem, r5) for s, t in zip(S, T)];      # A5 = the alternatives BLIP read (arr_blip.py)
norm = lambda t: ' '.join(re.findall(r"[a-z0-9']+", str(t).lower()))
from transformers import GPT2LMHeadModel, GPT2TokenizerFast; name = 'openai-community/gpt2'; tk = GPT2TokenizerFast.from_pretrained(name); m = GPT2LMHeadModel.from_pretrained(name).to(dev); EOS = tk.eos_token_id
tr = pickle.load(open(G.D + 'mscoco/processed/tn/train.pkl', 'rb')); txt = [norm(t) for c in tr['captions'] for t in c]
def batchify(ts, L=36):
    e = tk(ts, add_special_tokens=False)['input_ids']; x = torch.full((len(e), L), EOS); n = torch.zeros(len(e), dtype=torch.long)
    for i, r in enumerate(e): r = [EOS] + r[:L - 2] + [EOS]; x[i, :len(r)] = torch.tensor(r); n[i] = len(r)
    return x, n
def nll(x, n):
    """-log p(sentence), with the word scores computed only where there are words"""
    L = int(n.max()); x = x[:, :L].to(dev); n = n.to(dev); on = torch.arange(L, device=dev)[None] < n[:, None]; h = m.transformer(input_ids=x, attention_mask=on.long()).last_hidden_state[:, :-1]; v = on[:, 1:]
    l = F.cross_entropy(m.lm_head(h[v]).float(), x[:, 1:][v], reduction='none'); return torch.zeros(len(x), device=dev).index_add_(0, v.nonzero()[:, 0], l)
x, n = batchify(txt); say('training captions', len(x)); opt = torch.optim.AdamW(m.parameters(), 5e-5, weight_decay=.01); EP, BS = 2, 128; steps = EP * (len(x) // BS); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 100) * (1 - i / (steps + 1))); k = 0; m.train()
for ep in range(EP):
    for ix in torch.randperm(len(x))[:len(x) // BS * BS].split(BS):
        with torch.autocast('cuda', dtype=torch.bfloat16): l = nll(x[ix], n[ix]).sum() / n[ix].sum().to(dev)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step(); k += 1
        if k % 1000 == 0: say('step', k, 'of', steps, 'nats per token %.3f' % l.item())
m.eval(); flat = [(c, g, t) for c, a in enumerate(A) for g, (_, t) in enumerate(a)]; xs, ns = batchify([norm(t) for _, _, t in flat]); s = torch.empty(len(flat))
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for r in ns.argsort().split(256): s[r] = -nll(xs[r], ns[r]).float().cpu()
st = {}; [st.setdefault(c, []).append((A[c][g][0], v)) for (c, g, _), v in zip(flat, s.tolist())]; res = collections.defaultdict(list); lp = {}
for c, v in st.items():
    real = v[0][1]
    for kind in ('holder', 'direction', 'both'):
        alt = [z for k_, z in v[1:] if kind == 'both' or k_ == kind]
        if alt: p = -math.log(1 + sum(math.exp(min(z - real, 50)) for z in alt)); res[kind].append((p, max(alt) <= real)); lp[c, kind] = p
R = {k: dict(captions=len(v), bits=-sum(p for p, _ in v) / len(v) / math.log(2), default_right=sum(o for _, o in v) / len(v)) for k, v in res.items()}; [print(k, {a: round(b, 3) for a, b in v.items()}) for k, v in R.items()]
five = [[t for _, t in a] for a in A5]; uq = sorted({t for a in five for t in a}); xs, ns = batchify([norm(t) for t in uq]); u = torch.empty(len(uq))
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for r in ns.argsort().split(256): u[r] = -nll(xs[r], ns[r]).float().cpu()
at = {t: i for i, t in enumerate(uq)}; tab = torch.full((len(five), 6), float('nan')); [tab.__setitem__((c, slice(0, len(a))), u[[at[t] for t in a]]) for c, a in enumerate(five) if a]; torch.save(dict(lp=lp, five=tab, kinds=[[k for k, _ in a] for a in A5]), OUT + 'lm.pt'); say('scores of the alternatives BLIP read', tuple(tab.shape)); ppl = json.load(open(OUT + 'people.json')); g = torch.Generator(device=dev).manual_seed(0); del m, opt; torch.cuda.empty_cache(); W = W.to(dev); base = X.rsum(X.ranks(W, W, ci))
def perfect(name, kinds, frac, draws=3):
    q, h = [], 0.
    for _ in range(draws):
        l = torch.zeros(len(ci), device=dev)
        for kd in kinds:
            cs = [c for c, k_ in lp if k_ == kd]; v = torch.tensor([lp[c, kd] for c in cs], device=dev); on = torch.rand(len(cs), generator=g, device=dev) < frac[kd]; l.index_add_(0, torch.tensor(cs, device=dev)[on], v[on])
        P = W + torch.where(torch.rand(W.shape, generator=g, device=dev) < l.exp()[None], -l[None], torch.full_like(l, -60.)[None]); P[ci, own] = W[ci, own] - l; r = X.recalls(X.ranks(P, P, ci)); q.append(torch.tensor([sum(r), sum(r[:3]), sum(r[3:])])); h -= l.mean().item() / math.log(2) / draws; del P
    v = torch.stack(q).mean(0).tolist(); R[name] = dict(rsum=v[0], gain=v[0] - base, t2i=v[1], i2t=v[2], bits=h); say(f'{name:72s} rsum {v[0]:.1f} gain {v[0] - base:+.1f} ({v[1]:.1f} / {v[2]:.1f}) bits {h:.3f}')
with torch.no_grad():
    one = dict(holder=1., direction=1.); vis = {k: ppl[k]['kappa'] for k in one}; perfect('LM guess, all visible: holder', ('holder',), one); perfect('LM guess, all visible: direction', ('direction',), one); perfect('LM guess, all visible: holder + direction', ('holder', 'direction'), one); perfect('LM guess, visible as often as people agree: holder + direction', ('holder', 'direction'), vis)
json.dump(R, open(OUT + 'lm.json', 'w'), indent=1); print('LM DONE')
