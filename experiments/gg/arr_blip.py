"""Real photos, real reader: does ARRANGEMENT evidence improve COCO5k rankings once the words are read well?  Reader = BLIP base fine-tuned on COCO (cross-encoder with a match score), used as a measuring tool only.
For a caption c, alternatives = the same words rearranged by one step (a modifier moved to another noun, or subject and object exchanged).  s_g(i) = BLIP's match score of arrangement g with photo i.
  words only          a ranker that sees C256's word score and the SET {s_g(i)} without being told which g is the real caption (symmetric features only, so it cannot use the arrangement of the query)
  words + arrangement the same ranker, also told which one is the caption
Candidates: 32 best by C256's word score.  Rankers are cross-fitted over photos.
  arr_blip.py read     BLIP scores -> out/gg/arr/blip.pt (GPU)
  arr_blip.py rank     rankers and paired intervals -> out/gg/arr/blip.json"""
import io, json, math, os, random, re, sys, time, zipfile, collections, multiprocessing as mp, torch, torch.nn as nn, torch.nn.functional as F
MODE = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); OUT = 'out/gg/arr/'; K = 32; NQ = int(os.environ.get('NQ', 4000)); t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True)
EMPTY = {'it', 'they', 'them', 'there', 'us', 'we', 'you', 'he', 'she', 'him', 'i', 'that', 'which', 'who', 'what', 'one', 'other', 'each', 'this', 'these', 'those', 'something', 'someone', 'several', 'some', 'two', 'three', 'group', 'bunch', 'couple', 'pair', 'lot', 'front', 'top', 'side', 'back', 'view', 'image', 'picture', 'photo'}


def rearrange(text, s, lem, rng, cap=5):
    """captions with the same words in another arrangement, one step away from the real one"""
    w = re.findall(r"[a-z0-9']+", text.lower()); pos, p = [], -1
    for x in s['nouns']:
        q = next((i for i in range(p + 1, len(w)) if lem(w[i]) == x or w[i] == x), None)
        if q is None: return []
        pos.append(q); p = q
    span, held = [], []
    for k, (q, ms) in enumerate(zip(pos, s['mods'])):
        lo = pos[k - 1] + 1 if k else 0; at = {m: next((i for i in range(q - 1, lo - 1, -1) if lem(w[i]) == m or w[i] == m), None) for m in ms}; a = q
        while a - 1 >= lo and (a - 1) in at.values(): a -= 1
        span.append((a, q)); held += [(k, m, i) for m, i in at.items() if i is not None and a <= i < q]
    fix = lambda t: ' '.join(('an' if t[i + 1][0] in 'aeiou' else 'a') if x in ('a', 'an') and i + 1 < len(t) else x for i, x in enumerate(t)); ok = lambda k: s['nouns'][k] not in EMPTY; out = []
    for k, m, i in held:
        for l in range(len(pos)):
            if l != k and ok(l) and ok(k) and s['nouns'][l] != s['nouns'][k] and m not in s['mods'][l]: t = [(x if j != i else None) for j, x in enumerate(w)]; a = span[l][0]; t = t[:a] + [w[i]] + t[a:]; out.append(('holder', fix([x for x in t if x is not None])))
    for a, pr, b in s['frames']:
        if a != b and ok(a) and ok(b) and s['nouns'][a] != s['nouns'][b] and span[a][1] < span[b][0]: (a0, a1), (b0, b1) = span[a], span[b]; out.append(('direction', fix(w[:a0] + w[b0:b1 + 1] + w[a1 + 1:b0] + w[a0:a1 + 1] + w[b1 + 1:])))
    seen = {fix(w)}; out = [o for o in out if not (o[1] in seen or seen.add(o[1]))]; rng.shuffle(out); return [('real', fix(w))] + out[:cap] if out else []


def load_photo(a):
    z, name = a; global _z
    if '_z' not in globals(): _z = zipfile.ZipFile(z)
    from PIL import Image; import numpy as np
    x = np.asarray(Image.open(io.BytesIO(_z.read(name))).convert('RGB').resize((384, 384), Image.BICUBIC), dtype='float32') / 255; return ((x - np.array([.48145466, .4578275, .40821073], dtype='float32')) / np.array([.26862954, .26130258, .27577711], dtype='float32')).transpose(2, 0, 1).astype('float16')


def read():
    import pickle, structure as ST
    src = open(os.path.join(here, 'arr_score.py')).read(); E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', '0']; exec(compile(src[:src.index("P = data.scores(rd, FAM, 'test')[1]")], 'score_prefix', 'exec'), E)
    W, ci, dev, data, G = E['W'], E['ci'], E['dev'], E['data'], E['G']; ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); lem = lambda w: ST.lem(w, 'n'); rng = random.Random(0); S, T = data.sets['test'][2:4]; A = [rearrange(t, s, lem, rng) for s, t in zip(S, T)]; have = torch.tensor([len(a) > 0 for a in A]); say('captions with a rearrangement', int(have.sum()), 'of', len(A), collections.Counter(k for a in A for k, _ in a))
    [print('   ', a) for a in rng.sample([a for a in A if a], 6)]
    import pandas as pd; df = pickle.load(open(G.D + 'mscoco/processed/validation.pkl', 'rb')); zf = os.path.realpath(G.D + 'mscoco/raw/images/val2017.zip'); names = [f'val2017/{int(k):012d}.jpg' for k in df['image_id']]
    first = {}; order = list(range(len(A))); rng.shuffle(order); [first.setdefault(int(ci[c]), c) for c in order if have[c]]; qc = sorted(first.values()); rng.shuffle(qc); qc = sorted(qc[:NQ])                                        # one caption per photo
    qi = sorted(rng.sample(range(5000), NQ)); wt = W[:, qc]; tp = wt.topk(K, 0).indices.t().cpu(); ip = W[qi].topk(K, 1).indices.cpu(); say('queries', len(qc), len(qi), 'right photo among the candidates %.3f' % (tp == ci[qc].cpu()[:, None]).any(1).float().mean().item()); wv = W.cpu()
    from transformers import BlipForImageTextRetrieval, AutoTokenizer; hub = '/cs/research/pplv/comp_bridge/qclip_wt/.hf/hub/models--Salesforce--blip-itm-base-coco/snapshots/'; path = hub + os.listdir(hub)[0]; del W, wt; [E.pop(k) for k in ('W', 'T', 'Tb', 'L', 'b') if k in E]; torch.cuda.empty_cache()
    m = BlipForImageTextRetrieval.from_pretrained(path).to(dev).half().eval(); tk = AutoTokenizer.from_pretrained(path); say('BLIP loaded'); V = torch.empty(5000, 577, 768, dtype=torch.half, device=dev)
    with mp.get_context('spawn').Pool(7) as pool:
        buf, at = [], 0
        for x in pool.imap(load_photo, [(zf, n) for n in names], chunksize=16):
            buf.append(torch.from_numpy(x))
            if len(buf) == 64 or at + len(buf) == 5000: V[at:at + len(buf)] = m.vision_model(pixel_values=torch.stack(buf).to(dev)).last_hidden_state; at += len(buf); buf = []
    say('photos encoded', at); cs = [c for c in range(len(A)) if A[c]]; txt = [t for c in cs for _, t in A[c]]; st = {}; k = 0
    for c in cs: st[c] = k; k += len(A[c])
    enc = tk(txt, padding='max_length', truncation=True, max_length=32, return_tensors='pt'); ids, am = enc.input_ids.to(dev), enc.attention_mask.to(dev)
    def pairs(text, photo):
        o = torch.empty(len(text), device=dev); order = am[text.to(dev)].sum(1).argsort().cpu()                                      # equal lengths together
        for r in order.split(768):
            x, p = text[r].to(dev), photo[r].to(dev); L = int(am[x].sum(1).max())
            with torch.no_grad(): h = m.text_encoder(input_ids=ids[x, :L], attention_mask=am[x, :L], encoder_hidden_states=V[p], encoder_attention_mask=torch.ones(len(x), 577, dtype=torch.long, device=dev), return_dict=True).last_hidden_state[:, 0]; z = m.itm_head(h).float(); o[r.to(dev)] = z[:, 1] - z[:, 0]
        return o.cpu()
    def rows(items):          # items: (caption, photo) -> [n, 1 + 5] scores, first = the real caption, nan = no alternative
        t, p, w = [], [], []
        for n, (c, i) in enumerate(items):
            for g in range(len(A[c])): t.append(st[c] + g); p.append(i); w.append((n, g))
        s = pairs(torch.tensor(t), torch.tensor(p)); o = torch.full((len(items), 6), float('nan')); w = torch.tensor(w); o[w[:, 0], w[:, 1]] = s; return o
    q1 = [(c, int(i)) for c, r in zip(qc, tp) for i in r]; s1 = rows(q1).view(len(qc), K, 6); say('photo-for-caption pairs read', len(q1)); out = dict(qc=torch.tensor(qc), own=ci[qc].cpu(), photos=tp, w1=torch.stack([wv[tp[n], c] for n, c in enumerate(qc)]), s1=s1, kinds=[[k for k, _ in A[c]] for c in qc])
    torch.save(out, OUT + 'blip.pt'); q2 = [(int(c), i) for i, r in zip(qi, ip) for c in r]; ok = [n for n, (c, _) in enumerate(q2) if A[c]]; s2 = torch.full((len(q2), 6), float('nan')); s2[ok] = rows([q2[n] for n in ok])
    bare = [n for n, (c, _) in enumerate(q2) if not A[c]]                                                                       # captions with no rearrangement: their own score in every feature
    e2 = tk([T[q2[n][0]].lower() for n in bare], padding='max_length', truncation=True, max_length=32, return_tensors='pt'); ids, am = e2.input_ids.to(dev), e2.attention_mask.to(dev); s2[bare, 0] = pairs(torch.arange(len(bare)), torch.tensor([q2[n][1] for n in bare]))
    out.update(qi=torch.tensor(qi), caps=ip, own2=(ci.cpu()[ip] == torch.tensor(qi)[:, None]), w2=torch.stack([wv[i, ip[n]] for n, i in enumerate(qi)]), s2=s2.view(len(qi), K, 6)); torch.save(out, OUT + 'blip.pt'); say('caption-for-photo pairs read', len(q2)); print('READ DONE')


def feats(w, s):
    """words-only features (symmetric in the arrangements) and arrangement features"""
    x = s.nan_to_num(-1e4); n = (~s.isnan()).sum(-1, keepdim=True).float(); srt = x.sort(-1, descending=True).values; mean = s.nan_to_num(0).sum(-1, keepdim=True) / n; mn = s.nan_to_num(1e4).min(-1, keepdim=True).values; lse = torch.logsumexp(x, -1, keepdim=True); sec = torch.where(n > 1, srt[..., 1:2], srt[..., :1])
    sym = torch.cat([w[..., None], srt[..., :1], sec, mean, mn, lse, srt[..., :1] - mn], -1); arr = torch.cat([s[..., :1], s[..., :1] - mean, s[..., :1] - lse, s[..., :1] - srt[..., :1]], -1); return sym, arr


def ranker(X, Y, folds, seeds=3, epochs=60):
    """X [Q, K, D] features, Y [Q, K] right answers; softmax ranker (linear + small net), cross-fitted -> scores [Q, K]"""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; X, Y = X.to(dev), Y.to(dev); out = torch.zeros(Y.shape, device=dev); X = torch.cat([X, X - X.mean(1, keepdim=True)], -1)
    for f in folds.unique():
        tr, te = (folds != f).to(dev), (folds == f).to(dev); use = tr & Y.any(1); mu, sd = X[use].flatten(0, 1).mean(0), X[use].flatten(0, 1).std(0) + 1e-3; Z = (X - mu) / sd
        for q in range(seeds):
            torch.manual_seed(q); lin, net = nn.Linear(Z.shape[-1], 1).to(dev), nn.Sequential(nn.Linear(Z.shape[-1], 48), nn.GELU(), nn.Dropout(.1), nn.Linear(48, 1)).to(dev); opt = torch.optim.AdamW([*lin.parameters(), *net.parameters()], 3e-3, weight_decay=.05); ix = use.nonzero().squeeze(1)
            for e in range(epochs):
                net.train()
                for r in ix[torch.randperm(len(ix), device=dev)].split(256): z = (lin(Z[r]) + net(Z[r])).squeeze(-1); l = -(torch.logsumexp(z.masked_fill(~Y[r], -1e9), 1) - torch.logsumexp(z, 1)).mean(); opt.zero_grad(); l.backward(); opt.step()
            net.eval()
            with torch.no_grad(): z = (lin(Z[te]) + net(Z[te])).squeeze(-1); out[te] += torch.log_softmax(z, 1) / seeds
    return out.cpu()


def rank():
    D = torch.load(OUT + 'blip.pt', weights_only=False); R = {}; g = torch.Generator().manual_seed(0)
    s = D['s1']; own = D['photos'] == D['own'][:, None]; alt = ~s[..., 1:].isnan(); kinds = D['kinds']; right = (s[..., :1] > s[..., 1:]).float() + .5 * (s[..., :1] == s[..., 1:]).float()
    for kind in ('holder', 'direction'):
        m = torch.tensor([[(k[j + 1] == kind) if j + 1 < len(k) else False for j in range(5)] for k in kinds])[:, None].expand(-1, K, -1) & alt; a, b = m & own[..., None], m & ~own[..., None]; R[f'reader, {kind}'] = dict(right_photo=right[a].mean().item(), other_candidates=right[b].mean().item(), n=int(a.sum())); print(f'BLIP prefers the real caption over the rearranged one ({kind}): right photo {right[a].mean():.3f} (n {int(a.sum())}), other candidate photos {right[b].mean():.3f}')
    for side, w, s, Y in (('photo for caption', D['w1'], D['s1'], own), ('caption for photo', D['w2'], D['s2'], D['own2'])):
        sym, arr = feats(w, s); folds = torch.randint(4, (len(w),), generator=g); Z = {'C256 words': w, 'words only': ranker(sym, Y, folds), 'words + arrangement': ranker(torch.cat([sym, arr], -1), Y, folds), 'BLIP score of the caption alone': s[..., 0]}; hit = {}
        for n, z in Z.items():
            best = z.masked_fill(~Y, -1e9).max(1).values; rk = (z > best[:, None]).sum(1).float() + 1e3 * (~Y.any(1)).float(); hit[n] = torch.stack([(rk < k).float() for k in (1, 5, 10)], 1) * 100; R[f'{side}, {n}'] = hit[n].mean(0).tolist(); print(f'{side:18s} {n:34s} R@1/5/10 ' + ' '.join('%.1f' % x for x in hit[n].mean(0)) + '  sum %.1f' % hit[n].mean(0).sum())
        d = hit['words + arrangement'] - hit['words only']; bs = torch.stack([d[torch.randint(len(d), (len(d),), generator=g)].mean(0) for _ in range(2000)]); q = lambda x: (x.quantile(.025).item(), x.quantile(.975).item()); R[f'{side}, gain'] = dict(R1=(d.mean(0)[0].item(), *q(bs[:, 0])), sum=(d.mean(0).sum().item(), *q(bs.sum(1)))); print(f'{side}: arrangement adds R@1 %+.2f [%+.2f, %+.2f], sum %+.2f [%+.2f, %+.2f]' % (*R[f'{side}, gain']['R1'], *R[f'{side}, gain']['sum']), flush=True)
    json.dump(R, open(OUT + 'blip.json', 'w'), indent=1); print('RANK DONE')


if __name__ == '__main__':
    with torch.set_grad_enabled(MODE != 'read'): dict(read=read, rank=rank)[MODE]()
