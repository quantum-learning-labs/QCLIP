"""Why does OUR model gain so little from the arrangement?  Two words read on the same site give the same product in every arrangement, so such a question carries no evidence at all.
C256 (failed-read weight .1) on COCO5k captions, each with its own photo: where do the two nouns of a question sit, and how well does the model answer it, split by that?
Answer measure = its preference for the real arrangement is stronger with the right photo than with a wrong photo (.5 = chance; the words' own bias cancels).
  arr_form.py <seed>  -> out/gg/arr/form_s<seed>.json"""
import os, sys, json, math, random, copy, torch, collections
seed = int(sys.argv[1]); sys.argv = ['dials.py', 'none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dials as X
G, dev = X.G, X.dev; torch.set_grad_enabled(False); data = X.Data(['c256']); rd = data.reader('c256', seed).set(tau=.1); S = data.S['test']['c256']; _, rows, caps, _, ci = data.sets['test']; ci = ci.cpu(); V = data.V; rng = random.Random(0); R = {}; MM = G.MM
Q = collections.defaultdict(list)
for c in rng.sample(range(len(caps)), len(caps)):
    s = caps[c]; N = s['nouns'][:G.K]; hs = [(k, m, l) for k, ms in enumerate(s['mods'][:len(N)]) for m in ms[:MM] for l in range(len(N)) if N[l] != N[k] and m not in s['mods'][l] and len(s['mods'][l]) < MM and V['m'](m)]; fs = [(f, a, b) for f, (a, p, b) in enumerate(s['frames'][:G.FF]) if a < len(N) and b < len(N) and N[a] != N[b]]
    if hs and len(Q['holder']) < 9000: k, m, l = rng.choice(hs); t = copy.deepcopy(s); t['mods'][k].remove(m); t['mods'][l].append(m); Q['holder'].append((c, s, t, k, l))
    if fs and len(Q['direction']) < 9000: f, a, b = rng.choice(fs); t = copy.deepcopy(s); t['frames'][f] = (b, s['frames'][f][1], a); Q['direction'].append((c, s, t, a, b))
for kind, q in Q.items():
    I = rows[ci[[x[0] for x in q]]]; r = X.control(rd, S, (G.encode_all([x[1] for x in q], V), G.encode_all([x[2] for x in q], V), I)); win = ((r['true'][None] > r['other']).float() + .5 * (r['true'][None] == r['other']).float()).mean(0)
    n = torch.tensor([[V['n'](x[1]['nouns'][j]) for j in x[3:5]] for x in q], device=dev); md = torch.full((len(q), 2, MM), -1, device=dev)
    for i, x in enumerate(q):
        for j, k in enumerate(x[3:5]):
            for e, m in enumerate(x[1]['mods'][k][:MM]): md[i, j, e] = V['m'](m)
    post = []
    for ix in torch.arange(len(q)).split(64):
        T = rd.state(S, I[ix]); ar = torch.arange(len(ix), device=dev)[:, None]; U = T['logpi'][:, None] + T['n'].transpose(1, 2)[ar, n[ix]] + (T['m'].transpose(1, 2)[ar[..., None], md[ix].clamp(min=0)] * (md[ix] >= 0)[..., None]).sum(2); post.append(U.masked_fill(~T['valid'][:, None], X.NEG).softmax(-1).cpu())
    p = torch.cat(post); a = p.argmax(-1); boxes = (a >= 2).all(1); diff = a[:, 0] != a[:, 1]; share = dict(null=p[..., 0].mean().item(), whole_photo=p[..., 1].mean().item(), boxes=p[..., 2:].sum(-1).mean().item())
    grp = {'on two different boxes': boxes & diff, 'on the same box': boxes & ~diff, 'at least one on the whole photo or nowhere': ~boxes}; pr = (p[:, 0, 2:].sum(-1) * p[:, 1, 2:].sum(-1) - (p[:, 0, 2:] * p[:, 1, 2:]).sum(-1)); mag = (r['true'][None] - r['other']).mean(0)
    R[kind] = dict(n=len(q), share=share, right_photo_beats_wrong=win.mean().item(), expected_share_two_boxes=pr.mean().item(), groups={k: dict(share=m.float().mean().item(), right_photo_beats_wrong=win[m].mean().item(), bits=mag[m].mean().item() / math.log(2)) for k, m in grp.items()})
    print(kind, 'questions', len(q), '| a noun sits: nowhere %.2f, whole photo %.2f, a box %.2f' % tuple(share.values()), '| right photo beats wrong photo %.3f' % win.mean().item(), '| both nouns on two different boxes, probability %.2f' % pr.mean().item()); [print(f'    {k:44s} share {v["share"]:.2f}  right beats wrong {v["right_photo_beats_wrong"]:.3f}  extra log-odds with the right photo {v["bits"]:+.2f} bits') for k, v in R[kind]['groups'].items()]
json.dump(R, open(f'out/gg/arr/form_s{seed}.json', 'w'), indent=1); print('FORM DONE')
