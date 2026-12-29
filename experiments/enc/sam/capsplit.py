"""Per-item gains split by how often captions mention the items' noun pairs (exploratory; saved scores only)"""
import os, sys, json, collections, pickle, torch
os.environ['ENC_FEATS'] = '/tmp/tlimback_enc/'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; sys.argv = ['x', S + 'regs', S + 'joint', 'x']; import joint as Jn, ptr, gg as G
IT = json.load(open(S + 'fresh_items.json')); st = pickle.load(open(G.ST, 'rb')); LM = json.load(open('out/gg/lemmas.json')); cn = collections.Counter(n for ss in st['train'] for s in ss for n in s['nouns']); Vn = G.Vocab(cn, 3000)
def N(w): w = str(w).lower().strip(); return Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w)
def count(f):
    d = torch.load(f, mmap=True); T = d['triple'].tolist(); c, p = collections.Counter(x for q in d['f1'] for x in q), collections.Counter()
    for t, k in c.items(): p[tuple(T[t][:2])] += k
    return p, sum(c.values())
(cp, nc), (vg, nv) = count('/tmp/tlimback_scale/weak_D2.pt'), count(S + 'weak_rows.pt'); q = [[(N(x['noun']), N(f['o'])) for f in x['facts']] for x in IT]; lo = torch.tensor([min(cp[t] for t in z) for z in q]).float(); al = [t for z in q for t in z]
print('test facts whose noun pair is mentioned: never in captions %.2f, never in VG %.2f' % (sum(cp[t] == 0 for t in al) / len(al), sum(vg[t] == 0 for t in al) / len(al)), '| per 100k facts, median: captions %.1f VG %.1f' % (sorted(cp[t] / nc * 1e5 for t in al)[len(al) // 2], sorted(vg[t] / nv * 1e5 for t in al)[len(al) // 2]))
o = lo.argsort(stable=True); g = [o[:245], o[245:490], o[490:]]; print('least-mentioned pair, caption count, thirds:', [(int(lo[k].min()), int(lo[k].max())) for k in g]); Z = {k: torch.load(f'{S}{d}/group_fresh.pt')[0] for k, d in (('VG facts', 'weak1'), ('VG 5 per photo', 'weak_V5'), ('captions 9.5k labelled', 'weak_CL'), ('captions all, detector', 'weak_D2'), ('captions all labelled', 'weak_L2'), ('trained with boxes', 'joint'))}
for k, z in Z.items():
    d = z['true', 'J'][0] - z['true', 'C'][0]; r = []
    for s in g: e = d[s]; J = torch.randint(len(s), (4000, len(s)), generator=torch.Generator().manual_seed(0)); a = e[J].mean(1).quantile(torch.tensor([.025, .975]).double()); r.append(f"J {z['true', 'J'][0][s].mean():.3f} gain {e.mean():+.3f} [{a[0]:+.3f}, {a[1]:+.3f}]")
    print(f'SPLIT {k:24s} rare: {r[0]} | middle: {r[1]} | often: {r[2]}')
print('SPLIT DONE')
