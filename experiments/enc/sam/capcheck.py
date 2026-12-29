import os, sys; os.environ.setdefault('ENC_FEATS', '/tmp/tlimback_enc/'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; sys.argv = ['x', S + 'regs', S + 'joint', 'x']
import joint as Jn, ptr, gg as G, torch, pickle, collections
st = pickle.load(open(G.ST, 'rb')); T = st['train']; print({k: len(v) for k, v in st.items()}, type(T[0]), len(T[0])); print(T[0][0])
D = ptr.data(); d = torch.load(S + 'weak.pt'); r = torch.load(S + 'joint/rel.pt', mmap=True); print({k: (tuple(v.shape) if torch.is_tensor(v) else type(v)) for k, v in r.items()}, 'train rows', r['train']['row'][:3])
cn = collections.Counter()
for ss in T:
    for s in ss: cn.update(s['nouns'])
Vn = G.Vocab(cn, 3000); rel = r['train']; vg = collections.defaultdict(set); [vg[int(a)].update(n.tolist()) for a, n in zip(rel['row'], rel['noun'])]; R = sorted(vg)[:3000]
ov = lambda sh: sum(len({Vn(n) for s in T[R[(k + sh) % len(R)]] for n in s['nouns']} & vg[x]) for k, x in enumerate(R)) / len(R); print('nouns shared with the VG labels: same row %.2f, another photo %.2f' % (ov(0), ov(1)))
f = [sum(len(s['frames']) for s in T[x]) for x in D['train'][:9500]]; print('caption facts per photo', sum(f) / len(f), 'photos with none', sum(v == 0 for v in f)); print(collections.Counter(p for x in D['train'][:9500] for s in T[x] for _, p, _ in s['frames']).most_common(15)); print('CHECK DONE')
