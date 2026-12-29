"""Random thinning of the VG facts to the sizes of VP and CG: weak_V5.pt, weak_V2.pt"""
import torch, random
S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; v = torch.load(S + 'weak_rows.pt'); N = sum(map(len, v['f1']))
for k, o in (('V5', 'VP'), ('V2', 'CG')):
    m = sum(map(len, torch.load(f'{S}weak_{o}.pt')['f1'])); rng = random.Random(1); f = [[t for t in q if rng.random() < m / N] for q in v['f1']]; print(k, 'facts', sum(map(len, f)), 'target', m, 'photos left', sum(bool(q) for q in f)); torch.save(dict(v, f1=f, f2=[[] for _ in f]), f'{S}weak_{k}.pt')
print('THIN DONE')
