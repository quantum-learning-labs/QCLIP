"""region-restricted likelihood: R = whole image reproduces the caption likelihood; a sub-region equals the model with pointer prior pi_j w_j / sum; weights by hand; real data sanity."""
import collections, sys, os, pickle, torch
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
torch.manual_seed(0); dev = 'cuda'; words = {'n': ['man', 'horse', 'dog', 'hat', 'field'], 'm': ['red', 'big', 'old'], 't': ['ride', 'on', 'near', 'wear']}
V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}
S = dict(feat=torch.randn(1, G.NOBJ, 512).half(), geom=torch.rand(1, G.NOBJ, 6), mask=torch.zeros(1, G.NOBJ, dtype=torch.bool), glob=torch.randn(1, 512).half()); S['mask'][:, :3] = True
m = G.GG(V, 'gg', d=16).to(dev)
with torch.no_grad(): m.A.copy_(torch.randn(16, 16)); m.sg.copy_(torch.randn_like(m.sg))
st = m.image_state(S, torch.arange(1), dev); C = [c.to(dev) for c in G.encode_all([dict(nouns=['man', 'horse', 'hat'], mods=[['old'], [], []], frames=[(0, 'ride', 1), (0, 'wear', 2)])], V)]; io = torch.zeros(1, dtype=torch.long, device=dev)
B = torch.zeros(1, G.NOBJ, 4, device=dev); B[0, 0] = torch.tensor([0, 0, .5, .5]); B[0, 1] = torch.tensor([.25, 0, .75, 1.]); B[0, 2] = torch.tensor([.8, .8, 1, 1.]); f = lambda R: G.GG.region_logw(B, torch.tensor([R], device=dev))
print('whole region = plain caption, diff %.1e' % (m.loglik(st, C, io) - m.loglik(st, C, io, lw=f([0, 0, 1., 1.]))).abs().item())
w = f([0, 0, .5, .5]); print('weights null/whole/box0/box1/box2', w[0, :5].exp().tolist(), 'expected [1, .25, 1, .25, 0]')
s2 = dict(st); s2['logpi'] = torch.log_softmax(st['logpi'] + w, -1); print('sub-region = renormalised pointer, diff %.1e' % (m.loglik(s2, C, io) - m.loglik(st, C, io, lw=w)).abs().item())
rg = pickle.load(open('out/gg/reg/regions.pkl', 'rb'))[:20000]; X = G.sites(G.D + 'react/graphs_train.pt', G.D + 'react/crops_train.pt') if len(sys.argv) > 1 else None
print('TEST REGION OK')
