"""two registers: with blank content a role swap changes nothing, exactly, for captions with one relation (with several, the other relations already say where a noun tends to be, so a swap can matter: composition, not noun identity); with real content it does; true for crops, detector regions and windows.  The old model (names read positions) fails the same check."""
import collections, sys, os, torch
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
torch.manual_seed(0); dev = 'cuda'; words = {'n': ['man', 'horse', 'hat', 'dog'], 'm': ['red', 'big'], 't': ['ride', 'on', 'wear']}; V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}; I = 4
geom = torch.rand(I, G.NOBJ, 6) * .4 + .3; mask = torch.rand(I, G.NOBJ) > .3; s1 = [dict(nouns=['man', 'horse', 'hat'], mods=[['big'], [], ['red']], frames=[(0, 'ride on', 1)])] * I; s2 = [dict(nouns=['man', 'horse', 'hat'], mods=[['big'], [], ['red']], frames=[(1, 'ride on', 0)])] * I
A, B = ([c.to(dev) for c in G.encode_all(x, V)] for x in (s1, s2)); io = torch.arange(I, device=dev)
for grid in ('', 'det', 'win'):
    fd = 128 if grid else 512; S = dict(feat=torch.randn(I, G.NOBJ, fd), geom=geom, mask=mask, glob=torch.randn(I, fd), grid=torch.randn(I, 14, 14, 128))
    for names in ('content', 'pos'):
        torch.manual_seed(1); m = G.GG(V, 'gg', d=16, geo=True, grid=grid, names=names, topk=400).to(dev).eval()
        with torch.no_grad():
            m.A.copy_(torch.randn(32, 32) * 3); m.sg.copy_(torch.randn_like(m.sg) * 3)
            if hasattr(m, 'cell'): m.cell.zero_()
            m.kind[1].mul_(20); m.null_logit.add_(1.); f = lambda S: (m.loglik(m.image_state(S, torch.arange(I), dev), A, io) - m.loglik(m.image_state(S, torch.arange(I), dev), B, io)).abs().max().item()
            real = f(S); one = torch.randn(1, 128); bl = dict(S, feat=torch.ones(I, G.NOBJ, 1) * torch.ones(fd), glob=-torch.ones(I, fd), grid=one.expand(I, 14, 14, 128)); blank = f(bl)
        print(f'sites {grid or "crops":6s} names read {names:8s} |swap margin| real content {real:.3f}   blank {blank:.1e}'); assert real > 1e-2 and ((blank < 1e-3) if names == 'content' else (blank > 1e-2)), 'FAILED'
print('TEST NAMES OK')
