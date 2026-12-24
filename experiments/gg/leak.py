"""Does direction reach the score through the NOUNS?  Naming reads [content | position], the role layer reads position: noun -> preferred position -> role is a words-only path.  Interventions on trained models, SVO swap (1,777), raw score:
  photo = as is | blank = every site gets the same content (mean feature), positions kept: whatever is left comes from words + layout | nopos = positions hidden from naming and salience only (mean position), content and roles as is.   leak.py <run>..."""
import sys, os, json, pickle, torch, torch.nn.functional as F
runs = sys.argv[1:]; sys.argv = ['board.py', 'none']; sys.path.insert(0, os.path.dirname(__file__)); import board as Bo, gg as G; dev = 'cuda'
st = pickle.load(open(G.ST, 'rb')); V = Bo.vocab(st); I, p, n, _, _ = Bo.items(st)['svo_swap_full']; I = torch.tensor(I); Cp, Cn = G.encode_all(p, V), G.encode_all(n, V); SS = {}; R = {}; win = Bo.win
for run in runs:
    m = Bo.load(run, V); g = bool(m.grid); SS.setdefault(g, G.load_sites('eval', 'win' if g else '')); S = SS[g]; r = {}; enc0, sal0 = m.enc.forward, m.sal.forward
    for mode in ('photo', 'blank', 'nopos'):
        def cut(x, mode=mode):
            c, q = x[..., :-6], x[..., -6:]
            if mode == 'blank': c = mu.expand_as(c)
            if mode == 'nopos': q = mq.expand_as(q)
            return torch.cat([c, q], -1)
        x_ = []; m.enc.forward = lambda x: (x_.append(x[:, 1:].reshape(-1, x.shape[-1])), enc0(x))[1]
        with torch.no_grad(): m.image_state(S, I[:128].unique(), dev); X = torch.cat(x_); mu, mq = X[:, :-6][X[:, :-6].abs().sum(1) > 0].mean(0), X[:, -6:][X[:, -3] > 0].mean(0)
        m.enc.forward = lambda x: enc0(cut(x)); m.sal.forward = lambda x: sal0(cut(x))
        d = Bo.ll(m, S, Cp, I, 128) - Bo.ll(m, S, Cn, I, 128); r[mode] = round(win(d).mean().item(), 3); r[mode + '_margin'] = round(d.abs().mean().item(), 2)
        if mode == 'photo': d0 = d
        else: r[mode + '_same_decision'] = round(((d > 0) == (d0 > 0)).float().mean().item(), 3)
        m.enc.forward, m.sal.forward = enc0, sal0
    R[run] = r; print(run, r, flush=True)
json.dump(R, open('out/gg/probe/leak.json', 'w'), indent=1); print('LEAK DONE')
