"""(+ SAM distractors, cells Us and Ux: reports/2026-12-29_distractors.md) One Joint model on captions and VG facts (reports/2026-12-29_combined.md).  comb.py run <comb.pt> <out> <V|Vm|U|Um> <arm:seed>... | guard <comb.pt> <dir>...   Needs only joint.py and weak.py beside it."""
import os, sys, ast, time, random, types, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); K = types.SimpleNamespace(NEG=-1e4); dev = os.environ.get('DEV', 'cuda'); cmd, A = sys.argv[1], sys.argv[2:]
def take(f, name): s = open(f'{HERE}/{f}').read(); n = [x for x in ast.parse(s).body if getattr(x, 'name', '') == name]; exec(ast.get_source_segment(s, n[0]), globals())
take('joint.py', 'Joint'); take('weak.py', 'score'); d = torch.load(A[0]); n, tc, tv = d['ntr'], d['tc'].to(dev), d['tv'].to(dev); X, B, V = d['X'].to(dev), d['B'].to(dev), d['V'].to(dev); N = len(X)
SL = dict(cap=slice(0, 12), lab=slice(12, 36), mix=slice(0, 36))
if os.environ.get('SAMF'):
    e = torch.load(os.environ['SAMF']); XS, BS_, VS = e['X'].to(dev), e['B'].to(dev), e['V'].to(dev); SP = {int(p): j for j, p in enumerate(e['pos'].tolist())}
class Task:
    def __init__(s, f, tr, sl, sam=0): s.f, s.tr, s.sl, s.sam, s.sets = f, tr, SL[sl], sam, [set(q) for q in f]; ok = (V[:, s.sl].sum(1) >= 2).tolist(); ok = [o and (not sam or i in SP) for i, o in enumerate(ok)]; s.tri, s.hel = [i for i in range(n) if f[i] and ok[i]], [i for i in range(n, N) if f[i] and ok[i]]
    def loss(s, M, ix, rng):
        t = [rng.choice(s.f[i]) for i in ix]; i = torch.tensor(ix, device=dev); q = s.tr[torch.tensor(t, device=dev)][:, None]; x, b, v = X[i, s.sl], B[i, s.sl], V[i, s.sl]
        if s.sam: j = torch.tensor([SP[a] for a in ix], device=dev); k = (torch.rand(VS[j].shape, device=dev) * VS[j]).topk(s.sam, 1).indices if M.training else torch.arange(s.sam, device=dev).expand(len(ix), -1); g = lambda t: t[j].gather(1, k.view(*k.shape, *[1] * (t.dim() - 2)).expand(-1, -1, *t.shape[2:])); x, b, v = torch.cat([x, g(XS)], 1), torch.cat([b, g(BS_)], 1), torch.cat([v, g(VS)], 1)
        S = score(M, x.float(), b, v, q[..., :2], q[..., 2:], False)
        same = torch.tensor([[a in s.sets[j] for j in ix] for a in t], device=dev); eye = torch.eye(len(ix), dtype=torch.bool, device=dev); S = S.masked_fill(same & ~eye, -1e4); y = torch.arange(len(ix), device=dev); return (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
def run(O, cell, jobs, STEPS=int(os.environ.get('STEPS', 9000)), BS=256):
    os.makedirs(O, exist_ok=True); T = ([Task(d['fc'], tc, 'cap')] if cell[0] == 'U' else []) + [Task(d['fv'], tv, 'mix' if cell[-1] in 'msx' else 'lab')] + ([Task(d['fv'], tv, dict(s='mix', x='cap')[cell[-1]], 40)] if cell[-1] in 'sx' else []); print(cell, 'photos', [len(t.tri) for t in T], 'held', [len(t.hel) for t in T], flush=True); EV = STEPS // 12
    for a, sd in (j.split(':') for j in jobs):
        fn = f'{O}/{a}_s{sd}.pt'
        if os.path.exists(fn): print('have', fn); continue
        torch.manual_seed(int(sd)); rng = random.Random(int(sd)); M = Joint(d['nn'], d['nt'], a).to(dev); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS); best, hist, tot, t0 = (1e9,), [], 0., time.time()
        for k in range(STEPS):
            M.train(); opt.zero_grad()
            for t in T if len(T) < 3 else (T[0], T[1 + k % 2]): l = t.loss(M, rng.sample(t.tri, BS), rng); l.backward(); tot += l.item() / 2
            nn.utils.clip_grad_norm_(M.parameters(), 5.); opt.step(); sch.step()
            if k % EV == EV - 1:
                M.eval(); r2 = random.Random(0)
                with torch.no_grad(): h = [sum(t.loss(M, ix, r2).item() for ix in (t.hel[:BS], t.hel[-BS:]) for _ in range(4)) / 8 for t in T]
                hist.append([round(x, 3) for x in h])
                if sum(h) < best[0]: best = (sum(h), k + 1, {q: x.clone() for q, x in M.state_dict().items()})
                if k == EV - 1: print(f'{a}:{sd} {EV} steps {time.time() - t0:.0f}s loss {tot / EV:.3f} held {h}', flush=True)
                last, tot = tot / EV, 0.
        print(f'{cell} {a}:{sd} train {last:.3f} held {hist[::3]} last {hist[-1]} best step {best[1]} {time.time() - t0:.0f}s', flush=True); torch.save(dict(held=best[0], epoch=best[1], model=best[2]), fn + '.tmp'); os.replace(fn + '.tmp', fn)
    print('RUN DONE', cell)
@torch.no_grad()
def guard(dirs):
    """every caption fact of the held-out photos: is one of its photos ranked first among them?  detector boxes"""
    t = Task(d['fc'], tc, 'cap'); H = t.hel; i = torch.tensor(H, device=dev); q = [(j, f) for j, h in enumerate(H) for f in t.f[h]]; ph = torch.tensor([j for j, _ in q]); own = torch.tensor([[f in t.sets[h] for h in H] for _, f in q]); w = torch.randint(len(H), (4000, len(H)), generator=torch.Generator().manual_seed(0)); R = {}
    for D in dirs:
        r = []
        for sd in range(3):
            M = Joint(d['nn'], d['nt'], 'J').to(dev); M.load_state_dict(torch.load(f'{D}/J_s{sd}.pt', map_location=dev)['model']); M.eval(); S = []
            for k in range(0, len(q), 128): z = tc[torch.tensor([f for _, f in q[k:k + 128]], device=dev)][:, None]; S.append(score(M, X[i, :12].float(), B[i, :12], V[i, :12], z[..., :2], z[..., 2:], False).cpu())
            r.append(own.gather(1, torch.cat(S).argmax(1)[:, None])[:, 0].float())
        r = torch.stack(r).mean(0); R[D] = torch.zeros(len(H)).index_add_(0, ph, r) / torch.zeros(len(H)).index_add_(0, ph, torch.ones(len(ph))); e = (R[D] - R[dirs[0]]); z = e[w].mean(1).quantile(torch.tensor([.025, .975])); print(f'GUARD {os.path.basename(D)}: photo found first {R[D].mean():.3f} | minus {os.path.basename(dirs[0])} {e.mean():+.3f} [{z[0]:+.3f}, {z[1]:+.3f}]', flush=True)
run(A[1], A[2], A[3:]) if cmd == 'run' else guard(A[1:])
