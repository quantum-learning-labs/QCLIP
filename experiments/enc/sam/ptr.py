"""Pointer trained on SAM regions (reports/2026-12-27_sam_pointer.md): mask.py's Pointer, data and scoring; only the list of regions differs.  Runs in the gg worktree (reads only), writes to <out>.
  ptr.py <regs dir> <out> run <arm:seed>... | smoke | summary          arms det win sam samm"""
import sys, os, glob, time, random, collections, torch, torch.nn.functional as F
GG = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; sys.path.insert(0, GG + 'experiments/gg'); os.chdir(GG); import mask as K
REGS, OUT, cmd, args = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]; os.makedirs(OUT, exist_ok=True); dev, L, NS, KS = os.environ.get('DEV', 'cuda'), K.L, 38, 12; K.dev = dev
def data():
    D = torch.load(K.OUT + 'items.pt', weights_only=False); D['train'], D['held'] = D['train'][:9500], D['held'][:500]; return D
class Photos(K.Photos):
    """detector boxes, then SAM's first 38 regions: boxes in patch units, valid, share of every patch inside the region"""
    def __init__(s, D, arm):
        super().__init__(D['det']); s.arm = arm; s.reg = {}
        if arm in ('sam', 'samm'): [s.reg.update(torch.load(f, weights_only=False)) for f in sorted(glob.glob(REGS + '/part_*.pt'))]
    def load(s, rows):
        raw, (b, v, _) = super().load(rows); occ = torch.zeros(1)
        if s.reg:
            B, V, O = torch.zeros(len(rows), NS, 4), torch.zeros(len(rows), NS, dtype=torch.bool), torch.zeros(len(rows), NS, L, L, dtype=torch.uint8)
            for i, r in enumerate(rows.tolist()):
                z = s.reg[r]
                if z is not None: n = min(NS, len(z['box'])); B[i, :n], V[i, :n], O[i, :n] = z['box'][:n] * L, True, z['occ'][:n]
            b, v, occ = torch.cat([b, B], 1), torch.cat([v, V], 1), O if s.arm == 'samm' else occ
        return raw, [b, v, occ]
class Pointer(K.Pointer):
    def __init__(s, nouns, arm): super().__init__(nouns, True); s.arm = arm
    def scores(s, raw, det, k, n):
        b, valid, occ = det
        if s.arm == 'win': b = torch.cat([b, s.win.expand(len(raw), -1, -1)], 1); valid = torch.cat([valid, valid.new_ones(len(raw), len(s.win))], 1)
        rows, cols = K.profile(b[..., 1], b[..., 3], L), K.profile(b[..., 0], b[..., 2], L); w = (rows[..., None] * cols[..., None, :]).flatten(2) + 1e-6
        if s.arm == 'samm': w = torch.cat([w[:, :KS], occ.flatten(2).float() / 255 + 1e-3 * w[:, KS:]], 1)
        f = torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), raw); x = torch.cat([F.normalize(f, dim=-1).flatten(2), s.geom(b / L)], -1)
        return (s.h(x)[k] @ s.E(n)[:, :, None] + s.g(x)[k]).squeeze(-1).masked_fill(~valid[k], K.NEG), None, b[k]
@torch.no_grad()
def held(M, photos, D):
    """held-out phrases: share with the right region on top, share with a right region at all"""
    M.eval(); B0, K.BATCH = K.BATCH, 100; h, c = [], []
    for raw, det, k, n, box in K.batches(photos, D, D['held']):
        S, _, b = M.scores(*K.to_gpu(raw, det), k.to(dev), n.to(dev)); y = K.close(box.to(dev), None, b) & (S > K.NEG / 2); h.append(y.gather(1, S.argmax(1)[:, None])[:, 0].float()); c.append(y.any(1).float())
    K.BATCH = B0; return torch.cat(h).mean().item(), torch.cat(c).mean().item()
def train(arm, seed, photos, D, epochs=30, limit=None):
    torch.manual_seed(seed); M, rng, t0 = Pointer(D['nouns'], arm).to(dev), random.Random(seed), time.time(); steps = len(D['train']) // K.BATCH; opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * steps); best = (-1, 0, None, 0)
    for e in range(epochs):
        o = D['train'][:]; rng.shuffle(o); M.train(); tot = 0.
        for b in K.batches(photos, D, o[:K.BATCH * (limit or steps)]): l = K.batch_loss(M, b); opt.zero_grad(); l.backward(); opt.step(); sch.step(); tot += l.item()
        h, c = held(M, photos, D)
        if h > best[0]: best = (h, e, {k: v.clone() for k, v in M.state_dict().items()}, c)
        if limit or e % 5 == 4: print(f'{arm}:{seed} epoch {e} loss {tot / (limit or steps):.3f} held-out right {h:.3f} of {c:.3f}  {time.time() - t0:.0f}s', flush=True)
        if limit: break
    M.load_state_dict(best[2]); return M.eval(), best
def run(jobs, limit=None):
    D = data(); ph = {}
    for a, s in (j.split(':') for j in jobs):
        f = f'{OUT}/{a}_s{s}.pt'
        if os.path.exists(f) and not limit: print('have', f); continue
        if a not in ph: ph = {a: Photos(D, a)}
        M, (h, e, w, c) = train(a, int(s), ph[a], D, limit=limit); R = K.evaluate(K.model_score(M, ph[a]), D['old']); b = ph[a].load(D['old']['row'])[1]; bx = b[0] / L; va = b[1]
        if a == 'win': W = M.win.cpu() / L; bx = torch.cat([bx, W.expand(len(bx), -1, -1)], 1); va = torch.cat([va, va.new_ones(len(va), len(W))], 1)
        q = K.iou(D['old']['box'][:, :, None], bx[:, None]) * va[:, None]; R['exists'] = q.max(-1).values >= .5
        print(f'{a}:{s} best epoch {e}, held-out {h:.3f} of {c:.3f} | test {K.rates({k: R[k] for k in ("mass", "best")})} region exists {R["exists"].float().mean():.3f}', flush=True)
        if not limit: K.save(dict(res=R, held=h, held_exists=c, epoch=e, model=w), f)
def summary():
    D = data(); it = D['old']; rows = it['row']; u, inv = torch.unique(rows, return_inverse=True); cnt = torch.bincount(inv).float(); g = torch.Generator().manual_seed(0); J = torch.randint(len(u), (10000, len(u)), generator=g)
    def ci(d): s = torch.zeros(len(u)).index_add_(0, inv, d); t = s[J].sum(1) / cnt[J].sum(1); return d.mean().item(), *t.quantile(torch.tensor([.025, .975])).tolist()
    A = {}
    for a in ('GD', 'G2', 'R0', 'R2d'): A[a] = [torch.load(f'{K.OUT}{a}_s{s}.pt', weights_only=False)['old'] for s in range(3)]
    X = {a: [torch.load(f'{OUT}/{a}_s{s}.pt', weights_only=False) for s in range(3)] for a in ('det', 'win', 'sam', 'samm')}
    for a in X: A[a] = [x['res'] for x in X[a]]
    m = lambda a, rule, f: torch.stack([r[rule][f].float() for r in A[a]]).mean(0); size = K.area(it['box'])
    print('arm   | highest score: one, both | most mass around: one, both | seeds, both | region exists, right when it exists | one right by object size <1% 1-5% 5-20% >20% | held-out right / exists')
    for a in A:
        ex = A[a][0].get('exists'); hit = torch.stack([(r['best']['iou'] >= .5).float() for r in A[a]]).mean(0); extra = f"{ex.float().mean():.3f} {hit[ex].mean():.3f}" if ex is not None else '-'; hh = ' / '.join(f'{sum(x[k] for x in X[a]) / 3:.3f}' for k in ('held', 'held_exists')) if a in X else '-'
        print(f"{a:5s} | {m(a, 'best', 'one').mean():.3f} {m(a, 'best', 'both').mean():.3f} | {m(a, 'mass', 'one').mean():.3f} {m(a, 'mass', 'both').mean():.3f} | {' '.join(f'''{r['best']['both'].mean():.3f}''' for r in A[a])} | {extra} | {' '.join(f'{hit[(size >= x) & (size < y)].mean():.3f}' for x, y in ((0, .01), (.01, .05), (.05, .2), (.2, 1.01)))} | {hh}")
    ch = max(('sam', 'samm'), key=lambda a: sum(x['held'] for x in X[a])); print('\nCHOSEN on held-out training photos:', ch)
    for rule in ('best', 'mass'):
        for ref in ('GD', 'det', 'win', 'R0', 'R2d'):
            for f in ('both', 'one'): d = ci(m(ch, rule, f) - m(ref, rule, f)); print(f'  [{rule}] {ch} - {ref}, {f}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]' + ((' <- PRIMARY, needs +.100 and lower limit > 0: ' + ('PASS' if d[0] >= .1 and d[1] > 0 else 'FAIL')) if (rule, ref, f) == ('best', 'GD', 'both') else ''))
    print('SUMMARY DONE')
if __name__ == '__main__':
    if cmd == 'run': run(args); print('PTR DONE')
    elif cmd == 'smoke':
        keep = data
        def data():
            D = keep(); have = set().union(*(torch.load(f, weights_only=False).keys() for f in glob.glob(REGS + '/part_*.pt'))); D['train'], D['held'] = [r for r in D['train'] if r in have], [r for r in D['held'] if r in have]; print('smoke photos', len(D['train']), len(D['held'])); return D
        run([f'{a}:0' for a in ('det', 'win', 'sam', 'samm')], limit=2)
    else: summary()
