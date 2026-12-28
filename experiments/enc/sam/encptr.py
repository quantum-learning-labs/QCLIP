"""Pointer on SAM regions with a TRAINED photo encoder (reports/2026-12-28_encoder_pointer.md).  encptr.py <regs> <out> run <arm:seed>... | summary       arms F, P, T1e-5, T5e-5, T2e-4
The frozen lower part of CLIP B/16 (448 px, fp16) is computed once per photo and kept in memory; only the upper blocks run in training."""
import sys, os, time, random, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]; import ptr; from ptr import K, dev, L; from encoder import PhotoEncoder; from photos import Photos as Raw
K.FEATS = os.environ['ENC_FEATS']; K.BATCH = 128; OUT, EP = ptr.OUT, 20
def cache(blocks, rows):
    E = PhotoEncoder(torch.load('out/gg/grid/basis.pt'), blocks, False).to(dev).eval(); C = torch.empty(len(rows), 785, 768, dtype=torch.float16); ph = Raw('train', 8); p = 0; t0 = time.time()
    with torch.no_grad():
        for _, x in ph.stream(torch.tensor(rows).split(64)):
            with torch.autocast('cuda', dtype=torch.float16):
                x = x.to(dev); x = E.conv1(((x.float() / 255 - E.mean) / E.std).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1); x = E.ln_pre(torch.cat([E.cls.expand(len(x), 1, -1).to(x.dtype), x], 1) + E.pe).permute(1, 0, 2)
                for b in E.lo: x = b(x)
            C[p:p + x.shape[1]] = x.permute(1, 0, 2).half().cpu(); p += x.shape[1]
    print(f'cached {p} photos below the last {blocks} blocks, {time.time() - t0:.0f}s, finite {bool(torch.isfinite(C[::50]).all())}', flush=True); return C
class Photos(ptr.Photos):
    def __init__(s, D, blocks): super().__init__(D, 'sam'); r = sorted(set(D['old']['row'].tolist())) + D['held'] + D['train']; s.C = cache(blocks, r); s.pos = {x: i for i, x in enumerate(r)}
    def load(s, rows): raw, det = super().load(rows); return raw, det + [s.C[torch.tensor([s.pos[r] for r in rows.tolist()])]]
class Pointer(ptr.Pointer):
    def __init__(s, nouns, blocks, proj): super().__init__(nouns, 'sam'); E = PhotoEncoder(torch.load('out/gg/grid/basis.pt'), blocks, proj); s.hi, s.proj = E.hi, E.proj
    def clip(s, x):
        with torch.autocast('cuda', dtype=torch.float16):
            x = x.permute(1, 0, 2)
            for b in s.hi: x = b(x)
        return s.proj(x.permute(1, 0, 2)[:, 1:].float())
    def scores(s, raw, det, k, n): return super().scores(torch.stack([s.clip(det[3]), raw[:, :, 1]], 2), det[:3], k, n)
def train(arm, seed, ph, D):
    blocks, lr = (4, float(arm[1:])) if arm[0] == 'T' else (0, 0.); torch.manual_seed(seed); M = Pointer(D['nouns'], blocks, arm != 'F').to(dev); rng, t0 = random.Random(seed), time.time(); steps = len(D['train']) // K.BATCH; tot = EP * steps
    enc = [p for p in M.hi.parameters() if p.requires_grad]; pj = [p for p in M.proj.parameters() if p.requires_grad]; ids = {id(p) for p in [*M.hi.parameters(), *M.proj.parameters()]}; head = [p for p in M.parameters() if id(p) not in ids]
    G = [dict(params=head, lr=2e-3, weight_decay=1e-3)] + ([dict(params=enc, lr=lr, weight_decay=.05)] if enc else []) + ([dict(params=pj, lr=max(lr, 1e-4), weight_decay=0.)] if pj else []); opt = torch.optim.AdamW(G); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-3] + [g['lr'] for g in G[1:]], total_steps=tot); sc = torch.amp.GradScaler('cuda', init_scale=1024.); best = (-1, 0, None, 0)
    for e in range(EP):
        o = D['train'][:]; rng.shuffle(o); M.train(); s_ = 0.
        for b in K.batches(ph, D, o[:K.BATCH * steps]):
            l = K.batch_loss(M, b); opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt)
            if enc or pj: torch.nn.utils.clip_grad_norm_(enc + pj, 1.)
            sc.step(opt); sc.update(); sch.step(); s_ += l.item()
        h, c = ptr.held(M, ph, D)
        if h > best[0]: best = (h, e, {k: v.cpu().clone() for k, v in M.state_dict().items()}, c)
        if e in (0, 4, 9, 14, 19): print(f'{arm}:{seed} epoch {e} loss {s_ / steps:.3f} held-out right {h:.3f} of {c:.3f} {time.time() - t0:.0f}s, scale {sc.get_scale():.0f}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    M.load_state_dict(best[2]); return M.eval(), best
def run(jobs):
    D = ptr.data(); have = {}
    for j in jobs:
        a, s = j.split(':'); f = f'{OUT}/{a}_s{s}.pt'; bl = 4 if a[0] == 'T' else 0
        if os.path.exists(f): print('have', f); continue
        if bl not in have:
            have = {bl: Photos(D, bl)}
            if bl == 0: M = Pointer(D['nouns'], 0, False).to(dev); raw, det = K.to_gpu(*have[0].load(D['old']['row'][:16])); q = M.clip(det[3]); print(f'frozen states against the stored ones: relative difference {((q - raw[:, :, 0]).norm() / raw[:, :, 0].norm()).item():.4f}', flush=True)
        M, (h, e, w, c) = train(a, int(s), have[bl], D); R = K.evaluate(K.model_score(M, have[bl]), D['old']); print(f'{a}:{s} best epoch {e}, held-out {h:.3f} of {c:.3f} | test {K.rates({k: R[k] for k in ("mass", "best")})}', flush=True); K.save(dict(res=R, held=h, held_exists=c, epoch=e, model=w), f)
def best_lr():
    c = {a: torch.load(f'{OUT}/{a}_s0.pt', weights_only=False, map_location='cpu')['held'] for a in ('T1e-5', 'T5e-5', 'T2e-4')}; print('held-out by learning rate', c); return max(c, key=c.get)
def summary():
    D = ptr.data(); it = D['old']; u, inv = torch.unique(it['row'], return_inverse=True); cnt = torch.bincount(inv).float(); J = torch.randint(len(u), (10000, len(u)), generator=torch.Generator().manual_seed(0)); T = best_lr(); X = {a: [torch.load(f'{d}/{a}_s{s}.pt', weights_only=False, map_location='cpu') for s in range(3)] for a, d in (('F', OUT), ('P', OUT), (T, OUT), ('sam', os.path.dirname(OUT) + '/ptr'), ('det', os.path.dirname(OUT) + '/ptr'))}
    def ci(d): s = torch.zeros(len(u)).index_add_(0, inv, d); t = s[J].sum(1) / cnt[J].sum(1); return '%+.3f [%+.3f, %+.3f]' % (d.mean(), *t.quantile(torch.tensor([.025, .975]))), d.mean().item(), t.quantile(.025).item()
    m = lambda a, f: torch.stack([x['res']['best'][f].float() for x in X[a]]).mean(0); ex, exs = X['det'][0]['res']['exists'], X['sam'][0]['res']['exists']
    for a in X: hit = torch.stack([(x['res']['best']['iou'] >= .5).float() for x in X[a]]).mean(0); print(f"{a:6s} one {m(a, 'one').mean():.3f} both {m(a, 'both').mean():.3f} (seeds {' '.join('%.3f' % x['res']['best']['both'].mean() for x in X[a])}) | right when a region exists {hit[exs].mean():.3f}, with a detector box {hit[ex].mean():.3f}, SAM only {hit[~ex & exs].mean():.3f} | held-out {sum(x['held'] for x in X[a]) / 3:.3f} epochs {[x['epoch'] for x in X[a]]}")
    for a, b in ((T, 'F'), (T, 'P'), ('P', 'F'), ('F', 'sam')):
        for f in ('both', 'one'): c, d, lo = ci(m(a, f) - m(b, f)); print(f'  {a} - {b}, {f}: {c}' + (f' <- MARK, needs +.050 and lower limit > 0: {"PASS" if d >= .05 and lo > 0 else "FAIL"}' if (b, f) == ('F', 'both') and a == T else ''))
    print('ENC SUMMARY DONE')
if __name__ == '__main__':
    if ptr.cmd == 'summary': summary()
    else:
        run(ptr.args)
        if ptr.args[0] == 'T1e-5:0': t = best_lr(); run([f'{t}:1', f'{t}:2'])
        print('ENC RUN DONE')
