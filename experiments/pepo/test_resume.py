"""Resume test for pepo.py run() (wf4).  Tiny synthetic data (g = 3 cells, 60 photos, BS 8, 24 steps, eval every 2, checkpoint every 5), CPU.
For each GATHER in (index, select):
  A  uninterrupted run of all jobs in one process
  B  the same jobs, stopped inside every job by real SIGTERM / SIGUSR1 (T2 at 7, T2X at 13, T2G at 9, T1g at 10, JC at 10), then MAX_SEC, then resumed to the end
  C  the same jobs, killed by a real SIGKILL (no handler, no save) 3 steps after a periodic checkpoint, then resumed (the 3 steps are redone)
and compares B and C with A: per-step losses (steps.tsv), evaluation records (log.jsonl minus 'sec'), best and last model tensors, best step.
Expected: exact (0.0) with GATHER=index; within 1e-5 with GATHER=select.
Run: DEV=cpu COMB_SRC=<dir with joint.py> python test_resume.py <workdir>      (exit 1 on any failure)"""
import os, sys, json, time, random, signal, subprocess, torch

HERE = os.path.dirname(os.path.abspath(__file__)); PEPO = os.path.join(HERE, 'pepo.py'); sys.path.insert(0, HERE)
W = os.path.abspath(sys.argv[1]); os.makedirs(W, exist_ok=False)                                  # new dir only: never reuse
COMB_SRC = os.environ.get('COMB_SRC', '/SAN/intelsys/discoviz/tlimback_qclip/comb')
import pepo as P

# ---- tiny data with the comb.pt / cells.pt / edges.pt layout
N, ntr, g, nn_, nt = 60, 50, 3, 50, 40; G = torch.Generator().manual_seed(0)
tc = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1); tc[:, 3:] = torch.where(torch.rand(300, 3, generator=G) < .5, -1, tc[:, 3:])
tv = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
fc = [random.Random(i).sample(range(300), 4) for i in range(N)]; fv = [random.Random(1000 + i).sample(range(300), 3) for i in range(N)]
V = torch.ones(N, 36, dtype=torch.bool); X = torch.randn(N, g * g, 256, generator=G); X = torch.cat([torch.nn.functional.normalize(X[..., :128], dim=-1), torch.nn.functional.normalize(X[..., 128:], dim=-1)], -1).half()
NE = len(P.edges(g)[1]); y = torch.rand(N, NE, generator=G).half(); w = (torch.rand(N, NE, generator=G) > .2).half()
comb, cells, grpf = f'{W}/comb_t.pt', f'{W}/cells_t.pt', f'{W}/edges_t.pt'
torch.save(dict(V=V, ntr=ntr, fc=fc, tc=tc, fv=fv, tv=tv, nn=nn_, nt=nt), comb); torch.save(dict(X=X), cells); torch.save(dict(y=y, w=w), grpf)

JOBS = ['T2:0', 'T2X:1', 'T2G:0', 'T1g:0'] + (['JC:0'] if os.path.exists(os.path.join(COMB_SRC, 'joint.py')) else [])
STEPS, CK = 24, 5
def env(gather, **kw):
    e = dict(os.environ, DEV='cpu', STEPS=str(STEPS), BS='8', CKPT_EVERY=str(CK), GRP=grpf, GATHER=gather, COMB_SRC=COMB_SRC, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'))
    for k in ('MAX_SEC', 'PEPO_TEST_SIGNAL_AFTER'): e.pop(k, None)
    e.update({k: str(v) for k, v in kw.items()}); return e
def run(out, gather, **kw):
    t0 = time.time(); r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, out] + JOBS, env=env(gather, **kw), capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if l.startswith(('RUN', '[resume]', 'have'))]
    print(f'    rc {r.returncode} {time.time() - t0:.0f}s {kw}: ' + ' | '.join(tail[-4:]), flush=True)
    if r.returncode != 0 or r.stderr.strip() and 'Traceback' in r.stderr: print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    return r

def compare(a, b, tol):
    """max abs differences between run dirs a and b over every job"""
    worst, rep = 0., []
    for j in JOBS:
        arm, sd = j.split(':'); s = f'{arm}_s{sd}'
        sa, sb = P.read_steps(f'{a}/{s}.steps.tsv'), P.read_steps(f'{b}/{s}.steps.tsv')
        assert [x[0] for x in sa] == list(range(1, STEPS + 1)) == [x[0] for x in sb], f'{s}: steps missing'
        ds = max(abs(x - y) for ra, rb in zip(sa, sb) for x, y in zip(ra[1:], rb[1:]))
        la, lb = P.read_log(f'{a}/{s}.log.jsonl'), P.read_log(f'{b}/{s}.log.jsonl'); assert [r['step'] for r in la] == [r['step'] for r in lb], f'{s}: eval steps differ'
        def flat(r, pre=''):
            out = {}
            for k, v in r.items():
                if k == 'sec': continue
                if isinstance(v, dict): out.update(flat(v, f'{pre}{k}.'))
                elif isinstance(v, list): out.update({f'{pre}{k}[{i}]': x for i, x in enumerate(v)})
                else: out[pre + k] = v
            return out
        dl = 0.
        for ra, rb in zip(la, lb):
            fa, fb = flat(ra), flat(rb); assert fa.keys() == fb.keys(), f'{s}: log keys differ'
            dl = max([dl] + [abs(fa[k] - fb[k]) for k in fa if fa[k] == fa[k] or fb[k] == fb[k]])   # NaN == NaN accepted
        dm = 0.
        for suf in ('', '_last'):
            ma, mb = torch.load(f'{a}/{s}{suf}.pt', weights_only=False), torch.load(f'{b}/{s}{suf}.pt', weights_only=False)
            assert ma['epoch'] == mb['epoch'], f'{s}{suf}: best step {ma["epoch"]} vs {mb["epoch"]}'
            dm = max([dm] + [(ma['model'][k].double() - mb['model'][k].double()).abs().max().item() for k in ma['model']])
        rep.append(f'{s} steps {ds:.1e} log {dl:.1e} model {dm:.1e}'); worst = max(worst, ds, dl, dm)
    ok = worst <= tol; print(f'  {"PASS" if ok else "FAIL"} max diff {worst:.2e} (tol {tol:g}): ' + '; '.join(rep), flush=True); return ok

def until_done(out, gather, first):
    """apply the interruption plan `first` (list of env dicts), then plain resumes until RUN DONE; return the number of processes"""
    n = 0
    for kw in first + [{}] * 8:
        r = run(out, gather, **kw); n += 1
        assert r.returncode == 0, f'process failed rc {r.returncode}'
        if 'RUN DONE' in r.stdout: return n
    raise AssertionError('never finished')

ok = True
for gather, tol in (('index', 0.), ('select', 1e-5)):
    print(f'== GATHER={gather}', flush=True)
    A, B, C = f'{W}/A_{gather}', f'{W}/B_{gather}', f'{W}/C_{gather}'
    r = run(A, gather); assert 'RUN DONE' in r.stdout and r.returncode == 0
    # B: real signals through the handler; SIGUSR1 lands inside the second job; then a wall-clock stop
    n = until_done(B, gather, [dict(PEPO_TEST_SIGNAL_AFTER=x) for x in ('7:TERM', '30:USR1', '20:TERM', '25:TERM', '24:USR1')] + [dict(MAX_SEC=8)])
    stops = {j: sum(1 for l in open('{}/{}_s{}.log.jsonl'.format(B, *j.split(':'))) if '"resume"' in l) for j in JOBS}
    print(f'  B: {n} processes, resumes per job {stops}', flush=True); assert all(stops.values()), 'every job should have been interrupted once'; ok &= compare(A, B, tol)
    # C: SIGKILL a few steps after a periodic checkpoint of the first job (work since the checkpoint is redone)
    r = run(C, gather, PEPO_TEST_SIGNAL_AFTER=f'{CK + 3}:KILL'); assert r.returncode == -signal.SIGKILL, r.returncode   # real SIGKILL: no handler, no save
    st = f'{C}/T2_s0.steps.tsv'; nl = len(open(st).read().splitlines()); kstep = torch.load(f'{C}/T2_s0.ckpt.pt', weights_only=False)['step']
    print(f'  C: SIGKILL at {nl} step lines, checkpoint at step {kstep}', flush=True); assert nl > kstep, 'replay path not exercised'
    n = until_done(C, gather, []); print(f'  C: {n} more processes', flush=True); ok &= compare(A, C, tol)
    # atomicity: no .tmp files left, checkpoint loadable and complete
    left = [f for f in os.listdir(B) + os.listdir(C) if f.endswith('.tmp')]; assert not left, left
    ckB = torch.load(f'{B}/T2_s0.ckpt.pt', weights_only=False); assert ckB['step'] == STEPS and {'model', 'opt', 'sch', 'rng', 'rng2', 'rng_state', 'best', 'hist'} <= ckB.keys()
    print(f'  checkpoint keys {sorted(ckB)}; rng_state {sorted(ckB["rng_state"])}', flush=True)

# a finished run is skipped without loading data; a mismatched checkpoint is refused
r = run(A := f'{W}/A_index', 'index'); ok &= 'RUN DONE (nothing to do)' in r.stdout
D = f'{W}/D'; r = run(D, 'index', PEPO_TEST_SIGNAL_AFTER='3:TERM'); r2 = subprocess.run([sys.executable, PEPO, 'run', comb, cells, D, 'T2:0'], env=env('index', STEPS=48), capture_output=True, text=True)
refused = r2.returncode != 0 and 'checkpoint' in r2.stderr and 'is for' in r2.stderr; print(f'  {"PASS" if refused else "FAIL"} checkpoint with other STEPS refused', flush=True); ok &= refused
print('RESUME TEST', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)
