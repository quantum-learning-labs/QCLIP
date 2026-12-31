"""wf5 tests for pepo.py: F1 keep mask (dev rows leave every loss) and the T2PS arm.  Tiny synthetic data, CPU.
Run: DEV=cpu COMB_SRC=<dir with joint.py> python test_wf5.py <new workdir>   (exit 1 on failure)"""
import os, sys, random, subprocess, torch
HERE = os.path.dirname(os.path.abspath(__file__)); PEPO = os.path.join(HERE, 'pepo.py'); sys.path.insert(0, HERE)
W = os.path.abspath(sys.argv[1]); os.makedirs(W, exist_ok=False)
import pepo as P
ok = True
def check(name, cond, extra=''):
    global ok; ok &= bool(cond); print(f'{"PASS" if cond else "FAIL"} {name} {extra}', flush=True)

# parse_arm
check('parse T2PS', P.parse_arm('T2PS')['neg'] == 'PS' and not P.parse_arm('T2PS')['perm'])
check('parse T2S still perm', P.parse_arm('T2S')['perm'] and P.parse_arm('T2S')['neg'] == '')
check('parse T2N', P.parse_arm('T2N')['neg'] == 'N')
for bad in ('T2N1', 'T2Q', 'T1N2', 'T2N2G'):   # wf6: T2N2 / T2NR are now arms (test_wf6.py)
    try: P.parse_arm(bad); check(f'refuse {bad}', False)
    except AssertionError: check(f'refuse {bad}', True)

# tiny data (same layout as test_resume.py)
N, ntr, g, nn_, nt = 60, 50, 3, 50, 40; G = torch.Generator().manual_seed(0)
tc = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
tv = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
fc = [random.Random(i).sample(range(300), 4) for i in range(N)]; fv = [random.Random(1000 + i).sample(range(300), 3) for i in range(N)]
V = torch.ones(N, 36, dtype=torch.bool); X = torch.randn(N, g * g, 256, generator=G)
X = torch.cat([torch.nn.functional.normalize(X[..., :128], dim=-1), torch.nn.functional.normalize(X[..., 128:], dim=-1)], -1).half()
NE = len(P.edges(g)[1]); devm = torch.zeros(N, dtype=torch.bool); devm[[0, 3, 7, 11, 19, 52, 55]] = True
y = torch.rand(N, NE, generator=G).half(); w = (torch.rand(N, NE, generator=G) > .2).half(); w[devm] = 0
comb, cells, grpf, keepf = f'{W}/comb_t.pt', f'{W}/cells_t.pt', f'{W}/edges_t.pt', f'{W}/keep_t.pt'
torch.save(dict(V=V, ntr=ntr, fc=fc, tc=tc, fv=fv, tv=tv, nn=nn_, nt=nt), comb); torch.save(dict(X=X), cells); torch.save(dict(y=y, w=w), grpf)
torch.save(dict(dev=devm, keep=~devm), keepf)

# Task filtering
cidx = torch.arange(N); T = P.Task(fc, tc, 'cap', V, cidx, ntr, devm)
check('Task drops dev rows', not any(devm[i] for i in T.tri + T.hel) and T.n_drop == (5, 2), str(T.n_drop))
M = P.build('T2PS', nn_, nt, g).to(P.dev)
try: T.loss(M, [0, 1, 2], random.Random(0), X, random.Random(1)); check('loss asserts on a dev row', False)
except AssertionError as e: check('loss asserts on a dev row', 'F1' in str(e))
# PS negative: different predicate, same nouns; the main rng stream is untouched (T2PS and T2 draw the same facts)
torch.manual_seed(0); l = T.loss(M, T.tri[:8], random.Random(0), X, random.Random(1)); check('T2PS loss finite', torch.isfinite(l).item(), f'{l.item():.4f}')
r1, r2 = random.Random(0), random.Random(0); M2 = P.build('T2', nn_, nt, g).to(P.dev)
T.loss(M, T.tri[:8], r1, X, random.Random(1)); T.loss(M2, T.tri[:8], r2, X, random.Random(5)); check('main rng stream same for T2 / T2PS', r1.getstate() == r2.getstate())

# end to end: run() with KEEP refuses to start without KEEP, then trains T2PS and T2G with the mask
base = dict(os.environ, DEV='cpu', STEPS='12', BS='8', CKPT_EVERY='5', GRP=grpf, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4'); base.pop('KEEP', None)
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/nokeep', 'T2:0'], env=base, capture_output=True, text=True)
check('run refuses without KEEP', r.returncode != 0 and 'KEEP' in r.stderr)
jobs = ['T2PS:0', 'T2G:0'] + (['JCn:0'] if os.path.exists(os.path.join(os.environ.get('COMB_SRC', ''), 'joint.py')) else [])
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/keep'] + jobs, env=dict(base, KEEP=keepf), capture_output=True, text=True)
f1 = [x for x in r.stdout.splitlines() if x.startswith('[F1]')]
check('run with KEEP', r.returncode == 0 and 'RUN DONE' in r.stdout, ' | '.join(f1) + (r.stderr[-1500:] if r.returncode else ''))
check('run reports drops', any('[(5, 2), (5, 2)]' in x for x in f1))
w2 = w.clone(); w2[0] = 1; torch.save(dict(y=y, w=w2), grpf + '.bad')
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/badgrp', 'T2G:0'], env=dict(base, KEEP=keepf, GRP=grpf + '.bad'), capture_output=True, text=True)
check('run asserts on grouping targets for dev rows', r.returncode != 0 and 'grouping targets on dev rows' in r.stderr)
print('WF5 TEST', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)
